use crate::modules::LayersBuilder;
use crate::modules::{RmsNorm, RmsNormConfig};
use crate::prelude::*;
use crate::utils::class::{
    assert_full_len_known, class_emb_width, class_marker_output_indices, class_prime_plan,
    class_row, class_window_plan, init_class_emb, insert_class_markers_padded,
};
use crate::utils::{ClassCursor, ClassCursors, Packed, Padding};
use burn::module::Param;
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::einsum;

// ===========================================================================
// LatentNetwork<M>
// ===========================================================================

/// A feature/regression network on latents:
/// `in_proj (input_size → d_model) → Layers<M> → [norm_f] → out_proj (d_model →
/// output_size)`.
#[derive(Module, Debug)]
pub struct LatentNetwork<M: Module> {
    /// Linear projection `input_size → d_model`.
    pub in_proj: Linear,
    /// The shared layer stack.
    pub layers: Layers<M>,
    /// Optional final RMSNorm before [`Self::out_proj`]: the counterpart of
    /// [`VocabNetwork::norm_f`], which is unconditional there.
    ///
    /// It makes the input of the head scale-free. This matters whenever the
    /// output magnitude of the stack is not `O(1)`. A plain additive residual
    /// grows it with depth. [`Residuals::MultiGate`](crate::modules::Residuals)
    /// is a convex mixture (mean-pooled over `n` streams) that *shrinks* it.
    /// Without the norm, the two schemes give `out_proj` signals of very
    /// different scale.
    pub norm_f: Option<RmsNorm>,
    /// Linear projection `d_model → output_size`.
    pub out_proj: Linear,
    /// Positions of the network's class tokens, spliced into the input sequence
    /// (at `input_size` width) **before** `in_proj`. Empty ⇒ none.
    #[module(skip)]
    pub class_tokens: Vec<ClassToken>,
    /// The class-token embeddings, `[num_class_tokens, input_size]`.
    pub class_tokens_emb: Option<Param<Tensor<2>>>,
}

impl<M: Block> LatentNetwork<M>
where
    M::Options: Clone,
{
    /// Output positions of the class tokens for an `orig_len` input.
    ///
    /// A marker that never lands (a `Custom` at or past the end) reports a
    /// position past the emitted sequence. Compare it against the sequence
    /// length.
    pub fn class_token_output_indices(&self, orig_len: usize) -> Vec<usize> {
        class_marker_output_indices(&self.class_tokens, orig_len)
    }

    /// Splice the class tokens of this network into the window `x` (no-op when
    /// there are none), and advance the network-level cursor.
    fn insert_tokens(
        &self,
        x: Tensor<3>,
        padding: Option<Padding>,
        class: &mut ClassCursors,
    ) -> (Tensor<3>, Option<Padding>) {
        let mut cursor = ClassCursor::at(class.network, class.full_len);
        let out = insert_class_markers_padded(
            x,
            padding,
            &self.class_tokens,
            self.class_tokens_emb.as_ref(),
            &mut cursor,
            "LatentNetwork",
        );
        class.network = cursor.offset;
        out
    }

    /// `in_proj → layers → out_proj` over a window
    /// (`[batch, sequence, input_size]` → `[batch, sequence (+ class tokens),
    /// output_size]`).
    ///
    /// `class` places the class tokens of this network *and* the class latents
    /// of the inner stack. `None` takes `x` as the whole sequence. The same
    /// [`ClassCursors`] given to consecutive windows places every marker
    /// exactly where a single call over the concatenated sequence would place
    /// it.
    ///
    /// `pad` marks a right-padded batch (`None` ⇒ no padding), as in
    /// [`Layers::forward`]. The class tokens are also placed against the length
    /// of each row.
    pub fn forward(
        &self,
        x: Tensor<3>,
        caches: Option<Vec<M::Cache>>,
        options: M::Options,
        class: Option<&mut ClassCursors>,
        pad: Option<Tensor<2, Bool>>,
    ) -> (Tensor<3>, Vec<M::Cache>) {
        // No cursors ⇒ this one call covers the whole sequence.
        let mut whole = ClassCursors::new(x.dims()[1]);
        let class = class.unwrap_or(&mut whole);
        let (x, padding) = self.insert_tokens(x, pad.map(Padding::new), class);
        let x = self.in_proj.forward(x);
        // The sequence of the stack is this one, made longer by the class
        // tokens.
        let (x, caches) = class.with_inner_level(&self.class_tokens, |class| {
            self.layers.forward_padded(x, caches, options, Some(class), padding)
        });
        let x = self.head(x);
        (x, caches)
    }

    /// The output head: the optional [`Self::norm_f`], then [`Self::out_proj`].
    /// Rank-generic, so every call path (sequence and single-token) shares it.
    fn head<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        let x = match &self.norm_f {
            Some(norm) => norm.forward(x),
            None => x,
        };
        self.out_proj.forward(x)
    }
}

impl<M: CausalBlock> LatentNetwork<M>
where
    M::Options: Clone,
{
    /// The step of one token (`[batch, input_size]` → `[batch, output_size]`).
    ///
    /// `class` drives both marker levels at once: the [`Self::class_tokens`] of
    /// this network (`class.network`), plus the cursor of the inner
    /// [`Layers::step`] (`class.stack`).
    ///
    /// As in `forward`, the class tokens of the network are part of the
    /// sequence that enters the layers. So each one runs through a full network
    /// pass. The pass carries the inner cursor, so the stack places its latents
    /// around it exactly as in `forward`.
    ///
    /// The call returns the output of the **last** token that the step
    /// emitted. This is the user token, unless an `End` marker (at either
    /// level) follows it. That marker is then the true last token of the
    /// sequence.
    ///
    /// `None` injects nothing anywhere. `Middle`/`End` markers then panic, as
    /// they do without a [`ClassCursors::full_len`] hint.
    pub fn step(
        &self,
        x: Tensor<2>,
        caches: Option<Vec<M::Cache>>,
        class: Option<&mut ClassCursors>,
    ) -> (Tensor<2>, Vec<M::Cache>) {
        let Some(class) = class else {
            assert_full_len_known(&self.class_tokens, None, "LatentNetwork");
            return self.step_one(x, caches, None);
        };
        let mut cursor = ClassCursor::at(class.network, class.full_len);
        let plan = class_window_plan(&self.class_tokens, 1, &mut cursor, "LatentNetwork");
        class.network = cursor.offset;
        if plan.is_empty() {
            return self.step_one(x, caches, Some(&mut *class));
        }
        // `at == 0` ⇒ the class token precedes the user token. `at == 1` ⇒ it is
        // an `End` that closes the sequence, and follows the token.
        let [batch, input_size] = x.dims();
        let row = |i: usize| class_row(self.class_tokens_emb.as_ref(), i, batch, input_size);
        let (before, after): (Vec<_>, Vec<_>) = plan.into_iter().partition(|&(at, _)| at == 0);
        let mut caches = caches;
        for (_, i) in before {
            let (_discard, c) = self.step_one(row(i), caches, Some(&mut *class));
            caches = Some(c);
        }
        let (mut out, mut caches) = self.step_one(x, caches, Some(&mut *class));
        for (_, i) in after {
            // A closing `End` token *is* the last token of the sequence. This
            // step produced its output, not that of the user token.
            let (o, c) = self.step_one(row(i), Some(caches), Some(&mut *class));
            out = o;
            caches = c;
        }
        (out, caches)
    }

    /// Step the class markers that this network has waiting for its next user
    /// token, with **no** user token. So the call needs no input data.
    ///
    /// This is the opening half of [`Self::step`] on its own, at both marker
    /// levels. Each class token of the network that is due now runs a full
    /// pass. The stack places its latents around that pass exactly as in
    /// `step`. After them, the call flushes what the stack still has waiting
    /// for its next token ([`Layers::prime`]). So a `prime` followed by a
    /// `step` runs the same sequence that the `step` alone would run. `prime`
    /// → sample → `step` → sample → … is the seedless-generation loop.
    ///
    /// `End` markers are never primed. They close the sequence, so they belong
    /// to the step that carries its last user token.
    ///
    /// Returns the output of the **last** marker emitted, or `None` when none
    /// were waiting (the call then returns the caches unchanged, `None`
    /// included).
    /// `batch` sizes the marker rows, which are the only inputs.
    pub fn prime(
        &self,
        batch: usize,
        caches: Option<Vec<M::Cache>>,
        class: Option<&mut ClassCursors>,
    ) -> (Option<Tensor<2>>, Option<Vec<M::Cache>>) {
        let Some(class) = class else {
            // No cursors ⇒ nothing is injected, exactly as in a `None` step.
            assert_full_len_known(&self.class_tokens, None, "LatentNetwork");
            return self.layers.prime(batch, caches, None);
        };
        let mut cursor = ClassCursor::at(class.network, class.full_len);
        let plan = class_prime_plan(&self.class_tokens, &mut cursor, "LatentNetwork");
        class.network = cursor.offset;

        let mut caches = caches;
        let mut out = None;
        if !plan.is_empty() {
            let width = class_emb_width(self.class_tokens_emb.as_ref());
            for (_at, i) in plan {
                let row = class_row(self.class_tokens_emb.as_ref(), i, batch, width);
                let (y, c) = self.step_one(row, caches, Some(&mut *class));
                out = Some(y);
                caches = Some(c);
            }
        }
        // The stack can still hold latents that wait for the next token. The
        // class tokens above just went past.
        let (y, caches) = class.with_inner_level(&self.class_tokens, |class| {
            self.layers.prime(batch, caches, Some(class))
        });
        if let Some(y) = y {
            out = Some(self.head(y));
        }
        (out, caches)
    }

    /// One token through `in_proj → layers → out_proj`. [`Self::step`] places
    /// the class tokens of the network. The call gives the inner cursor to
    /// the stack.
    fn step_one(
        &self,
        x: Tensor<2>,
        caches: Option<Vec<M::Cache>>,
        class: Option<&mut ClassCursors>,
    ) -> (Tensor<2>, Vec<M::Cache>) {
        let x = self.in_proj.forward(x);
        let (x, caches) = match class {
            // The sequence of the stack is this one, made longer by the class
            // tokens.
            Some(class) => class.with_inner_level(&self.class_tokens, |class| {
                self.layers.step(x, caches, Some(class))
            }),
            None => self.layers.step(x, caches, None),
        };
        (self.head(x), caches)
    }
}

/// Plain factory for [`LatentNetwork`].
pub struct LatentNetworkBuilder<C> {
    /// Width of the input features fed to `in_proj`.
    pub input_size: usize,
    /// Builder for the layer stack.
    pub layers: LayersBuilder<C>,
    /// Width of the output features produced by `out_proj`.
    pub output_size: usize,
    /// Insert a final RMSNorm before `out_proj` (see [`LatentNetwork::norm_f`]).
    pub final_norm: bool,
    /// Network-level class tokens (spliced into the input before `in_proj`).
    pub class_tokens: Vec<ClassToken>,
}

impl<C: BlockConfig> LatentNetworkBuilder<C> {
    /// Allocate and initialise the network on `device`.
    pub fn init(&self, device: &Device) -> LatentNetwork<C::Block> {
        let d_model = self.layers.d_model();
        LatentNetwork {
            in_proj: LinearConfig::new(self.input_size, d_model)
                .with_bias(true)
                .init(device),
            layers: self.layers.init(device),
            norm_f: self
                .final_norm
                .then(|| RmsNormConfig::new(d_model).init(device)),
            out_proj: LinearConfig::new(d_model, self.output_size)
                .with_bias(true)
                .init(device),
            class_tokens_emb: init_class_emb(self.class_tokens.len(), self.input_size, device),
            class_tokens: self.class_tokens.clone(),
        }
    }
}

// ===========================================================================
// VocabNetwork<M>
// ===========================================================================

/// A complete autoregressive language model over a token vocabulary:
/// `Embedding (vocab → d_model) → Layers<M> → norm_f → LM head (d_model →
/// vocab)`.
///
/// This is the token-LM counterpart of [`LatentNetwork`]. Both use the shared
/// layer stack ([`Layers`]). They differ in three things:
///
/// - the input and output maps: a token `Embedding` and a vocab logit head,
///   not two latent `Linear`s,
/// - the final pre-head [`RmsNorm`]: always present here, optional there,
/// - the class tokens: only [`LatentNetwork`] has network-level ones.
///
/// The LM head is **tied** (`lm_head = None`, the head reuses the transposed
/// embedding weight) or **untied** (a dedicated `Linear`). The vocabulary is
/// rounded up to a multiple for GPU alignment (see [`VocabNetworkBuilder`]).
///
/// **The flag channel.** A token is a pair `(id, flag)`: a vocab id and a
/// binary flag (the letter case, in the text examples). So the token inputs
/// have a trailing axis of 2: the id, then the flag (0 or 1). The input adds
/// [`flag_embedding`](Self::flag_embedding) to the embedding of each token
/// whose flag is 1. The logits have `padded_vocab + 1` columns: the vocab
/// logits, then the flag logit of the next token ([`flag_head`](Self::flag_head)).
/// The flag logit is a binary logit, not a member of the vocab softmax.
#[derive(Module, Debug)]
pub struct VocabNetwork<M: Module> {
    /// Token embedding table, weight shape `[padded_vocab, d_model]`.
    pub embedding: Embedding,
    /// The flag input, `[d_model]`: added to the embedding of a token whose
    /// flag is 1. Zero at init, so a new network reads no flag.
    pub flag_embedding: Param<Tensor<1>>,
    /// The shared layer stack.
    pub layers: Layers<M>,
    /// Final RMSNorm applied before the LM head (`norm_f`).
    pub norm_f: RmsNorm,
    /// Optional dedicated LM head. `None` ⇒ weight-tied (reuse embedding`ᵀ`).
    pub lm_head: Option<Linear>,
    /// The flag output: one logit per position (`d_model → 1`), the last
    /// column of the logits.
    pub flag_head: Linear,
}

impl<M: Block> VocabNetwork<M>
where
    M::Options: Clone,
{
    /// The forward of a window: token pairs `[batch, sequence, 2]` → logits
    /// `[batch, sequence, padded_vocab + 1]`. `class` places the class latents
    /// of the inner stack (`None` ⇒ `x` is the whole sequence), and `pad` marks
    /// a right-padded batch (see [`Layers::forward`]).
    pub fn forward(
        &self,
        x: Tensor<3, Int>,
        caches: Option<Vec<M::Cache>>,
        options: M::Options,
        class: Option<&mut ClassCursors>,
        pad: Option<Tensor<2, Bool>>,
    ) -> (Tensor<3>, Vec<M::Cache>) {
        let x = self.embed(x);
        let (x, caches) = self.layers.forward(x, caches, options, class, pad);
        let x = self.norm_f.forward(x);
        (self.apply_heads(x), caches)
    }

    /// Embed token pairs `[batch, sequence, 2]` → `[batch, sequence, d_model]`:
    /// the embedding of the id, plus [`flag_embedding`](Self::flag_embedding)
    /// where the flag is 1.
    fn embed(&self, x: Tensor<3, Int>) -> Tensor<3> {
        embed_pairs(&self.embedding, &self.flag_embedding, x)
    }

    /// Project `[batch, sequence, d_model]` → `[batch, sequence, padded_vocab
    /// + 1]`: the vocab logits, then the flag logit.
    fn apply_heads(&self, x: Tensor<3>) -> Tensor<3> {
        apply_vocab_heads(&self.embedding, self.lm_head.as_ref(), &self.flag_head, x)
    }
}

impl<M: CausalBlock> VocabNetwork<M>
where
    M::Options: Clone,
{
    /// [`Self::forward`] over packed rows: token pairs `[batch, sequence, 2]` →
    /// logits `[batch, sequence, padded_vocab + 1]`. At each reset in row `b`,
    /// each virtual layer starts again from row `b` of its origin in
    /// `origins`. `None` gives each virtual layer its fresh cache.
    /// [`Layers::forward_packed`] gives the rules of an origin. The token of an
    /// opening slot is not read: the stack puts its class latent there.
    pub fn forward_packed(
        &self,
        x: Tensor<3, Int>,
        caches: Option<Vec<M::Cache>>,
        origins: Option<Vec<M::Cache>>,
        options: M::Options,
        packed: &Packed,
    ) -> (Tensor<3>, Vec<M::Cache>) {
        let x = self.embed(x);
        let (x, caches) = self.layers.forward_packed(x, caches, origins, options, packed);
        let x = self.norm_f.forward(x);
        (self.apply_heads(x), caches)
    }

    /// The step of one token: token pairs `[batch, 2]` → logits
    /// `[batch, padded_vocab + 1]`.
    ///
    /// The vocab network has no class tokens of its own (they would duplicate
    /// the class latents of the stack). It gives `class` (the stack-level
    /// cursor) to [`Layers::step`].
    pub fn step(
        &self,
        x: Tensor<2, Int>,
        caches: Option<Vec<M::Cache>>,
        class: Option<&mut ClassCursors>,
    ) -> (Tensor<2>, Vec<M::Cache>) {
        // Embed the single token via a temporary unit sequence axis.
        let x = self.embed(x.unsqueeze_dim::<3>(1)).squeeze_dim(1);
        let (x, caches) = self.layers.step(x, caches, class);
        let x = self.norm_f.forward(x);
        // Reuse the 3-D heads by lifting/lowering the sequence axis.
        let logits = self.apply_heads(x.unsqueeze_dim(1)).squeeze_dim(1);
        (logits, caches)
    }

    /// Step the class latents that the stack has waiting for its next token,
    /// with no token of its own. Returns the logits `[batch, padded_vocab + 1]`
    /// of the **last** latent emitted, or `None` when none were waiting. This
    /// is the entry point of seedless generation (`prime` → sample → `step` →
    /// …). The vocab network has no class tokens of its own, so it forwards
    /// `class` to [`Layers::prime`], whose docs state the placement rules.
    pub fn prime(
        &self,
        batch: usize,
        caches: Option<Vec<M::Cache>>,
        class: Option<&mut ClassCursors>,
    ) -> (Option<Tensor<2>>, Option<Vec<M::Cache>>) {
        let (x, caches) = self.layers.prime(batch, caches, class);
        let logits = x.map(|x| {
            let x = self.norm_f.forward(x);
            // Reuse the 3-D heads by lifting/lowering the sequence axis.
            self.apply_heads(x.unsqueeze_dim(1)).squeeze_dim(1)
        });
        (logits, caches)
    }
}

/// Embed token pairs `[batch, sequence, 2]` → `[batch, sequence, d_model]`:
/// the embedding of the id, plus `flag_embedding` where the flag is 1. The
/// input map of every vocab network of this crate.
pub(crate) fn embed_pairs(
    embedding: &Embedding,
    flag_embedding: &Param<Tensor<1>>,
    x: Tensor<3, Int>,
) -> Tensor<3> {
    let [batch, sequence, 2] = x.dims() else {
        panic!("a token is a pair (id, flag): {:?}", x.dims())
    };
    let id_bs = x.clone().narrow(2, 0, 1).reshape([batch, sequence]);
    let flag_bs1 = x.narrow(2, 1, 1).float();
    let flag_d = flag_embedding.val();
    let [d_model] = flag_d.dims();
    embedding.forward(id_bs) + flag_bs1 * flag_d.reshape([1, 1, d_model])
}

/// Project `[batch, sequence, d_model]` → `[batch, sequence, padded_vocab +
/// 1]`: the vocab logits, then the flag logit. `lm_head = None` ties the
/// head to the transposed embedding. The output map of every vocab network of
/// this crate.
///
/// The subscript `v` is the padded vocabulary (`padded_vocab`).
pub(crate) fn apply_vocab_heads(
    embedding: &Embedding,
    lm_head: Option<&Linear>,
    flag_head: &Linear,
    x_bsd: Tensor<3>,
) -> Tensor<3> {
    let flag = flag_head.forward(x_bsd.clone());
    let logits = match lm_head {
        Some(lm_head) => lm_head.forward(x_bsd),
        None => {
            // Weight tying: the embedding weight is the head.
            let weight_vd = embedding.weight.val();
            einsum!("bsd,vd->bsv", x_bsd, weight_vd)
        }
    };
    Tensor::cat(vec![logits, flag], 2)
}

/// Round `vocab_size` up to the next multiple of `multiple`.
pub(crate) fn padded_vocab(vocab_size: usize, multiple: usize) -> usize {
    vocab_size.div_ceil(multiple) * multiple
}

/// Plain factory for [`VocabNetwork`]. Mirrors [`LatentNetworkBuilder`] but adds
/// vocab padding and the tied/untied LM-head choice.
pub struct VocabNetworkBuilder<C> {
    /// Unpadded vocabulary size (rounded up at init).
    pub vocab_size: usize,
    /// Round `vocab_size` up to a multiple of this (1 disables rounding).
    pub pad_vocab_size_multiple: usize,
    /// Builder for the layer stack.
    pub layers: LayersBuilder<C>,
    /// When `true`, tie the LM head to the (transposed) embedding weights.
    pub missing_lm_head: bool,
}

impl<C: BlockConfig> VocabNetworkBuilder<C> {
    /// Allocate and initialise the network on `device`.
    pub fn init(&self, device: &Device) -> VocabNetwork<C::Block> {
        let d_model = self.layers.d_model();
        let padded_vocab = padded_vocab(self.vocab_size, self.pad_vocab_size_multiple);
        let lm_head = if self.missing_lm_head {
            None
        } else {
            Some(
                LinearConfig::new(d_model, padded_vocab)
                    .with_bias(false)
                    .init(device),
            )
        };
        VocabNetwork {
            embedding: EmbeddingConfig::new(padded_vocab, d_model).init(device),
            flag_embedding: Param::from_tensor(Tensor::zeros([d_model], device)),
            layers: self.layers.init(device),
            norm_f: RmsNormConfig::new(d_model).init(device),
            lm_head,
            flag_head: LinearConfig::new(d_model, 1).init(device),
        }
    }
}
