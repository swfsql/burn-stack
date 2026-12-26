//! # Bidirectional blocks
//!
//! A [`BidiBlock`] runs the blocks of one family over the same sequence in two
//! passes: a straight pass and a reversed pass. Each pass runs its own inner
//! block, or both passes run one inner block under `shared_block`. The block
//! merges the outputs of the passes with an [`OutputMerge`]. The output at a
//! position reads each position of its row.
//! So a bidirectional block is a [`Block`] and not a [`CausalBlock`]
//! (ADR-0012).
//!
//! ```text
//!   y_straight = straight(x)                     the positions in order
//!   y_reversed = flip(reversed(flip(x)))         the positions in reverse order
//!   y          = merge(y_straight, y_reversed)   Mean: (a + b) / 2
//!                                                CatLinear: Linear([a, b])
//! ```
//!
//! **The reversed row order.** Under padding, the reversed pass reads the real
//! tokens of each row from the last one to the first one, and the padding
//! stays last ([`Padding::reversed`](crate::utils::Padding::reversed)). A
//! flip of the padded batch would put the padding first. The output of the
//! reversed pass then returns to the order of the input. So each row gives
//! what it gives alone, as [`Block::block_forward`] requires.
//!
//! **The cache of each pass.** A [`BidiCache`] holds one cache for each pass.
//! The straight pass starts from `straight`, and the reversed pass starts
//! from `reversed`. At the end of a call, `straight` holds the state after the
//! last real token of each row. `reversed` holds the state after the first
//! token of each row. This crate does not define how a caller splits a
//! sequence into windows.
//!
//! **One inner block.** Under `shared_block`, the block holds one inner block,
//! and both passes run it.
//!
//! **No step.** A bidirectional stack is a `Layers<BidiBlock<M>>`. It has the
//! forward of a layer stack and each mechanism of that forward:
//!
//! - the pre-norm and the feed-forward of each layer,
//! - the layer schedule and the class latents,
//! - the residual join, the gradient horizon and its backend hop,
//! - the init policy and the untied parameters.
//!
//! Each real layer holds its own merge. The stack has no step, no prime and
//! no packed rows, because these need a causal block.

use crate::modules::TensorZip;
use crate::prelude::*;
use crate::utils::{Padding, UntiedParam};
use burn::config::Config;
use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;

/// A bidirectional block: the blocks of one family over the same sequence in
/// two passes, a straight pass and a reversed pass. It merges their outputs.
/// It is not a causal block: the output at a position reads each position of
/// its row.
///
/// The straight pass runs [`Self::straight`] on the positions of each row in
/// order. The reversed pass runs [`Self::reversed_block`] on the real tokens
/// of each row from the last one to the first one. The output of the
/// reversed pass then returns to the order of the input, and
/// [`Self::merge`] merges the two outputs.
#[derive(Module, Debug)]
pub struct BidiBlock<M: Module> {
    /// The block of the straight pass.
    pub straight: M,
    /// The block of the reversed pass. `None` under `shared_block`
    /// ([`BidiBlockConfig::shared_block`]): both passes run
    /// [`Self::straight`].
    pub reversed: Option<M>,
    /// The merge of the outputs of the two passes.
    pub merge: OutputMerge,
}

impl<M: Module> BidiBlock<M> {
    /// The block of the reversed pass: [`Self::reversed`], or
    /// [`Self::straight`] under `shared_block`.
    pub fn reversed_block(&self) -> &M {
        self.reversed.as_ref().unwrap_or(&self.straight)
    }
}

/// The cache of a [`BidiBlock`]: one cache for each pass. Its traversal visits
/// the cache of the straight pass, then the cache of the reversed pass.
#[derive(Clone, Debug)]
pub struct BidiCache<C> {
    /// The cache of the straight pass.
    pub straight: C,
    /// The cache of the reversed pass.
    pub reversed: C,
}

impl<C: CacheTensors> CacheTensors for BidiCache<C> {
    fn zip_tensors(self, other: Self, z: &mut impl TensorZip) -> Self {
        BidiCache {
            straight: self.straight.zip_tensors(other.straight, z),
            reversed: self.reversed.zip_tensors(other.reversed, z),
        }
    }
}

impl<M: Block> Block for BidiBlock<M>
where
    M::Options: Clone,
{
    type Cache = BidiCache<M::Cache>;
    /// The options of the inner block. Both passes take the same options.
    type Options = M::Options;

    /// The straight pass starts from `cache.straight`, and the reversed pass
    /// starts from `cache.reversed`. The returned cache holds the final cache
    /// of each pass:
    ///
    /// - the straight pass: the state after the last real token of each row,
    /// - the reversed pass: the state after the first token of each row.
    ///
    /// Under `pad`, the reversed pass reads the real tokens of each row in
    /// reverse order, and the padding stays last ([`Padding::reversed`]).
    fn block_forward(
        &self,
        x_bsd: Tensor<3>,
        cache: Self::Cache,
        options: Self::Options,
        pad: Option<Tensor<2, Bool>>,
    ) -> (Tensor<3>, Self::Cache) {
        let [batch, sequence, d_model] = x_bsd.dims();
        let reversed_block = self.reversed_block();
        let (y_straight_bsd, straight) =
            self.straight.block_forward(x_bsd.clone(), cache.straight, options.clone(), pad.clone());
        let (y_reversed_bsd, reversed) = match pad {
            None => {
                let (y_bsd, reversed) = reversed_block.block_forward(x_bsd.flip([1]), cache.reversed, options, None);
                (y_bsd.flip([1]), reversed)
            }
            Some(pad_bs) => Padding::new(pad_bs).reversed().in_row_order(x_bsd, |x_bsd, pad_bs| {
                reversed_block.block_forward(x_bsd, cache.reversed, options, Some(pad_bs))
            }),
        };
        assert_eq!([batch, sequence, d_model], y_straight_bsd.dims());
        assert_eq!([batch, sequence, d_model], y_reversed_bsd.dims());
        (self.merge.forward(y_straight_bsd, y_reversed_bsd), BidiCache { straight, reversed })
    }

    /// One fresh cache for each pass, also under `shared_block`. So each pass
    /// has its own buffers.
    fn fresh_cache(&self, batch: usize, device: &Device) -> Self::Cache {
        BidiCache {
            straight: self.straight.fresh_cache(batch, device),
            reversed: self.reversed_block().fresh_cache(batch, device),
        }
    }

    /// The untied parameters of the straight block, then those of the
    /// reversed block. Under `shared_block`, those of the one block. The
    /// merge is a tied parameter.
    fn untied_params(&self) -> Vec<UntiedParam> {
        let reversed = self.reversed.iter().flat_map(Block::untied_params);
        self.straight.untied_params().into_iter().chain(reversed).collect()
    }

    /// `true` only when the straight block and the reversed block both take a
    /// gradient horizon. Under `shared_block`, the answer of the one block.
    fn takes_grad_horizon(&self) -> bool {
        self.straight.takes_grad_horizon() && self.reversed.iter().all(Block::takes_grad_horizon)
    }
}

/// Config for [`BidiBlock`].
///
/// The `#[derive(Config)]` of Burn takes no generics today. So this struct
/// derives the serde traits, and this file writes the other parts by hand, as
/// the derive writes them: the empty [`Config`] impl, [`Self::new`],
/// [`Self::with_shared_block`] and [`Display`](core::fmt::Display). When the
/// derive takes generics, it replaces them.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct BidiBlockConfig<C> {
    /// The config of each inner block.
    pub block: C,
    /// The merge of the outputs of the two passes.
    pub merge: OutputMergeConfig,
    /// `true`: one inner block, and both passes run it. `false` (the
    /// default): one inner block for each pass.
    pub shared_block: bool,
}

// The part of `#[derive(Config)]`, written by hand (see `BidiBlockConfig`).
impl<C: BlockConfig> Config for BidiBlockConfig<C> {}

// The part of `#[derive(Config)]`, written by hand (see `BidiBlockConfig`).
impl<C> BidiBlockConfig<C> {
    /// A new config, with the default `shared_block = false`.
    pub fn new(block: C, merge: OutputMergeConfig) -> Self {
        Self { block, merge, shared_block: false }
    }

    /// Set [`Self::shared_block`]. The default is `false`.
    pub fn with_shared_block(mut self, shared_block: bool) -> Self {
        self.shared_block = shared_block;
        self
    }
}

// The part of `#[derive(Config)]`, written by hand (see `BidiBlockConfig`).
impl<C: BlockConfig> core::fmt::Display for BidiBlockConfig<C> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&burn::config::config_to_json(self))
    }
}

impl<C: BlockConfig> BlockConfig for BidiBlockConfig<C>
where
    <C::Block as Block>::Options: Clone,
{
    type Block = BidiBlock<C::Block>;

    fn d_model(&self) -> usize {
        self.block.d_model()
    }

    /// Two inner blocks (one under `shared_block`), and the merge.
    fn init_block(&self, device: &Device) -> BidiBlock<C::Block> {
        BidiBlock {
            straight: self.block.init_block(device),
            reversed: (!self.shared_block).then(|| self.block.init_block(device)),
            merge: self.merge.init(self.d_model(), device),
        }
    }

    /// The specs of the inner block, plus the `CatLinear.weight` spec of a
    /// `CatLinear` merge. That merge is a plain hidden matrix. A `Mean` merge
    /// has no parameters. The specs of an inner block match under the
    /// `block.` of its layer, so they select the weights of both inner
    /// blocks.
    #[cfg(feature = "optim")]
    fn muon_projections(&self) -> Vec<crate::optim::ProjSpec> {
        let mut specs = self.block.muon_projections();
        if matches!(self.merge, OutputMergeConfig::CatLinear) {
            specs.push(crate::optim::ProjSpec::path_whole("CatLinear.weight", self.d_model()));
        }
        specs
    }
}

/// A zero-parameter placeholder: the parameterless `Mean` merge, and the
/// `Standard` [`Residuals`].
#[derive(Module, Debug)]
pub struct NoOp;

/// How a bidirectional block merges the outputs of its straight pass and its
/// reversed pass.
#[allow(clippy::large_enum_variant)]
#[derive(Module, Debug)]
pub enum OutputMerge {
    /// Element-wise average of the two passes (no parameters).
    Mean(NoOp),
    /// Concatenate along the feature axis and project back down with a learnable
    /// `[2 · d_model, d_model]` linear layer.
    CatLinear(Linear),
}

impl OutputMerge {
    /// Merge the outputs of the two passes (each `[batch, sequence, d_model]`).
    #[allow(non_snake_case)]
    pub fn forward(&self, straight_bsd: Tensor<3>, reversed_bsd: Tensor<3>) -> Tensor<3> {
        let [batch, sequence, d_model] = straight_bsd.dims();
        assert_eq!(straight_bsd.dims(), reversed_bsd.dims());
        match self {
            OutputMerge::Mean(_) => (straight_bsd + reversed_bsd) * 0.5,
            OutputMerge::CatLinear(proj) => {
                let cat_bsD = Tensor::cat([straight_bsd, reversed_bsd].to_vec(), 2);
                assert_eq!([batch, sequence, 2 * d_model], cat_bsD.dims());
                let merged_bsd = proj.forward(cat_bsD);
                assert_eq!([batch, sequence, d_model], merged_bsd.dims());
                merged_bsd
            }
        }
    }
}

/// Configuration / factory for [`OutputMerge`].
#[derive(Config, Debug)]
pub enum OutputMergeConfig {
    /// Build an [`OutputMerge::Mean`].
    Mean,
    /// Build an [`OutputMerge::CatLinear`].
    CatLinear,
}

impl OutputMergeConfig {
    /// Allocate the merge module on `device` for the given `d_model`.
    pub fn init(&self, d_model: usize, device: &Device) -> OutputMerge {
        match self {
            OutputMergeConfig::Mean => OutputMerge::Mean(NoOp),
            OutputMergeConfig::CatLinear => {
                OutputMerge::CatLinear(LinearConfig::new(d_model * 2, d_model).init(device))
            }
        }
    }
}
