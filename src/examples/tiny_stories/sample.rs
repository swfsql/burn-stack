//! Sampling characters from a trained character LM.
//!
//! [`generate`] is *a* sampler for any [`VocabNetwork`]: one policy, not the
//! contract. It shows the three calls of a network in sequence:
//!
//! 1. One [`prime`](VocabNetwork::prime) replays what the model splices in
//!    front of a sequence. It needs no input token. When there was something
//!    to replay, it answers with the distribution of the first character.
//! 2. A prompt, when there is one, goes through
//!    [`forward`](VocabNetwork::forward) (the prefill: in one window, or in
//!    fixed-shape windows by a [`Prefill`]).
//! 3. Every generated character then costs one [`step`](VocabNetwork::step)
//!    against the same cache: O(state) per token, with a cache that does not
//!    grow.
//!
//! A model that opens sequences differently (or not at all) needs a different
//! opening, and can write one. The loops in [`lm`](super::lm) ask only for an
//! unprompted sample, never for this particular way to produce it. A model
//! with no class markers has no seedless opening here, and needs a prompt.
//!
//! One call generates **one** story. It opens the sequence, so it uses up the
//! [`ClassCursors`] that it threads. For a second story, make a second call
//! against a **new** (zero) cache, because a story never followed another
//! story in training.
//!
//! A consumer whose network is an *enum* over families (not the generic
//! container) cannot call [`generate`]. It writes the opening over its own
//! dispatch and gives the rest to [`decode`]. [`decode`] captures the decode
//! steps into one [`CapturedStep`], and replays it. A [`Prefill`] is also
//! family-agnostic.
//!
//! Characters are drawn on the device ([`sample_token`]). So decoding waits
//! for the device only to read the story back, [`READBACK`] characters at a
//! time. A character is a pair `(id, case flag)`: the id comes from
//! the vocab logits, and the flag of a letter from the case logit (see
//! [`dataset`](super::dataset)).

#[cfg(test)]
mod tests;

use crate::examples::tiny_stories::dataset::{FIRST_LETTER, VOCAB, VOCAB_SIZE, pair, unpair};
use crate::modules::{CacheTensors, CausalBlock, VocabNetwork};
use crate::utils::capture::{CapturedStep, WARMUP_STEPS};
use crate::utils::{ClassCursors, upcast};
use burn::prelude::*;
use burn::tensor::activation::softmax;
use burn::tensor::{DType, TensorData};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::cell::RefCell;
use std::rc::Rc;

/// Sample `n_chars` characters of one story. When there is a `prompt`,
/// continue it.
///
/// With `prompt: None`, the model writes from its own opening. `prime`
/// replays what the model splices in front of a sequence, and returns the
/// distribution of the first character. So no input is necessary, and no
/// out-of-distribution input goes in (a seed character from the corpus would
/// be one). A model that splices nothing has no such opening and panics here.
/// Prompt it, or write the sampler that its opening needs.
///
/// A prompt keeps its case, and the alphabet filters it (see [`VOCAB`]). The
/// filtered prompt must not be empty. The same cursors splice the opening of
/// the model in front of it, exactly as in training.
///
/// - `temperature` scales the logits before the softmax. `<= 0` samples
///   greedily (argmax).
/// - `capture` replays the decode steps as one captured step where the model
///   allows it (see [`decode`]). It changes the speed, never the text.
/// - With a `prefill` (see [`Prefill`], worth a hold across calls), the prompt
///   follows a `prime`d opening in fixed-shape windows, when every marker is a
///   `Start`. Without one, or with any other marker, one `forward` takes the
///   opening and the prompt.
///
/// Returns only the generated characters, not the prompt.
#[allow(clippy::too_many_arguments)]
pub fn generate<M: CausalBlock>(
    model: &VocabNetwork<M>,
    device: &Device,
    options: M::Options,
    prompt: Option<&str>,
    n_chars: usize,
    temperature: f64,
    seed: u64,
    capture: bool,
    prefill: Option<&mut Prefill<'_, Vec<M::Cache>>>,
) -> String
where
    M::Options: Clone,
{
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    // One story: the cursors open the sequence here, and go through every call
    // below. So the model emits the opening once.
    let mut class = ClassCursors::stream();

    let (logits, caches) = match prompt {
        // Prefill. Keep the cache and the logits of the last prompt character
        // (the next character is drawn from them).
        Some(prompt) => {
            let tokens = VOCAB.encode_cased(prompt);
            assert!(
                !tokens.is_empty(),
                "the prompt has no character inside the alphabet: {prompt:?}"
            );
            // In windows after the opening, when the opening holds every
            // marker.
            let prefilled = match prefill {
                Some(prefill) if model.layers.only_start_latents() => prefill.run(&tokens, || {
                    let mut class = ClassCursors::stream();
                    let (_, caches) = model.prime(1, None, Some(&mut class));
                    caches.map(|caches| (caches, class))
                }),
                _ => None,
            };
            match prefilled {
                Some((logits, caches, opened)) => {
                    class = opened;
                    (logits, Some(caches))
                }
                // One forward over the opening and the whole prompt.
                None => {
                    let pairs: Vec<i32> = tokens.iter().flat_map(|&t| pair(t)).collect();
                    let input = Tensor::<1, Int>::from_ints(pairs.as_slice(), device)
                        .reshape([1, tokens.len(), 2]);
                    let (logits, caches) =
                        model.forward(input, None, options, Some(&mut class), None);
                    let last = logits.dims()[1] - 1;
                    (logits.narrow(1, last, 1).squeeze_dim::<2>(1), Some(caches))
                }
            }
        }
        // Seedless: the opening alone, which already predicts the first
        // character.
        None => {
            let (logits, caches) = model.prime(1, None, Some(&mut class));
            (
                logits.expect(
                    "the model has no class latents to prime from. Pass a prompt.",
                ),
                caches,
            )
        }
    };

    // Decode: one `step` per character, against that same cache.
    let caches = caches.expect("the opening leaves a cache");
    let capture = capture && model.layers.only_start_latents();
    // Safety: the step call reads nothing but its arguments and `model`,
    // which it borrows for the whole call.
    unsafe {
        decode(
            device,
            logits,
            caches,
            class,
            n_chars,
            temperature,
            &mut rng,
            capture,
            |x, caches, class| model.step(x, Some(caches), class),
        )
    }
}

/// Decode `n_chars` characters of one story from its opening: the `logits`,
/// `caches` and `class` cursors of the opening. [`generate`] and the sampler
/// of a consumer share this loop.
///
/// The logits of the opening give the first character. Every later character
/// costs a `step` on the character before it (its pair `[1, 2]`), and is
/// drawn from its logits on the device ([`sample_token`]). The token is state,
/// like the cache. A step takes only its two uniforms (the id and the case)
/// from the host. `rng` draws all of them at the start. The loop reads the
/// characters back [`READBACK`] at a time.
///
/// With `capture`, the first [`WARMUP_STEPS`] steps run eagerly. The other
/// steps replay one [`CapturedStep`] of the step and its draw, without
/// cursors. `step` must then run the same launches at every call, with no
/// class marker left to land
/// ([`Layers::only_start_latents`](crate::modules::Layers::only_start_latents)).
/// Where no hardware recording is available, the captured step runs eagerly.
/// So `capture` changes the speed, never the text.
///
/// # Safety
///
/// With `capture`, the contract of [`CapturedStep::capture`] applies: every
/// tensor that `step` reads, other than through its arguments, stays the same
/// device buffer until this function returns. This is true of a model that
/// `step` borrows.
#[allow(clippy::too_many_arguments)]
pub unsafe fn decode<C: CacheTensors>(
    device: &Device,
    logits: Tensor<2>,
    caches: C,
    mut class: ClassCursors,
    n_chars: usize,
    temperature: f64,
    rng: &mut ChaCha8Rng,
    capture: bool,
    mut step: impl FnMut(Tensor<2, Int>, C, Option<&mut ClassCursors>) -> (Tensor<2>, C),
) -> String {
    if n_chars == 0 {
        return String::new();
    }
    // Two uniforms per character, the id and the case (greedy sampling uses
    // none).
    let mut uniform = || if temperature > 0.0 { rng.random_range(0.0..1.0) } else { 0.0 };
    let draws: Vec<[f32; 2]> = (0..n_chars).map(|_| [uniform(), uniform()]).collect();
    // In f32 whatever the dtype of the model. `sample_token` casts it to the
    // dtype that it draws in.
    let draw = |i: usize| Tensor::<1>::from_data(draws[i], (device, DType::F32));

    // One decode step, from the last token to the next. The token travels as a
    // float pair (exact), the kind that a captured state holds.
    let advance = move |u: Tensor<1>,
                        (caches, token): (C, Tensor<2>),
                        class: Option<&mut ClassCursors>| {
        let (logits, caches) = step(token.int(), caches, class);
        let token = sample_token(logits, temperature, u);
        (token.clone(), (caches, token.float()))
    };

    let first = sample_token(logits, temperature, draw(0));
    let mut tokens = Vec::with_capacity(READBACK);
    tokens.push(first.clone());
    let (mut state, mut advance) = (Some((caches, first.float())), Some(advance));
    let mut captured = None;
    let mut ids = Vec::with_capacity(n_chars);
    for i in 1..n_chars {
        if capture && i == 1 + WARMUP_STEPS {
            let mut advance = advance.take().expect("captured once");
            let state = state.take().expect("stepped eagerly until captured");
            // Safety: the contract of this function covers it.
            captured = Some(unsafe {
                CapturedStep::capture(device, draw(i), state, move |u, s| advance(u, s, None))
            });
        }
        let token = match captured.as_mut() {
            Some(captured) => {
                // Copied out of the output buffer of the recording, because
                // the next replay overwrites it.
                let token = captured.step_data(TensorData::from(draws[i]));
                token.empty_like().slice_assign([0..1, 0..2], token.clone())
            }
            None => {
                let advance = advance.as_mut().expect("stepped eagerly until captured");
                let current = state.take().expect("stepped eagerly until captured");
                let (token, next) = advance(draw(i), current, Some(&mut class));
                state = Some(next);
                token
            }
        };
        tokens.push(token);
        if tokens.len() == READBACK {
            read_back(&mut tokens, &mut ids);
        }
    }
    read_back(&mut tokens, &mut ids);
    ids.chunks(2)
        .map(|p| VOCAB.character(unpair(p[0] as u8, p[1] == 1)))
        .collect()
}

/// A prompt consumed into a cache in windows of `window` tokens, with the last
/// window right-padded. Every window of every prompt has one shape. So with
/// `capture`, the backend records one captured step at the first window after
/// [`WARMUP_STEPS`] eager windows. All later windows replay it, while the
/// value lives. Hold one across prompts: a capture costs a few forwards, and a
/// short prompt is a single window.
///
/// A prompt continues the opening that `prime` runs, and a window places no
/// class marker. So each window runs the same launches. This holds only where
/// every marker is a `Start`
/// ([`Layers::only_start_latents`](crate::modules::Layers::only_start_latents)).
/// That opening takes no input, so it is the same for every story. It runs
/// once, at the first prompt, and the prefill keeps it. Each window gives the
/// same output as its real tokens alone, the cache included: this is the `pad`
/// contract of [`Layers::forward`](crate::modules::Layers::forward).
pub struct Prefill<'a, C: CacheTensors> {
    device: Device,
    window: usize,
    capture: bool,
    /// The cache of the opening and the cursors that it leaves (`None`: the
    /// model has no opening), after the first prompt ran it.
    opening: Option<Option<(C, ClassCursors)>>,
    /// The cursors that the opening left. Every window starts from them.
    opened: Rc<RefCell<ClassCursors>>,
    /// The forward of one window, until the prefill captures it.
    run: Option<Box<WindowFn<'a, C>>>,
    captured: Option<CapturedStep<'a, Tensor<3, Int>, Tensor<2>, C>>,
    /// The windows run eagerly so far. [`WARMUP_STEPS`] of them precede a
    /// capture.
    eager_windows: usize,
}

/// One window: its pairs `[1, window, 2]` (id `-1` at the padding) and the
/// cache before it → the logits of its last real token and the cache after it.
type WindowFn<'a, C> = dyn FnMut(Tensor<3, Int>, C) -> (Tensor<2>, C) + 'a;

impl<'a, C: CacheTensors + 'a> Prefill<'a, C> {
    /// `forward` runs one window from a cache. It takes the `[1, window, 2]`
    /// token pairs, the cache, the `pad` mask of the window (`true` at
    /// padding) and the cursors that the opening left. It returns the logits
    /// `[1, window, vocab + 1]` and the cache after the window. Where no
    /// hardware recording is available, the captured step runs eagerly. So
    /// `capture` changes the speed, never the text.
    ///
    /// # Safety
    ///
    /// With `capture`, the contract of [`CapturedStep::capture`] applies while
    /// the value lives: every tensor that `forward` reads, other than through
    /// its arguments, stays the same device buffer. This is true of a model
    /// that `forward` borrows.
    pub unsafe fn new(
        device: &Device,
        window: usize,
        capture: bool,
        mut forward: impl FnMut(Tensor<3, Int>, C, Tensor<2, Bool>, &mut ClassCursors) -> (Tensor<3>, C)
        + 'a,
    ) -> Self {
        assert!(window > 0, "a prefill window holds at least one token");
        let opened = Rc::new(RefCell::new(ClassCursors::stream()));
        let run = {
            let opened = opened.clone();
            move |x: Tensor<3, Int>, caches: C| {
                // The mask, the pairs and the last real token all come from
                // `x`, on the device.
                let pad = x.clone().narrow(2, 0, 1).squeeze_dim::<2>(2).lower_elem(0);
                let last = pad.clone().bool_not().int().sum_dim(1).sub_scalar(1).reshape([1]);
                let mut class = opened.borrow().clone();
                let (logits, caches) = forward(x.clamp_min(0), caches, pad, &mut class);
                (logits.select(1, last).squeeze_dim(1), caches)
            }
        };
        Self {
            device: device.clone(),
            window,
            capture,
            opening: None,
            opened,
            run: Some(Box::new(run)),
            captured: None,
            eager_windows: 0,
        }
    }

    /// Whether the windows replay a hardware recording (`false` before the
    /// first capture, without `capture`, or where none is available).
    pub fn is_captured(&self) -> bool {
        self.captured.as_ref().is_some_and(|c| c.is_captured())
    }

    /// Consume `prompt` (cased tokens, not empty) after the opening. Returns
    /// the logits of its last token (`[1, vocab + 1]`, the next token is drawn
    /// from them), the cache after it, and the cursors to continue with.
    /// `open` runs the opening at the first call only: `prime` from a zero
    /// cache and new cursors, or `None` when there is nothing to prime. With
    /// no opening, there is nothing to continue, and this returns `None`.
    pub fn run(
        &mut self,
        prompt: &[u8],
        open: impl FnOnce() -> Option<(C, ClassCursors)>,
    ) -> Option<(Tensor<2>, C, ClassCursors)> {
        assert!(!prompt.is_empty(), "an empty prompt has nothing to prefill");
        let (caches, class) = self.opening.get_or_insert_with(open).clone()?;
        *self.opened.borrow_mut() = class.clone();
        let window = self.window;
        // The pairs of window `k`, with the pair (-1, 0) at the padding.
        let ids = |k: usize| {
            let mut pairs = vec![[-1i32, 0]; window];
            for (p, &token) in pairs.iter_mut().zip(&prompt[k * window..]) {
                *p = pair(token);
            }
            TensorData::new(pairs.concat(), [1, window, 2])
        };
        let mut caches = Some(caches);
        let mut logits = None;
        for k in 0..prompt.len().div_ceil(window) {
            if self.capture && self.captured.is_none() && self.eager_windows >= WARMUP_STEPS {
                let run = self.run.take().expect("captured once");
                let x = Tensor::from_data(ids(k), &self.device);
                let caches = caches.take().expect("run eagerly until captured");
                // Safety: the contract of `new` covers it.
                self.captured = Some(unsafe { CapturedStep::capture(&self.device, x, caches, run) });
            } else if let Some(captured) = self.captured.as_mut() {
                // The opening of a new prompt, into the buffers of the
                // recording.
                if let Some(caches) = caches.take() {
                    captured.set_caches(caches);
                }
            }
            logits = Some(match self.captured.as_mut() {
                Some(captured) => captured.step_data(ids(k)).clone(),
                None => {
                    let run = self.run.as_mut().expect("run eagerly until captured");
                    let x = Tensor::from_data(ids(k), &self.device);
                    let (logits, next) = run(x, caches.take().expect("run eagerly until captured"));
                    caches = Some(next);
                    self.eager_windows += 1;
                    logits
                }
            });
        }
        let logits = logits.expect("a prompt fills at least one window");
        Some(match self.captured.as_ref() {
            // Copied out of the buffers of the recording, because the next
            // prompt overwrites them.
            Some(captured) => {
                let whole = logits.dims().map(|d| 0..d);
                (logits.empty_like().slice_assign(whole, logits), captured.caches(), class)
            }
            None => (logits, caches.expect("run eagerly until captured"), class),
        })
    }
}

/// The characters that [`decode`] reads back per sync. Until the sync, the
/// tokens stay on the device. Every live token slows the allocator of cubecl,
/// and an eager step calls that allocator hundreds of times. A replay is bound
/// by the device, so one sync per `READBACK` characters costs it almost
/// nothing.
pub const READBACK: usize = 32;

/// Move `tokens` (pairs `[1, 2]`) to the host, onto `ids` (flat pairs).
fn read_back(tokens: &mut Vec<Tensor<2, Int>>, ids: &mut Vec<i64>) {
    if !tokens.is_empty() {
        ids.extend(Tensor::cat(std::mem::take(tokens), 0).into_data().iter::<i64>());
    }
}

/// Draw one token, the pair `[1, 2]` (id, case flag), from `logits`
/// (`[1, VOCAB_SIZE + 1]`) on the device, with the uniforms `draw` (`[2]`, in
/// `[0, 1)`).
///
/// - The id is the first one whose cumulative temperature-scaled probability
///   reaches `draw[0]`. The running total never decreases, so that first id
///   is the count of totals below the draw. The function clamps the count,
///   because rounding can leave the last total short of 1. The last id then
///   takes the remainder.
/// - The flag is 1 when `draw[1]` is below `σ(z / temperature)`, with `z` the
///   case logit, and when the id is a letter. A symbol has no case.
///
/// When `temperature <= 0`, the id is the argmax and the flag is `z > 0` (the
/// draws are not used). The function reads nothing back.
///
/// The draw is in f32 for an f16, bf16 or f32 model, and in f64 for an f64
/// model. In f16, the spacing of the values of the running total below 1 is
/// `4.9·10⁻⁴`. So an id with a smaller probability near the end of the total
/// could get no interval, and the f16 `draw` has the same spacing.
pub fn sample_token(logits: Tensor<2>, temperature: f64, draw: Tensor<1>) -> Tensor<2, Int> {
    assert_eq!([1, VOCAB_SIZE + 1], logits.dims());
    let case = logits.clone().narrow(1, VOCAB_SIZE, 1);
    let logits = logits.narrow(1, 0, VOCAB_SIZE);
    let (id, upper) = if temperature <= 0.0 {
        (logits.argmax(1), case.greater_elem(0))
    } else {
        let (logits, _) = upcast(logits);
        let (case, _) = upcast(case);
        let dtype = logits.dtype();
        let draw = draw.cast(dtype);
        let cumulative = softmax(logits / temperature, 1).cumsum(1);
        let draw_id = draw.clone().narrow(0, 0, 1).reshape([1, 1]).expand([1, VOCAB_SIZE]);
        let below = cumulative.lower(draw_id).int().sum_dim(1);
        let p_upper = burn::tensor::activation::sigmoid(case / temperature);
        let draw_case = draw.narrow(0, 1, 1).reshape([1, 1]);
        (below.clamp_max(VOCAB_SIZE as i64 - 1), draw_case.lower(p_upper))
    };
    let letter = id.clone().greater_equal_elem(FIRST_LETTER as i64);
    let flag = upper.bool_and(letter).int();
    Tensor::cat(vec![id, flag], 1)
}
