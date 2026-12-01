//! The character-level language-model loop, shared by the `tiny-stories`
//! examples of the consumer crates.
//!
//! An example implements [`LmExample`] on its settings type. The trait gives
//! only the parts that differ from one model to the next:
//!
//! - the forward of one window, with an optional extra loss,
//! - the learning rates of an optimizer update,
//! - an optional extra pass after the backward,
//! - the sampler.
//!
//! [`train_epochs`] holds the parts that are the same for every model:
//!
//! - the epoch loop and the training step of each window,
//! - the metric printing (in nats *and* bits per character),
//! - the checkpoint cadence and the periodic story samples.
//!
//! It trains an [`LmModel`]: the network paired with its example. The pair
//! also implements Burn's `TrainStep` and `InferenceStep`.
//!
//! The outer `train()` reads the configs and builds the model. It stays in the
//! example, because the model config is there. The corpus knobs
//! ([`TinyStoriesConfig`], [`Overrides`]) and the dataloaders that they decide
//! ([`dataloaders`]) do not depend on the model, so they are here.
//!
//! # The training step
//!
//! The loop trains one window in each training step, in this order:
//!
//! 1. The session gives the LR of the training step.
//! 2. With a VRAM cap, a cleanup of the device memory (see [`vram`]).
//! 3. The forward of the window from the carried caches
//!    ([`LmExample::forward_window`]).
//! 4. One backward of the LM loss of the window, plus its extra loss.
//! 5. The extra pass ([`LmExample::extra_pass`]), when the example gives one:
//!    a forward and a backward of its own. Its gradients add to the gradients
//!    of the window.
//! 6. With a VRAM cap, the check of the device memory.
//! 7. [`LmExample::end_training_step`].
//! 8. The metric updates, then the optimizer update at the rates of
//!    [`LmExample::learning_rates`].
//! 9. The log line and the frontier gate. When the run continues, the loop
//!    detaches the final caches and carries them into the next window.
//!
//! The timers of [`prof`] mark these phases. The loop counts the training
//! windows of one [`train_epochs`] call from 0. It gives the count to the VRAM
//! cleanup and to the forward.
//!
//! # Runs, carried state, and the frontier
//!
//! One dataloader item is one **story** (see [`dataset`](super::dataset)). The
//! loop walks it window by window: this is the *run*. It takes one training
//! step per window and **carries the final state** into the next window. So
//! the loop scores a window from the state that its own prefix produced, as
//! inference always sees it, not from a zero state. The length of the run is
//! that of the story, capped by `run_len`.
//!
//! The carried state is *earned*. After each window, a [`Frontier`] gate
//! scores it. When the window fails, the run stops and the loop drops the rest
//! of the story. The tail of the run would train from a state that the model
//! got lost in. That training is worth less than a move to the next story.
//!
//! A gate that never opens is not a *wrong* regime. Window `0` is the
//! beginning of the story, so its zero start state is the correct one, and
//! the recurrence still runs the whole window. A closed gate costs **reach**:
//! the model then trains only on the first `seq_len` characters of an example.
//! `run_len = 1` pins it to exactly that.
//!
//! A story is an example of its own. So the state never crosses from one story
//! into the next: a run starts and ends with its story. The [`ClassCursors`]
//! threaded through the windows of a run let the model open that sequence with
//! something of its own. They place the markers of the model in window `0` and
//! in no other window. A model with no markers sees no change, and every loop
//! here runs the same for it.
//!
//! The loop detaches the carried caches from the graph with [`cache_detach`].
//! So gradients never pass from one window to the next. The backward of each
//! window frees its activations, so the peak memory is the activations of one
//! window, however deep the run goes. Backpropagation within the window does
//! not change.
//!
//! # Packed training
//!
//! With [`TinyStoriesConfig::pack`], one train item is a **packed row** of
//! whole stories instead (see [`dataset`](super::dataset)), and a batch is one
//! window. Each story is then a segment of its row. It trains whole, from a
//! fresh state, with no carried state and no frontier. The model reads the
//! layout from [`TinyStoriesBatch::packed`], and scores with
//! [`lm_output_packed`]. The validation is never packed, so its bits per
//! character do not change with the packing.
//!
//! # Length buckets
//!
//! With [`TinyStoriesConfig::bucketing`], one item is one batch of stories of
//! similar length (see [`Bucketing`]), and a batch is one window. A story then
//! trains whole, from a fresh state. The validation takes the same buckets,
//! so it also scores each of its stories whole, and `seq_len` and `run_len` do
//! not apply.
//!
//! # The loss of a character
//!
//! A character is a pair `(id, case flag)` (see [`dataset`](super::dataset)).
//! Its loss is the cross-entropy of the id, plus the binary cross-entropy of
//! the flag when the character is a letter. A symbol has no case, so the loss
//! ignores its flag prediction. The sum is the information of the **cased**
//! text. The validation reports it in bits per character, and also its two
//! parts: the id (`primary`) and the flag (`case`).

#[cfg(test)]
mod tests;

use crate::examples::cli::{AppArgs, TrainingStepFlags};
use crate::examples::device::loader_device;
use crate::examples::session::{Cadence, Session, TrainingProgress, print_budget_reached};
use crate::examples::tiny_stories::dataset::{
    BucketedStoriesBatcher, BucketedStoriesDataset, FIRST_LETTER, PackLayout,
    PackedStoriesBatcher, PackedStoriesDataset, Split, TinyStoriesBatch, TinyStoriesBatcher,
    TinyStoriesDataset, VOCAB_SIZE,
};
use crate::examples::training::{TrainingConfig, metric_current};
use crate::examples::{prof, vram};
use crate::modules::{CacheTensors, cache_detach};
use crate::utils::ClassCursors;
use burn::lr_scheduler::module_lr_scheduler::ModuleLearningRate;
use burn::optim::{GradientsAccumulator, GradientsParams, ModuleOptimizer};
use burn::prelude::*;
use burn::{
    data::dataloader::{DataLoader, DataLoaderBuilder, Progress},
    train::metric::{Adaptor, Metric, MetricMetadata, Numeric},
    train::{ClassificationOutput, InferenceStep, TrainOutput, TrainStep},
};

/// A batched next-character-window dataloader.
pub type Dataloader = std::sync::Arc<dyn DataLoader<TinyStoriesBatch> + 'static>;

/// The example's configuration: the shared training hyperparameters plus the
/// corpus knobs (which decide both the dataloaders and what gets downloaded).
#[derive(Config, Debug)]
pub struct TinyStoriesConfig {
    /// Optimizer, epochs, batch size, LR schedule, seed.
    pub training: TrainingConfig,
    /// Characters per training window (the BPTT length).
    #[config(default = 256)]
    pub seq_len: usize,
    /// Cap on the windows that one story can use. The dataset truncates a
    /// longer story to that many. `usize::MAX` (the default) lets every story
    /// run to its end, and leaves the depth fully to the [`FrontierGate`],
    /// which can only make a run shorter. `1` trains only the opening window
    /// of each story: still its true beginning, but never more of it.
    #[config(default = "usize::MAX")]
    pub run_len: usize,
    /// When the final state of a window is worth carrying into the next one.
    #[config(default = "FrontierGate::default()")]
    pub frontier: FrontierGate,
    /// Stories taken from the train split (~820 characters each).
    #[config(default = 4096)]
    pub train_stories: usize,
    /// Stories taken from the validation split.
    #[config(default = 256)]
    pub valid_stories: usize,
    /// Characters generated at each sampling point.
    #[config(default = 400)]
    pub sample_chars: usize,
    /// Softmax temperature for those samples.
    #[config(default = 0.8)]
    pub sample_temperature: f64,
    /// Train on packed rows (see [`Pack`]). `None`: one story per row. The
    /// validation always takes one story per row, with `seq_len`, `run_len`
    /// and the batch size of [`Self::training`].
    #[config(default = "None")]
    pub pack: Option<Pack>,
    /// Train on batches of similar length (see [`Bucketing`]). `None`: every
    /// batch draws `batch_size` stories at random. Not with [`Self::pack`].
    #[config(default = "None")]
    pub bucketing: Option<Bucketing>,
}

impl TinyStoriesConfig {
    /// Items per train batch: rows when packed, one batch when bucketed, else
    /// stories.
    pub fn train_batch_size(&self) -> usize {
        match (&self.pack, &self.bucketing) {
            (Some(pack), _) => pack.rows,
            (None, Some(_)) => 1,
            (None, None) => self.training.batch_size,
        }
    }
}

/// The geometry of length-bucketed training (see
/// [`bucket_batches`](super::dataset::bucket_batches)). A batch is one window,
/// as long as its bucket, so a bucketed run ignores `seq_len` and `run_len`.
/// The validation takes the same buckets and `batch_chars`, so it scores whole
/// stories.
#[derive(Config, Debug)]
pub struct Bucketing {
    /// The buckets (the batch lengths), ascending. A story goes to the
    /// shortest bucket that holds it. The longest bucket truncates a story
    /// (4,149 characters keep every story whole).
    pub buckets: Vec<usize>,
    /// The scored characters per batch. A bucket takes
    /// `round(batch_chars / m)` stories, `m` the mean length of its stories.
    pub batch_chars: usize,
    /// For a VRAM probe: the run opens with this many batches of each bucket
    /// (see [`probe_order`](super::dataset::probe_order)). The loader then
    /// keeps the order (no shuffle, one worker). `0`: a shuffled order.
    #[config(default = 0)]
    pub probe: usize,
}

/// The geometry of packed training (see [`dataset`](super::dataset)).
#[derive(Config, Debug)]
pub struct Pack {
    /// Positions per row (the window). The dataset truncates a story longer
    /// than a row to fit. So a width of at least the longest story (4,149
    /// characters) plus the opening slots of the model keeps every story
    /// whole.
    pub width: usize,
    /// Rows per batch.
    pub rows: usize,
    /// Open rows of the first-fit packer ([`pack_rows`]). `1` keeps the
    /// shuffled order of the stories exactly. More rows fill the rows better,
    /// and move a story ahead by at most this many rows.
    ///
    /// [`pack_rows`]: super::dataset::pack_rows
    #[config(default = 8)]
    pub open_rows: usize,
}

// ===========================================================================
// The frontier gate
// ===========================================================================

/// When to carry the **final state** of a window into the next window (the
/// *frontier* advances), and when to discard the rest of the run.
///
/// It is part of the trainer, never of the model. It reads one scalar per
/// window and decides whether to pass a cache on. No gradient goes near it.
#[derive(Config, Debug)]
pub enum FrontierGate {
    /// Never stall: carry the state through the whole story. This is the pure
    /// stateful-TBPTT baseline. At `run_len = 1`, no next window exists, so
    /// this gate is the same as every other gate.
    Always,
    /// Advance while the window scored at most `max_bits` bits per character.
    ///
    /// The threshold is absolute, so this is a real curriculum, and it acts
    /// from the first window. Until the model is that good, a run trains only
    /// the opening window of its story. The depth then grows out of the
    /// training curve by itself. The cost is one number to pick per corpus.
    /// Pick it *above* the loss where the model settles, or the curriculum
    /// never starts.
    Bits {
        /// The threshold, in bits per character.
        max_bits: f64,
    },
}

impl Default for FrontierGate {
    fn default() -> Self {
        Self::Bits { max_bits: 1.6 }
    }
}

/// The running state of the gate: the run-depth statistics that
/// [`train_epochs`] reports (the one number that shows whether the curriculum
/// moves at all).
#[derive(Debug)]
pub struct Frontier {
    /// The configured criterion.
    gate: FrontierGate,
    /// Runs opened so far.
    runs: usize,
    /// Windows actually trained in them.
    windows: usize,
}

impl Frontier {
    /// A new gate. [`train_epochs`] clears its statistics at the start of each
    /// epoch (see [`reset_stats`](Self::reset_stats)).
    pub fn new(gate: FrontierGate) -> Self {
        Self {
            gate,
            runs: 0,
            windows: 0,
        }
    }

    /// Score the window just trained, and report whether the run can advance
    /// to `w + 1`. `w` is the index of the window inside the run, and `loss` is
    /// its mean cross-entropy in nats. Under [`FrontierGate::Bits`], a
    /// non-finite loss fails the comparison, so it closes the gate: the safe
    /// direction.
    pub fn admit(&mut self, w: usize, loss: f64) -> bool {
        self.windows += 1;
        if w == 0 {
            self.runs += 1;
        }
        match &self.gate {
            FrontierGate::Always => true,
            FrontierGate::Bits { max_bits } => loss / std::f64::consts::LN_2 <= *max_bits,
        }
    }

    /// The mean number of windows trained per run since the last
    /// [`reset_stats`](Self::reset_stats). `1.0` is a frontier that never opens
    /// (each story trained to its first window and no further). A gate that
    /// never fires gives the mean story length in windows.
    pub fn mean_depth(&self) -> f64 {
        self.windows as f64 / self.runs.max(1) as f64
    }

    /// Clear the depth statistics (the epoch loop does this per epoch, like the
    /// loss and accuracy metrics).
    pub fn reset_stats(&mut self) {
        self.runs = 0;
        self.windows = 0;
    }
}

/// Corpus knobs forwarded after `--`. Each one applies on top of the loaded or
/// created [`TinyStoriesConfig`], and is then saved with it. The batch size and
/// the optimizer are flags of [`AppArgs`].
pub struct Overrides {
    /// `--seq-len <usize>`: characters per training window.
    pub seq_len: Option<usize>,
    /// `--run-len <usize>`: cap on the windows that one story can use
    /// (`1` ⇒ stateless).
    pub run_len: Option<usize>,
    /// `--frontier-bits <f64>`: threshold of the default (absolute) gate.
    pub frontier_bits: Option<f64>,
    /// `--no-frontier`: carry the state through the whole story, with no gate.
    pub no_frontier: bool,
    /// `--train-stories <usize>`: stories taken from the train split.
    pub train_stories: Option<usize>,
    /// `--valid-stories <usize>`: stories taken from the validation split.
    pub valid_stories: Option<usize>,
    /// `--pack <usize>`: train on packed rows of this width.
    pub pack: Option<usize>,
    /// `--pack-rows <usize>`: rows per packed batch.
    pub pack_rows: Option<usize>,
    /// `--pack-open <usize>`: open rows of the packer.
    pub pack_open: Option<usize>,
    /// `--no-pack`: train on one story per row.
    pub no_pack: bool,
    /// `--buckets <a,b,…>`: train on these length buckets (batch lengths).
    pub buckets: Option<Vec<usize>>,
    /// `--batch-chars <usize>`: scored characters per bucketed batch.
    pub batch_chars: Option<usize>,
    /// `--no-bucket`: train on batches drawn at random.
    pub no_bucket: bool,
    /// `--bucket-probe <usize>`: open with this many batches of each bucket.
    pub bucket_probe: Option<usize>,
}

/// A comma-separated list of positive integers (`--buckets`).
fn parse_buckets(arg: &str) -> Result<Vec<usize>, String> {
    arg.split(',')
        .map(|s| match s.trim().parse::<usize>() {
            Ok(n) if n >= 1 => Ok(n),
            _ => Err(format!("the bucket {s:?} is not a positive integer")),
        })
        .collect()
}

impl Overrides {
    /// The `--help` lines of these flags, for the example's own help text.
    pub const HELP: &str = concat!(
        "    --seq-len <N>          Characters per training window\n",
        "    --run-len <N>          Cap on the windows that one story can use (1: stateless)\n",
        "    --frontier-bits <B>    Carry the state of a window into the next while it scores at most B bits/char\n",
        "    --no-frontier          Carry the state through the whole story, with no gate\n",
        "    --train-stories <N>    Stories taken from the train split\n",
        "    --valid-stories <N>    Stories taken from the validation split\n",
        "    --pack <W>             Train on packed rows of W positions. Each row holds whole stories (needs --pack-rows once)\n",
        "    --pack-rows <N>        Rows per packed batch\n",
        "    --pack-open <K>        Open rows of the packer (default 8). With 1, the packer keeps the shuffled order\n",
        "    --no-pack              Train on one story per row\n",
        "    --buckets <A,B,…>      Train on batches of similar length. Each story goes to the shortest bucket (batch length) that holds it (needs --batch-chars once)\n",
        "    --batch-chars <N>      Scored characters per bucketed batch\n",
        "    --no-bucket            Train on batches of stories drawn at random\n",
        "    --bucket-probe <K>     VRAM probe: open with K batches of each bucket, bucket by bucket (no loader shuffle, one worker)",
    );

    /// Take these flags out of the parser of the example, over the arguments
    /// forwarded after `--` (see [`AppArgs::extra`]). The parser keeps the
    /// other flags.
    pub fn parse(pargs: &mut pico_args::Arguments) -> Self {
        Overrides {
            seq_len: pargs.opt_value_from_str("--seq-len").unwrap(),
            run_len: pargs.opt_value_from_str("--run-len").unwrap(),
            frontier_bits: pargs.opt_value_from_str("--frontier-bits").unwrap(),
            no_frontier: pargs.contains("--no-frontier"),
            train_stories: pargs.opt_value_from_str("--train-stories").unwrap(),
            valid_stories: pargs.opt_value_from_str("--valid-stories").unwrap(),
            pack: pargs.opt_value_from_str("--pack").unwrap(),
            pack_rows: pargs.opt_value_from_str("--pack-rows").unwrap(),
            pack_open: pargs.opt_value_from_str("--pack-open").unwrap(),
            no_pack: pargs.contains("--no-pack"),
            buckets: pargs.opt_value_from_fn("--buckets", parse_buckets).unwrap(),
            batch_chars: pargs.opt_value_from_str("--batch-chars").unwrap(),
            no_bucket: pargs.contains("--no-bucket"),
            bucket_probe: pargs.opt_value_from_str("--bucket-probe").unwrap(),
        }
    }

    /// Apply the parsed flags onto `config`.
    pub fn apply(&self, config: &mut TinyStoriesConfig) {
        if let Some(seq_len) = self.seq_len {
            config.seq_len = seq_len;
        }
        if let Some(run_len) = self.run_len {
            config.run_len = run_len;
        }
        if let Some(max_bits) = self.frontier_bits {
            config.frontier = FrontierGate::Bits { max_bits };
        }
        if self.no_frontier {
            config.frontier = FrontierGate::Always;
        }
        if let Some(train_stories) = self.train_stories {
            config.train_stories = train_stories;
        }
        if let Some(valid_stories) = self.valid_stories {
            config.valid_stories = valid_stories;
        }
        assert!(
            !(self.no_pack && self.pack.is_some()),
            "--pack and --no-pack contradict each other"
        );
        if self.no_pack {
            config.pack = None;
        }
        if let Some(width) = self.pack {
            let rows = self
                .pack_rows
                .or(config.pack.as_ref().map(|pack| pack.rows))
                .expect("--pack needs --pack-rows (rows per batch)");
            let open_rows = config.pack.as_ref().map_or(8, |pack| pack.open_rows);
            config.pack = Some(Pack::new(width, rows).with_open_rows(open_rows));
        }
        match config.pack.as_mut() {
            Some(pack) => {
                if let Some(rows) = self.pack_rows {
                    pack.rows = rows;
                }
                if let Some(open_rows) = self.pack_open {
                    pack.open_rows = open_rows;
                }
            }
            None => assert!(
                self.pack_rows.is_none() && self.pack_open.is_none(),
                "--pack-rows and --pack-open need packed training (--pack)"
            ),
        }
        assert!(
            !(self.no_bucket && self.buckets.is_some()),
            "--buckets and --no-bucket contradict each other"
        );
        if self.no_bucket {
            config.bucketing = None;
        }
        if let Some(buckets) = &self.buckets {
            let batch_chars = self
                .batch_chars
                .or(config.bucketing.as_ref().map(|bucketing| bucketing.batch_chars))
                .expect("--buckets needs --batch-chars (scored characters per batch)");
            config.bucketing = Some(Bucketing::new(buckets.clone(), batch_chars));
        }
        match config.bucketing.as_mut() {
            Some(bucketing) => {
                if let Some(batch_chars) = self.batch_chars {
                    bucketing.batch_chars = batch_chars;
                }
                if let Some(probe) = self.bucket_probe {
                    bucketing.probe = probe;
                }
            }
            None => assert!(
                self.batch_chars.is_none() && self.bucket_probe.is_none(),
                "--batch-chars and --bucket-probe need bucketed training (--buckets)"
            ),
        }
    }
}

/// The parts of the language model of an example that the shared loop needs.
///
/// The settings type of the example implements it. [`LmModel`] pairs it with
/// the network. The loop runs the training step and the epochs (see the
/// [module docs](self)). The example gives only the parts that differ: the
/// forward of a window, the learning rates of an update, an extra pass and the
/// sampler.
pub trait LmExample {
    /// The network of the example.
    type Network: Module;

    /// The caches of the network, carried from one window of a run to the
    /// next. The loop detaches them with [`cache_detach`].
    type Caches: CacheTensors;

    /// The forward of one window from `caches` (`None`: a zero state). Score
    /// every real position against its next character (see [`lm_output`] and
    /// [`lm_output_packed`]), and return the **final** state of the window.
    ///
    /// `net` is the training network, or its `valid()` copy in a validation.
    /// One forward serves both. The validation ignores the extra loss.
    ///
    /// `class` is the class-marker cursor of the run, threaded through its
    /// windows in order. It is an offer, not a requirement. A model that
    /// splices markers into the sequence gets them in window `0` and in no
    /// other window. A model that splices none can ignore it.
    ///
    /// `window` is the index of this training window in the call of
    /// [`train_epochs`], from 0. It is `None` outside the training loop: in a
    /// validation, or in a call through Burn's traits.
    fn forward_window(
        &self,
        net: &Self::Network,
        batch: TinyStoriesBatch,
        caches: Option<Self::Caches>,
        class: &mut ClassCursors,
        window: Option<u64>,
    ) -> LmWindow<Self::Caches>;

    /// The learning rates of one optimizer update, from `lr`, the rate of the
    /// LR schedule at this training step. Default: `lr` for each parameter.
    fn learning_rates(&self, lr: f64) -> ModuleLearningRate {
        lr.into()
    }

    /// The loss of an extra pass, or `None` for no extra pass. The loop calls
    /// it after the backward of the window, and then runs the backward of this
    /// loss. The gradients of the two backwards add. `device` is the device of
    /// the batches. `positions` is the count of the positions of the window
    /// (batch size · window length). Default: `None`.
    fn extra_pass(&self, net: &Self::Network, device: &Device, positions: usize) -> Option<Tensor<1>> {
        let _ = (net, device, positions);
        None
    }

    /// The end of a training step: after the backward of the window and of
    /// the extra pass, before the metric updates. Default: nothing.
    fn end_training_step(&self) {}

    /// Sample `n_chars` characters from `net`, a `valid()` network. With a
    /// `prompt`, continue it. With `None`, open a story on the terms of the
    /// model. This side only asks for an unprompted sample and never says how
    /// one starts.
    /// [`sample::generate`](crate::examples::tiny_stories::sample::generate) is
    /// one answer.
    fn generate(
        &self,
        net: &Self::Network,
        device: &Device,
        prompt: Option<&str>,
        n_chars: usize,
        temperature: f64,
        seed: u64,
    ) -> String;
}

/// What the forward of one window gives the loop
/// ([`LmExample::forward_window`]).
pub struct LmWindow<C> {
    /// What the metrics read: the LM loss, the logits and the targets.
    pub output: ClassificationOutput,
    /// The extra loss of the forward, or `None`. The backward adds it to the
    /// LM loss. The metrics do not report it.
    pub extra_loss: Option<Tensor<1>>,
    /// The final state of the window.
    pub caches: C,
}

/// The network of an example, paired with its [`LmExample`]: what
/// [`train_epochs`] trains. The pair also implements Burn's [`TrainStep`] and
/// [`InferenceStep`], on one window from a zero state.
pub struct LmModel<E: LmExample> {
    /// The network.
    pub net: E::Network,
    /// The example: its settings and its parts of the loop.
    pub example: E,
}

impl<E: LmExample> TrainStep for LmModel<E> {
    type Input = TinyStoriesBatch;
    type Output = ClassificationOutput;

    /// The gradients of one window from a zero state: the part of the training
    /// step of the loop from the forward to
    /// [`LmExample::end_training_step`]. The forward gets a new class cursor
    /// and `window = None`. Returns the gradients and the output of the
    /// forward.
    ///
    /// It has no VRAM cleanup and no VRAM check, because `--max-vram` is a
    /// flag of the loop ([`TrainingStepFlags`]). It has no optimizer update,
    /// because in Burn, the caller of `TrainStep::step` (the `Learner`)
    /// updates the model with the gradients.
    fn step(&self, batch: TinyStoriesBatch) -> TrainOutput<ClassificationOutput> {
        window_gradients(self, batch, None, &mut ClassCursors::stream(), None, None).0
    }
}

impl<E: LmExample> InferenceStep for LmModel<E> {
    type Input = TinyStoriesBatch;
    type Output = ClassificationOutput;

    /// The output of [`LmExample::forward_window`] on one window from a zero
    /// state, with a new class cursor and `window = None`. For an inference
    /// with no graph, pair the `valid()` network.
    fn step(&self, batch: TinyStoriesBatch) -> ClassificationOutput {
        let LmModel { net, example } = self;
        example
            .forward_window(net, batch, None, &mut ClassCursors::stream(), None)
            .output
    }
}

/// The part of the training step of one window (see the [module docs](self))
/// from the forward to [`LmExample::end_training_step`]. The VRAM cleanup and
/// the optimizer update are the other parts. With `max_vram_mib`, it checks
/// the device memory after the backwards. Returns the gradients and the
/// output, and the final caches of the window.
fn window_gradients<E: LmExample>(
    model: &LmModel<E>,
    batch: TinyStoriesBatch,
    caches: Option<E::Caches>,
    class: &mut ClassCursors,
    window: Option<u64>,
    max_vram_mib: Option<u64>,
) -> (TrainOutput<ClassificationOutput>, E::Caches) {
    let LmModel { net, example } = model;
    let device = batch.inputs.device();
    let [batch_size, seq_len, _pair] = batch.inputs.dims();
    let positions = batch_size * seq_len;
    let t0 = prof::window_start();
    let LmWindow {
        output,
        extra_loss,
        caches,
    } = example.forward_window(net, batch, caches, class, window);
    let loss = match extra_loss {
        Some(extra_loss) => output.loss.clone() + extra_loss,
        None => output.loss.clone(),
    };
    let t1 = prof::mark(&device);
    let mut grads = GradientsParams::from_grads(loss.backward(), net);
    let t2 = prof::mark(&device);
    // The extra pass runs after the backward of the window, which frees the
    // activations of the window. So the peak is that of the larger pass.
    if let Some(pass_loss) = example.extra_pass(net, &device, positions) {
        let t3 = prof::mark(&device);
        let pass_grads = GradientsParams::from_grads(pass_loss.backward(), net);
        let t4 = prof::mark(&device);
        let mut sum = GradientsAccumulator::<E::Network>::new();
        sum.accumulate(net, grads);
        sum.accumulate(net, pass_grads);
        grads = sum.grads();
        prof::extra(t2, t3, t4);
    }
    if let Some(max_mib) = max_vram_mib {
        vram::check(&device, max_mib);
    }
    prof::window_end(&device, t0, t1, t2);
    example.end_training_step();
    (TrainOutput { grads, item: output }, caches)
}

/// [`dataloaders_for`] a model that places no constraint on packed rows
/// ([`PackLayout::default`]).
pub fn dataloaders(
    config: &TinyStoriesConfig,
    training_device: &Device,
    progress: &TrainingProgress,
) -> (Dataloader, Dataloader) {
    dataloaders_for(config, training_device, progress, PackLayout::default())
}

/// Load the train and validation splits (download them once), and window them
/// into dataloaders. Both build their batches on
/// [`loader_device`]`(training_device)`, and the loops move the batches to the
/// device of the model. The training dataloader shuffles from where
/// `progress` resumes (see [`TrainingProgress::shuffle_seed`]).
///
/// With [`TinyStoriesConfig::pack`], this function packs the train split into
/// rows with the `layout` of the model, in the order of that same shuffle.
/// With [`TinyStoriesConfig::bucketing`], it groups the train split into
/// batches of similar length, and the validation split too (each story whole).
/// This function never packs the validation split.
pub fn dataloaders_for(
    config: &TinyStoriesConfig,
    training_device: &Device,
    progress: &TrainingProgress,
    layout: PackLayout,
) -> (Dataloader, Dataloader) {
    let (seq_len, run_len) = (config.seq_len, config.run_len);
    let batcher = TinyStoriesBatcher::new(seq_len);
    let cap = match run_len {
        usize::MAX => "uncapped".to_owned(),
        _ => format!("capped at {run_len}"),
    };
    let seed = progress.shuffle_seed(config.training.seed);
    // The workers build batches on the host, and the loops move them to the
    // device. A worker that uploads to the GPU from its own thread can
    // invalidate the recording of a captured step (see `loader_device`).
    assert!(
        config.pack.is_none() || config.bucketing.is_none(),
        "packed rows and length buckets exclude each other"
    );
    let dataloader_train: Dataloader = match (&config.pack, &config.bucketing) {
        (None, Some(bucketing)) => {
            let train_set = BucketedStoriesDataset::new(
                Split::Train,
                config.train_stories,
                &bucketing.buckets,
                bucketing.batch_chars,
                seed,
                bucketing.probe,
            );
            println!(
                "corpus: {} train characters in {} bucketed batches of ~{} scored characters \
                 ({:.3} of the positions, bucket: batches × stories {})",
                train_set.num_tokens(),
                train_set.num_batches(),
                bucketing.batch_chars,
                train_set.fill(),
                train_set.summary(),
            );
            // A probe keeps the order of its batches: the loader shuffles, and
            // its workers split the dataset into parts that they interleave.
            let builder = DataLoaderBuilder::new(BucketedStoriesBatcher).batch_size(1);
            let (builder, workers) = match bucketing.probe {
                0 => (builder.shuffle(seed), config.training.num_workers),
                _ => (builder, 1),
            };
            builder
                .num_workers(workers)
                .set_device(loader_device(training_device))
                .build(train_set)
        }
        (None, None) => {
            let train_set =
                TinyStoriesDataset::new(Split::Train, config.train_stories, seq_len, run_len);
            println!(
                "corpus: {} train characters ({} windows of {seq_len}, one run per story, {cap})",
                train_set.num_tokens(),
                train_set.num_windows(),
            );
            DataLoaderBuilder::new(batcher.clone())
                .batch_size(config.training.batch_size)
                .shuffle(seed)
                .num_workers(config.training.num_workers)
                .set_device(loader_device(training_device))
                .build(train_set)
        }
        (Some(pack), _) => {
            let train_set = PackedStoriesDataset::new(
                Split::Train,
                config.train_stories,
                pack.width,
                layout,
                pack.open_rows,
                seed,
            );
            let (chars, rows) = (train_set.num_tokens(), train_set.num_rows());
            println!(
                "corpus: {chars} train characters in {rows} packed rows of {} \
                 ({:.3} of the positions). {} open rows, segments at multiples of {}, \
                 {} opening slots",
                pack.width,
                chars as f64 / (rows * pack.width) as f64,
                pack.open_rows,
                layout.align,
                layout.lead,
            );
            DataLoaderBuilder::new(PackedStoriesBatcher::new(pack.width, layout))
                .batch_size(pack.rows)
                .shuffle(seed)
                .num_workers(config.training.num_workers)
                .set_device(loader_device(training_device))
                .build(train_set)
        }
    };
    let dataloader_valid: Dataloader = match &config.bucketing {
        // The buckets of the training: each story whole, in one window.
        Some(bucketing) => {
            let valid_set = BucketedStoriesDataset::new(
                Split::Valid,
                config.valid_stories,
                &bucketing.buckets,
                bucketing.batch_chars,
                config.training.seed,
                0,
            );
            println!(
                "corpus: {} valid characters in {} bucketed batches, every story whole \
                 (bucket: batches × stories {})",
                valid_set.num_tokens(),
                valid_set.num_batches(),
                valid_set.summary(),
            );
            DataLoaderBuilder::new(BucketedStoriesBatcher)
                .batch_size(1)
                .shuffle(config.training.seed)
                .num_workers(config.training.num_workers)
                .set_device(loader_device(training_device))
                .build(valid_set)
        }
        None => {
            let valid_set =
                TinyStoriesDataset::new(Split::Valid, config.valid_stories, seq_len, run_len);
            println!(
                "corpus: {} valid characters ({} windows of {seq_len}, one run per story, {cap})",
                valid_set.num_tokens(),
                valid_set.num_windows(),
            );
            DataLoaderBuilder::new(batcher)
                .batch_size(config.training.batch_size)
                .shuffle(config.training.seed)
                .num_workers(config.training.num_workers)
                .set_device(loader_device(training_device))
                .build(valid_set)
        }
    };
    (dataloader_train, dataloader_valid)
}

/// The default cadence of the character LMs: every 300 training steps,
/// checkpoint, run a 10-batch validation, and sample a story. It counts
/// *training steps*, not dataloader iterations, because the window count of a
/// run differs from batch to batch: it is that of its story.
pub const CADENCE: Cadence = Cadence {
    checkpoint_every: Some(300),
    valid_every: Some(300),
    valid_batches: Some(10),
};

/// Train `model` for the rest of the epochs of `config`. Return the trained
/// pair.
///
/// The loop opens the [`Session`] of the invocation ([`AppArgs::session`] at
/// [`CADENCE`]) and a [`Frontier`]. It runs a validation capped at
/// [`Cadence::valid_batches`] at epoch 0. Then, for each epoch:
///
/// 1. It trains the epoch (see the [module docs](self)). At the cadence of the
///    session, it also runs a validation, samples a story and saves a
///    checkpoint.
/// 2. It saves the model, and the optimizer with the progress.
/// 3. It runs a full validation.
/// 4. It stops when the budget of the session is spent.
///
/// `progress` is the position to continue from
/// ([`AppArgs::load_or_save_optim`]). The loop moves each batch to the inner
/// device of `training_device`, and it runs the validation and the samples
/// there. `flags` gives the VRAM cap and its cleanup period.
#[allow(clippy::too_many_arguments)]
pub fn train_epochs<E: LmExample>(
    mut model: LmModel<E>,
    config: &TinyStoriesConfig,
    optim: ModuleOptimizer,
    progress: TrainingProgress,
    dataloader_train: Dataloader,
    dataloader_valid: Dataloader,
    app_args: &AppArgs,
    training_device: &Device,
    flags: &TrainingStepFlags,
) -> LmModel<E> {
    let session = app_args.session(progress, &config.training, CADENCE, dataloader_train.num_items());
    let mut lm = LmLoop {
        config,
        app_args,
        dataloader_train,
        dataloader_valid,
        device: training_device.clone().inner(),
        flags,
        optim,
        session,
        // One gate serves every epoch. Each epoch clears its depth
        // statistics.
        frontier: Frontier::new(config.frontier.clone()),
        trained_windows: 0,
    };

    println!("running small initial validation...");
    let valid_batches = lm.session.cadence().valid_batches;
    lm.epoch_valid(&model.net.valid(), &model.example, 0, valid_batches);

    println!("Starting training...");
    for epoch in lm.session.epochs(config.training.num_epochs) {
        model = lm.epoch_train(model, epoch);
        app_args.save_model(&model.net);
        app_args.save_optim(&lm.optim, lm.session.progress());

        println!("running full validation...");
        lm.epoch_valid(&model.net.valid(), &model.example, epoch, None);
        if lm.session.is_exhausted() {
            print_budget_reached();
            break;
        }
    }
    println!("Training finished.");
    model
}

/// The state of one [`train_epochs`] call, threaded through its epochs.
struct LmLoop<'a> {
    config: &'a TinyStoriesConfig,
    app_args: &'a AppArgs,
    dataloader_train: Dataloader,
    dataloader_valid: Dataloader,
    /// The device of the batches, of the validation and of the samples: the
    /// inner device of the training device.
    device: Device,
    /// The loop reads `--max-vram` and its cleanup period.
    flags: &'a TrainingStepFlags,
    optim: ModuleOptimizer,
    session: Session,
    frontier: Frontier,
    /// The training windows of this call so far: the index of the next one.
    trained_windows: u64,
}

impl LmLoop<'_> {
    /// Train for (the rest of) one epoch. Walk each story window by window,
    /// with one training step per window. Carry the state into the next
    /// window while the frontier admits it. At the cadence of the session, run
    /// a validation, sample a story and save a checkpoint. Returns the updated
    /// model.
    ///
    /// The epoch ends early when the budget of the session (the
    /// `--max-batches` / `--max-seconds` caps) is spent. Then
    /// [`Session::is_exhausted`] is true, and [`train_epochs`] stops. The
    /// budget is spent per **window**, that is, per training step. The
    /// position of the session within the epoch counts batches of stories.
    fn epoch_train<E: LmExample>(&mut self, mut model: LmModel<E>, epoch: usize) -> LmModel<E> {
        let config = self.config;
        let mut loss_metric = burn::train::metric::LossMetric::new();
        let mut acc_metric = burn::train::metric::AccuracyMetric::new().with_pad_token(PAD_TARGET);
        let mut iteration_speed_metric = burn::train::metric::IterationSpeedMetric::new();
        let dataloader_train = std::sync::Arc::clone(&self.dataloader_train);
        let batches = dataloader_train.num_items().div_ceil(config.train_batch_size());
        self.frontier.reset_stats();

        // Training loop: one batch of stories per iteration. Every row
        // advances through its own story in lockstep, for as many windows as
        // the longest story spans.
        for run in dataloader_train
            .iter()
            .map(|batch| batch.expect("dataloader batch"))
            .take(self.session.batch_limit(batches))
        {
            let b = self.session.begin_batch();
            // Built on the host by a worker, moved here (see `loader_device`).
            let run = run.to_device(&self.device);
            let [batch_size, _windows_seq_len, _pair] = run.inputs.dims();
            let windows = run.num_windows();
            let mut caches: Option<E::Caches> = None;
            // The run opens here. Window 0 gets what the model splices in
            // front of a sequence, and the cursor stops every later window
            // from getting it again. Empty for a model that splices nothing.
            let mut class = ClassCursors::stream();
            // Windows trained in this run, and the readouts of the last of
            // them.
            let mut depth = 0;
            let mut loss = f64::NAN;
            let mut lr = f64::NAN;

            for w in 0..windows {
                let (_training_step, window_lr) = self.session.begin_training_step(batch_size);
                lr = window_lr;
                let window = self.trained_windows;
                self.trained_windows += 1;
                if self.flags.max_vram_mib.is_some() {
                    vram::cleanup(&self.device, window, self.flags.vram_cleanup_every);
                }

                let (TrainOutput { grads, item }, final_caches) = window_gradients(
                    &model,
                    run.window(w),
                    caches.take(),
                    &mut class,
                    Some(window),
                    self.flags.max_vram_mib,
                );

                let meta = self.session.meta();
                loss_metric.update(&item.adapt(), meta).expect("metric update");
                acc_metric.update(&item.adapt(), meta).expect("metric update");
                iteration_speed_metric.update(&item.adapt(), meta).expect("metric update");

                let t3 = prof::opt_start();
                model.net = self.optim.step(model.example.learning_rates(lr), model.net, grads);
                prof::opt_end(t3);
                depth = w + 1;

                // The gate scores *this* window (`value()` is the last update,
                // `running_value()` the epoch average). Call it on every
                // window: window 0 opens the run in its statistics.
                loss = metric_current(loss_metric.value());
                let acc = metric_current(acc_metric.value());
                self.session.log_train(&[("loss", loss), ("acc", acc), ("window", w as f64)]);
                let admitted = self.frontier.admit(w, loss);
                if !admitted || depth == windows || self.session.is_exhausted() {
                    break;
                }
                // Advance the frontier: keep the values of the state, and drop
                // the graph that produced them.
                caches = Some(cache_detach(final_caches));
            }

            // This epoch will not see the windows that the gate dropped. So the
            // LR schedule (sized in windows, not in runs) skips them too.
            // Otherwise a stalling frontier would leave the cosine unfinished
            // at the last epoch.
            self.session.skip_training_steps(windows - depth);

            println!(
                "Epoch {}/{}, Batch {b:0>4}/{batches}, Windows {depth}/{windows} (mean {:.2}). \
                 Loss {loss:.4} ({:.3} bits/char), Acc {:0>6.2}, lr {lr:0>6.2e}, it/s {:.2}",
                epoch,
                config.training.num_epochs,
                self.frontier.mean_depth(),
                loss / std::f64::consts::LN_2,
                metric_current(acc_metric.value()),
                metric_current(iteration_speed_metric.value()),
            );

            if self.session.checkpoint_due() {
                self.app_args.save_model(&model.net);
                self.app_args.save_optim(&self.optim, self.session.progress());
            }

            if self.session.valid_due() {
                let valid_batches = self.session.cadence().valid_batches;
                println!("running validation (batch iteration limit: {valid_batches:?})");
                let valid_net = model.net.valid();
                self.epoch_valid(&valid_net, &model.example, epoch, valid_batches);

                // Sample a story into a new file for this batch, to watch the
                // text sharpen from noise into words into sentences. The
                // sampler gets the same seed every time, so successive samples
                // differ only by the model.
                let sample_path = self
                    .app_args
                    .artifacts_path
                    .join(format!("sample-epoch-{epoch}-batch-{b}.txt"));
                let sample = model.example.generate(
                    &valid_net,
                    &self.device,
                    None,
                    config.sample_chars,
                    config.sample_temperature,
                    config.training.seed,
                );
                std::fs::write(&sample_path, &sample).expect("failed to write the sample");
                println!("--- sample ---\n{sample}\n--- saved to {sample_path:?} ---");
            }

            if self.session.is_exhausted() {
                break;
            }
        }

        // Print the averaged training metrics
        println!(
            "Epoch {}/{}, Avg Loss {:.4}, Avg Acc: {}",
            epoch,
            config.training.num_epochs,
            metric_current(loss_metric.running_value()),
            metric_current(acc_metric.running_value()),
        );
        self.session.end_epoch(batches);

        model
    }

    /// Run validation over up to `valid_loop_limit` batches of stories, on
    /// `net`, a `valid()` network. Report the average loss (also as bits per
    /// character) and the next-character accuracy. The loop threads the state
    /// through each whole story, *ungated*. This is the one regime that
    /// exists, because the validation scores a story as inference generates
    /// it: opened once, and never started again part-way through. The averages
    /// also go to the metrics log of the session.
    fn epoch_valid<E: LmExample>(
        &mut self,
        net: &E::Network,
        example: &E,
        epoch: usize,
        valid_loop_limit: Option<usize>,
    ) {
        let config = self.config;
        let dataloader_valid = std::sync::Arc::clone(&self.dataloader_valid);
        let valid_loop_limit = valid_loop_limit.unwrap_or(usize::MAX);
        let valid_num_items = dataloader_valid.num_items();
        let mut metric_meta = MetricMetadata {
            progress: Progress::new(0, valid_num_items, None),
            iteration: Some(0),
            lr: Some(config.training.lr.get_lr(0).into()),
        };

        let mut loss_metric = PerCharLoss::default();
        let mut acc_metric = burn::train::metric::AccuracyMetric::new().with_pad_token(PAD_TARGET);

        // validation loop
        let mut batches = 0;
        for run in dataloader_valid
            .iter()
            .map(|batch| batch.expect("dataloader batch"))
            .take(valid_loop_limit)
        {
            batches += 1;
            let run = run.to_device(&self.device);
            let [batch_size, _windows_seq_len, _pair] = run.inputs.dims();
            let mut caches: Option<E::Caches> = None;
            let mut class = ClassCursors::stream();

            for w in 0..run.num_windows() {
                metric_meta.iteration = Some(metric_meta.iteration.unwrap() + 1);
                metric_meta.progress.items_processed += batch_size;

                // The validation ignores the extra loss.
                let LmWindow {
                    output,
                    caches: final_caches,
                    ..
                } = example.forward_window(net, run.window(w), caches.take(), &mut class, None);
                loss_metric.update(&output);
                acc_metric.update(&output.adapt(), &metric_meta).expect("metric update");
                caches = Some(final_caches);
            }
        }

        // Print the averaged validation metrics.
        let loss = loss_metric.value();
        let bits = loss / std::f64::consts::LN_2;
        let primary_bits = loss_metric.primary() / std::f64::consts::LN_2;
        let case_bits = bits - primary_bits;
        let acc = metric_current(acc_metric.running_value());
        self.session.log_valid(
            "valid",
            &[
                ("loss", loss),
                ("bits", bits),
                ("primary_bits", primary_bits),
                ("case_bits", case_bits),
                ("acc", acc),
                ("batches", batches as f64),
            ],
        );
        println!(
            "Epoch {}/{}, Avg Valid Loss {loss:.4} ({bits:.3} bits/char: primary {primary_bits:.3} \
             + case {case_bits:.3}), Avg Valid Acc: {acc}",
            epoch, config.training.num_epochs,
        );
    }
}

/// The next-character cross-entropy for one window of a batch of stories.
///
/// Two things separate it from a plain flatten-and-score:
///
/// - **It reads a longer output, not a trimmed one.** A forward can return
///   more positions than it got: `lead = out_len - seq_len`, when the model
///   spliced something in front of the window. The *last* of those extra
///   positions stands immediately before the first user token. So the function
///   scores it against **that token**: the first character of the story. It
///   drops the earlier `lead - 1` positions, because their prefix is shorter
///   than any prefix that the sequence has later. `lead = 0` (a model that
///   splices nothing) is the plain case, and nothing here applies.
///
///   The model alone decides whether that position exists and what it puts
///   there. This function only makes sure that, if it *is* the opening of the
///   sequence, it trains as one. Otherwise the first character of each story
///   would be the one character that is never scored. For a model that opens
///   sequences that way, it is also the exact position where an unprompted
///   sample starts.
/// - **Padding never reaches the loss.** Stories differ in length, so `scored`
///   gives the number of leading real positions in each row. A mask removes
///   the other positions from the cross-entropy. The function normalizes the
///   mean of the cross-entropy by the real count. The other positions carry
///   [`PAD_TARGET`], so the accuracy is also per real character.
///
/// Every shape here is that of the window, whatever the lengths of its
/// stories. A gather of the real positions would give each window its own row
/// count. On cubecl backends, every distinct shape that a launch sees costs a
/// cached metadata buffer, which slows every later allocation
/// (tracel-ai/burn#5751). For the same reason, the function sums the real count
/// on the device, and does not pass it as a host scalar. Kernel scalars are
/// also part of the key of that cache.
///
/// The logits are `[batch, out_len, VOCAB_SIZE + 1]` (the vocab logits, then
/// the case logit), and the inputs and targets are pairs. The module header
/// gives the loss of one position.
pub fn lm_output(
    logits: Tensor<3>,
    inputs: Tensor<3, Int>,
    targets: Tensor<3, Int>,
    scored: &[usize],
) -> ClassificationOutput {
    let [batch_size, seq_len, 2] = targets.dims() else {
        panic!("the targets are pairs (id, flag): {:?}", targets.dims())
    };
    let [_, out_len, _] = logits.dims();
    assert_eq!([batch_size, out_len, VOCAB_SIZE + 1], logits.dims());
    assert_eq!(batch_size, scored.len());
    assert!(out_len >= seq_len, "the forward dropped user positions");

    // The opening readout, when this window's forward spliced anything in.
    let lead = out_len - seq_len;
    let (logits, targets, scored) = match lead {
        0 => (logits, targets, scored.to_vec()),
        _ => (
            logits.narrow(1, lead - 1, seq_len + 1),
            Tensor::cat(vec![inputs.narrow(1, 0, 1), targets], 1),
            scored.iter().map(|&n| (n + 1).min(seq_len + 1)).collect(),
        ),
    };
    let positions = logits.dims()[1];
    let rows = batch_size * positions;
    let device = logits.device();
    assert!(
        scored.iter().any(|&n| n > 0),
        "a scored window holds at least one token"
    );

    // Padding, as a flat mask over the `[batch · positions]` axis. The real
    // positions of a row are its first `scored` positions, and the padding
    // comes after them.
    let scored: Vec<i32> = scored.iter().map(|&n| n as i32).collect();
    let scored_bp = Tensor::<1, Int>::from_ints(scored.as_slice(), &device)
        .reshape([batch_size, 1])
        .expand([batch_size, positions]);
    let pad = Tensor::<1, Int>::arange(0..positions as i64, &device)
        .reshape([1, positions])
        .expand([batch_size, positions])
        .greater_equal(scored_bp)
        .reshape([rows]);
    masked_output(logits.reshape([rows, VOCAB_SIZE + 1]), targets.reshape([rows, 2]), pad)
}

/// [`lm_output`] for a batch of packed rows ([`TinyStoriesBatch::packed`]).
/// The forward keeps the shape of the rows (the opening slots are in them),
/// and `score_bs` marks the scored positions.
pub fn lm_output_packed(
    logits: Tensor<3>,
    targets: Tensor<3, Int>,
    score_bs: Tensor<2, Bool>,
) -> ClassificationOutput {
    let [batch_size, width, 2] = targets.dims() else {
        panic!("the targets are pairs (id, flag): {:?}", targets.dims())
    };
    assert_eq!([batch_size, width, VOCAB_SIZE + 1], logits.dims());
    assert_eq!([batch_size, width], score_bs.dims());
    let rows = batch_size * width;
    let pad = score_bs.bool_not().reshape([rows]);
    masked_output(logits.reshape([rows, VOCAB_SIZE + 1]), targets.reshape([rows, 2]), pad)
}

/// The loss of `logits` (`[rows, VOCAB_SIZE + 1]`) against the target pairs
/// `targets` (`[rows, 2]`), with the rows of `pad` (`true`) left out. The loss
/// of a row is the cross-entropy of its id, plus the binary cross-entropy of
/// its case flag when the id is a letter ([`case_nll`]). The loss is their
/// sum over the other rows, divided by the count of those rows. The output
/// keeps the vocab logits, and the ids as its targets ([`PAD_TARGET`] at the
/// padding), for the accuracy.
fn masked_output(logits: Tensor<2>, targets: Tensor<2, Int>, pad: Tensor<1, Bool>) -> ClassificationOutput {
    let [rows, 2] = targets.dims() else {
        panic!("the targets are pairs (id, flag): {:?}", targets.dims())
    };
    let id_r = targets.clone().narrow(1, 0, 1).reshape([rows]);
    let flag_r = targets.narrow(1, 1, 1).reshape([rows]);
    let vocab_rv = logits.clone().narrow(1, 0, VOCAB_SIZE);
    let case_r = logits.narrow(1, VOCAB_SIZE, 1).reshape([rows]);
    let nll = burn::tensor::activation::log_softmax(vocab_rv.clone(), 1)
        .gather(1, id_r.clone().reshape([rows, 1]))
        .reshape([rows])
        .neg()
        .mask_fill(pad.clone(), 0);
    let letter = id_r.clone().greater_equal_elem(FIRST_LETTER as i64);
    let unscored = pad.clone().bool_or(letter.bool_not());
    let case = case_nll(case_r, flag_r).mask_fill(unscored, 0);
    let real = pad.clone().bool_not().float();
    let loss = (nll.sum() + case.sum()) / real.sum();
    let targets = id_r.mask_fill(pad, PAD_TARGET as i64);

    ClassificationOutput::new(loss, vocab_rv, targets)
}

/// The binary cross-entropy of a case logit `z` against its flag `y` (0 or
/// 1): `−log σ(z)` for a 1, `−log σ(−z)` for a 0. As `softplus(z) − y·z`, with
/// `softplus(z) = max(z, 0) + log(1 + e^(−|z|))`, which has no overflow for a
/// large `|z|`.
pub fn case_nll<const D: usize>(z: Tensor<D>, y: Tensor<D, Int>) -> Tensor<D> {
    let softplus = z.clone().clamp_min(0) + z.clone().abs().neg().exp().log1p();
    softplus - y.float() * z
}

/// The target of a padded position in the [`ClassificationOutput`] of
/// [`lm_output`]. It is one past the vocabulary, so no prediction matches it,
/// and `AccuracyMetric::with_pad_token(PAD_TARGET)` leaves it out.
pub const PAD_TARGET: usize = VOCAB_SIZE;

/// The mean validation loss per **character**. The metric weights the mean of
/// each window (already per real character) by its real positions. So a late
/// window with a few characters of one long story weighs as those characters,
/// not as a whole window. Burn's `LossMetric` weights by the length of the
/// loss tensor, and the fixed shapes of [`lm_output`] do not tie that length
/// to the real count.
///
/// It also keeps the primary part (the cross-entropy of the ids). It computes
/// that part again from the vocab logits of the output.
#[derive(Default)]
struct PerCharLoss {
    sum: f64,
    primary: f64,
    count: f64,
}

impl PerCharLoss {
    fn update(&mut self, output: &ClassificationOutput) {
        let [rows, _] = output.output.dims();
        let pad = output.targets.clone().equal_elem(PAD_TARGET as i64);
        let count = pad.clone().bool_not().int().sum().into_scalar::<i64>() as f64;
        let ids = output.targets.clone().mask_fill(pad.clone(), 0).reshape([rows, 1]);
        let primary = burn::tensor::activation::log_softmax(output.output.clone(), 1)
            .gather(1, ids)
            .reshape([rows])
            .neg()
            .mask_fill(pad, 0)
            .sum()
            .into_scalar::<f64>();
        self.sum += output.loss.clone().into_scalar::<f64>() * count;
        self.primary += primary;
        self.count += count;
    }

    /// The loss per character: the primary part plus the case part.
    fn value(&self) -> f64 {
        self.sum / self.count
    }

    /// The primary part of [`Self::value`].
    fn primary(&self) -> f64 {
        self.primary / self.count
    }
}
