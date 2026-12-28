//! The tests of the loss of a window and of the LM loop.
//!
//! The loss of [`lm_output`] against a host reference. At each real position,
//! the reference takes the cross-entropy of the id, plus the binary
//! cross-entropy of the case flag on a letter. It divides the sum of these
//! losses by the number of real positions. The padding and the flags of the
//! symbols do not count. [`case_nll`] stays finite for a large logit.
//!
//! The loop tests run [`train_epochs`] with a fake [`LmExample`], on stories
//! in memory, with plain SGD (an update is `p − lr·g`). The network of the
//! fake holds two parameters of `VOCAB_SIZE + 1` logits, the same at each
//! position. The final cache of a window is the cache that it got plus the two
//! parameters: the logits of the window. The fake records each call of its
//! methods. The tests assert that:
//!
//! - window 0 of a story gets no caches, and window `w > 0` gets the final
//!   caches of window `w − 1`. The update of each training step is the closed
//!   form of its window alone. Without the detach of the carried caches, the
//!   backward of window `w` reaches the graph of window `w − 1`. The backward
//!   of window `w − 1` consumed that graph, so Burn panics.
//! - the training forwards get the count of the training windows of the
//!   call: `0, 1, …`, across the epochs. The validation forwards get `None`.
//! - the update includes the gradient of the extra loss. The `loss` of each
//!   `train` line of the metrics log is the LM loss alone.
//! - the extra pass gets the positions of the window (batch size · window
//!   length), and the update includes its gradient. `end_training_step` runs
//!   once for each training step, after the forward and the extra pass.
//! - each learning rate group updates at its own rate, from the LR of the LR
//!   schedule at that training step.
//! - the epoch loop stops at a budget that ends inside the second epoch. The
//!   metrics log then holds these lines, in order:
//!   1. the `start` line,
//!   2. a capped validation at training step 0,
//!   3. the `train` lines, with the validations of the cadence,
//!   4. a full validation at the end of each epoch, the last included.
//!
//!   The saved model is the returned network, and the saved progress is at the
//!   last training step. This example gives only the members that the trait
//!   requires.
//! - Burn's `TrainStep` gives the output of the forward from a zero state,
//!   with no window index. Its gradients are the closed form of the window
//!   with its extra loss and its extra pass, and it ends the training step
//!   once. `InferenceStep` gives the output of the forward from a zero state.

use super::{FrontierGate, LmExample, LmModel, LmWindow, PAD_TARGET, TinyStoriesConfig, case_nll, lm_output, train_epochs};
use crate::examples::cli::{AppArgs, MODEL_NAME, RECORD_EXT, TrainingStepFlags, load_progress};
use crate::examples::device::loader_device;
use crate::examples::session::TrainingProgress;
use crate::examples::tiny_stories::dataset::{
    FIRST_LETTER, TinyStoriesBatch, TinyStoriesBatcher, TinyStoriesItem, VOCAB, VOCAB_SIZE,
};
use crate::examples::training::{LinearLr, Lr, OptimizerConfig, TrainingConfig};
use crate::optim::SgdConfig;
use crate::utils::ClassCursors;
use crate::utils::test_helpers::{dtype_tol, max_rel_diff, test_device};
use burn::data::dataloader::{DataLoaderBuilder, batcher::Batcher};
use burn::data::dataset::InMemDataset;
use burn::lr_scheduler::module_lr_scheduler::{ModuleLearningRate, ModuleLrScheduler};
use burn::module::{Param, ParamGroup};
use burn::prelude::*;
use burn::store::ModuleRecord;
use burn::tensor::{Distribution, einsum};
use burn::train::{ClassificationOutput, InferenceStep, TrainOutput, TrainStep};
use std::cell::RefCell;
use std::ffi::OsString;
use temp_dir::TempDir;

#[test]
fn the_loss_adds_the_case_of_the_letters() {
    let device = test_device();
    let (batch, seq) = (2, 5);
    let logits = Tensor::<3>::random([batch, seq, VOCAB_SIZE + 1], Distribution::Normal(0.0, 2.0), &device);
    // Letters and symbols, both flags. A flag on a symbol must not count.
    let pairs: Vec<[i32; 2]> = (0..batch * seq)
        .map(|k| {
            let id = if k % 3 == 0 { k % FIRST_LETTER } else { FIRST_LETTER + k % 26 };
            [id as i32, (k % 2) as i32]
        })
        .collect();
    let targets = Tensor::<1, Int>::from_ints(pairs.concat().as_slice(), &device).reshape([batch, seq, 2]);
    let inputs = targets.zeros_like();
    // Row 1 has 2 real positions, then padding.
    let scored = [seq, 2];
    let out = lm_output(logits.clone(), inputs, targets, &scored);

    let values: Vec<f32> = logits.into_data().try_into_vec_as().unwrap();
    let (mut sum, mut real) = (0.0f64, 0.0f64);
    for b in 0..batch {
        for s in 0..scored[b] {
            let row = &values[(b * seq + s) * (VOCAB_SIZE + 1)..(b * seq + s + 1) * (VOCAB_SIZE + 1)];
            let [id, flag] = pairs[b * seq + s];
            let max = row[..VOCAB_SIZE].iter().fold(f32::MIN, |a, &x| a.max(x)) as f64;
            let log_z = max + row[..VOCAB_SIZE].iter().map(|&x| (x as f64 - max).exp()).sum::<f64>().ln();
            sum += log_z - row[id as usize] as f64;
            if id as usize >= FIRST_LETTER {
                let z = row[VOCAB_SIZE] as f64;
                let p_upper = 1.0 / (1.0 + (-z).exp());
                sum -= if flag == 1 { p_upper.ln() } else { (1.0 - p_upper).ln() };
            }
            real += 1.0;
        }
    }
    let want = sum / real;
    let got = out.loss.into_scalar::<f64>();
    assert!((got - want).abs() < f64::from(dtype_tol(1e-4)) * want, "loss {got} against {want}");

    // The accuracy reads the vocab logits, and the padding has its own target.
    assert_eq!(out.output.dims(), [batch * seq, VOCAB_SIZE]);
    let ids: Vec<i64> = out.targets.into_data().try_into_vec_as().unwrap();
    let pad: Vec<bool> = ids.iter().map(|&t| t == PAD_TARGET as i64).collect();
    let want_pad: Vec<bool> = (0..batch * seq).map(|k| k % seq >= scored[k / seq]).collect();
    assert_eq!(pad, want_pad);
}

#[test]
fn case_nll_is_finite_for_a_large_logit() {
    let device = test_device();
    let z = Tensor::<1>::from_floats([-60.0, -1.0, 0.0, 1.0, 60.0], &device);
    for flag in [0, 1] {
        let y = Tensor::<1, Int>::from_ints([flag; 5], &device);
        let nll: Vec<f32> = case_nll(z.clone(), y).into_data().try_into_vec_as().unwrap();
        assert!(nll.iter().all(|x| x.is_finite() && *x >= 0.0), "flag {flag}: {nll:?}");
        // At z = 0, both flags cost ln 2.
        assert!((nll[2] - std::f32::consts::LN_2).abs() < dtype_tol(1e-4), "flag {flag}: {nll:?}");
    }
}

// ===========================================================================
// The LM loop, with a fake example
// ===========================================================================

/// The logits of the fake: the vocab, then the case.
const LOGITS: usize = VOCAB_SIZE + 1;
const SEQ_LEN: usize = 4;
const BATCH: usize = 2;
/// The windows of each story. A story of 10 to 13 characters has 9 to 12
/// scored positions, so 3 windows of `SEQ_LEN`.
const WINDOWS: usize = 3;
const TRAIN_STORIES: [&str; 6] = [
    "Tom ran up.",
    "A cat sat.",
    "Lily is sad.",
    "Max hid it!",
    "The dog won.",
    "Big Sun, hi.",
];
const VALID_STORIES: [&str; 4] = ["Ann can go.", "Bob was ok.", "We sing now.", "It is Red."];
/// The training steps of an epoch: each batch of stories is one run of
/// [`WINDOWS`] windows.
const STEPS_PER_EPOCH: usize = TRAIN_STORIES.len() / BATCH * WINDOWS;
const EPOCHS: usize = 2;
/// The extra loss of the fake: `EXTRA_LOSS_SCALE · Σ first²`.
const EXTRA_LOSS_SCALE: f64 = 0.3;
/// The loss of the extra pass of the fake:
/// `EXTRA_PASS_SCALE · positions · Σ second²`.
const EXTRA_PASS_SCALE: f64 = 0.01;
/// The rate of the group of `second`, as a share of the LR.
const SECOND_LR: f64 = 0.25;

/// The network of the fake: two parameters of logits.
#[derive(Module, Debug)]
struct FakeNet {
    first: Param<Tensor<1>>,
    second: Param<Tensor<1>>,
}

impl FakeNet {
    /// Small values that differ at each logit.
    fn new(device: &Device) -> Self {
        let values = |scale: f64, phase: f64| -> Tensor<1> {
            let values: Vec<f32> = (0..LOGITS)
                .map(|v| (scale * (0.7 * v as f64 + phase).sin()) as f32)
                .collect();
            Tensor::from_floats(values.as_slice(), device)
        };
        Self {
            first: Param::from_tensor(values(0.3, 0.0)),
            second: Param::from_tensor(values(0.2, 1.0)),
        }
    }

    /// The values of the two parameters.
    fn values(&self) -> (Vec<f64>, Vec<f64>) {
        (host(self.first.val()), host(self.second.val()))
    }
}

fn host<const D: usize>(tensor: Tensor<D>) -> Vec<f64> {
    tensor.try_into_vec_as().expect("a host read")
}

/// One call of [`LmExample::forward_window`], with the values that it got.
#[derive(Clone, Debug)]
struct Forward {
    window: Option<u64>,
    /// Whether `net` is the training network (autodiff), not a `valid()` copy.
    training: bool,
    first: Vec<f64>,
    second: Vec<f64>,
    /// The caches that the forward got, and its final caches, `[rows · LOGITS]`.
    caches: Option<Vec<f64>>,
    final_caches: Vec<f64>,
    /// The target pairs `[rows, seq_len, 2]`, and the real positions of each row.
    targets: Vec<i64>,
    scored: Vec<usize>,
}

/// One call of a method of the fake.
#[derive(Clone, Debug)]
enum Call {
    Forward(Box<Forward>),
    ExtraPass { positions: usize },
    EndTrainingStep,
    LearningRates { lr: f64 },
    Generate,
}

/// The fake example. Its logits are the sum of the parameters of its network
/// and of the caches that a window gets.
#[derive(Default)]
struct Fake {
    /// Give the extra loss `EXTRA_LOSS_SCALE · Σ first²` in each window.
    extra_loss: bool,
    /// Run the extra pass, with the loss `EXTRA_PASS_SCALE · positions · Σ second²`.
    extra_pass: bool,
    /// Give `second` a group of its own, at `SECOND_LR` times the LR.
    groups: bool,
    calls: RefCell<Vec<Call>>,
}

impl LmExample for Fake {
    type Network = FakeNet;
    type Caches = Tensor<2>;

    /// The subscript `v` is the logit axis, `[LOGITS]`.
    fn forward_window(
        &self,
        net: &FakeNet,
        batch: TinyStoriesBatch,
        caches: Option<Tensor<2>>,
        _class: &mut ClassCursors,
        window: Option<u64>,
    ) -> LmWindow<Tensor<2>> {
        let TinyStoriesBatch {
            inputs, targets, scored, ..
        } = batch;
        let [rows, seq_len, _pair] = inputs.dims();
        let sum = net.first.val() + net.second.val();
        // The logits of each row, `[rows, LOGITS]`: the cache that the window
        // got (zeros for none), plus the parameters.
        let start = caches
            .clone()
            .unwrap_or_else(|| Tensor::zeros([rows, LOGITS], &sum.device()));
        let row_logits = start + sum.clone().reshape([1, LOGITS]).expand([rows, LOGITS]);
        assert_eq!(row_logits.dims(), [rows, LOGITS]);
        let logits = row_logits.clone().reshape([rows, 1, LOGITS]).expand([rows, seq_len, LOGITS]);
        let output = lm_output(logits, inputs, targets.clone(), &scored);
        let extra_loss = self.extra_loss.then(|| {
            let first_v = net.first.val();
            einsum!("v,v->", &first_v, &first_v) * EXTRA_LOSS_SCALE
        });
        let (first, second) = net.values();
        self.calls.borrow_mut().push(Call::Forward(Box::new(Forward {
            window,
            training: sum.is_autodiff(),
            first,
            second,
            caches: caches.map(host),
            final_caches: host(row_logits.clone()),
            targets: targets.try_into_vec_as().expect("a host read"),
            scored,
        })));
        LmWindow {
            output,
            extra_loss,
            caches: row_logits,
        }
    }

    fn learning_rates(&self, lr: f64) -> ModuleLearningRate {
        self.calls.borrow_mut().push(Call::LearningRates { lr });
        match self.groups {
            false => lr.into(),
            true => ModuleLrScheduler::new(lr)
                .with_group(ParamGroup::from_predicate("second"), lr * SECOND_LR)
                .step(),
        }
    }

    /// The subscript `v` is the logit axis, `[LOGITS]`.
    fn extra_pass(&self, net: &FakeNet, device: &Device, positions: usize) -> Option<Tensor<1>> {
        self.calls.borrow_mut().push(Call::ExtraPass { positions });
        self.extra_pass.then(|| {
            // A batch of its own, `[LOGITS]`, on the device of the batches.
            let weight_v = Tensor::<1>::full([LOGITS], EXTRA_PASS_SCALE * positions as f64, device);
            let second_v = net.second.val();
            einsum!("v,v,v->", &second_v, &second_v, weight_v)
        })
    }

    fn end_training_step(&self) {
        self.calls.borrow_mut().push(Call::EndTrainingStep);
    }

    fn generate(
        &self,
        _net: &FakeNet,
        _device: &Device,
        _prompt: Option<&str>,
        _n_chars: usize,
        _temperature: f64,
        _seed: u64,
    ) -> String {
        self.calls.borrow_mut().push(Call::Generate);
        "a fake story".to_owned()
    }
}

impl Call {
    /// The name of the call, for a message.
    fn name(&self) -> String {
        match self {
            Call::Forward(_) => "forward".to_owned(),
            Call::ExtraPass { positions } => format!("extra pass at {positions} positions"),
            Call::EndTrainingStep => "end".to_owned(),
            Call::LearningRates { .. } => "rates".to_owned(),
            Call::Generate => "generate".to_owned(),
        }
    }

    fn forward(&self) -> Option<&Forward> {
        match self {
            Call::Forward(forward) => Some(forward),
            _ => None,
        }
    }

    fn lr(&self) -> Option<f64> {
        match self {
            Call::LearningRates { lr } => Some(*lr),
            _ => None,
        }
    }
}

fn names(calls: &[Call]) -> Vec<String> {
    calls.iter().map(Call::name).collect()
}

/// The forwards of the training steps, in order.
fn training_forwards(calls: &[Call]) -> Vec<&Forward> {
    calls.iter().filter_map(Call::forward).filter(|f| f.training).collect()
}

/// The LR that each optimizer update gave the example, in order.
fn update_lrs(calls: &[Call]) -> Vec<f64> {
    calls.iter().filter_map(Call::lr).collect()
}

/// The items of `stories`.
fn stories(stories: &[&str]) -> Vec<TinyStoriesItem> {
    stories
        .iter()
        .map(|story| TinyStoriesItem {
            tokens: VOCAB.encode_cased(story),
        })
        .collect()
}

fn dataloader(texts: &[&str]) -> super::Dataloader {
    let items = stories(texts);
    for (item, text) in items.iter().zip(texts) {
        assert_eq!((item.tokens.len() - 1).div_ceil(SEQ_LEN), WINDOWS, "{text:?}");
    }
    DataLoaderBuilder::new(TinyStoriesBatcher::new(SEQ_LEN))
        .batch_size(BATCH)
        .set_device(loader_device(&test_device()))
        .build(InMemDataset::new(items))
}

/// The LR schedule: a ramp down over the training steps of the run, so each
/// training step has its own LR.
fn config() -> TinyStoriesConfig {
    let training = TrainingConfig::new(OptimizerConfig::new(SgdConfig::new().into()))
        .with_num_epochs(EPOCHS)
        .with_batch_size(BATCH)
        .with_lr(Lr::Linear(LinearLr::new(0.5, 0.1, EPOCHS * STEPS_PER_EPOCH)));
    TinyStoriesConfig::new(training)
        .with_seq_len(SEQ_LEN)
        .with_frontier(FrontierGate::Always)
}

/// Run [`train_epochs`] on `example` with [`config`] and the CLI `flags`, in a
/// new artifacts directory. Return the trained pair and the directory.
fn run<E: LmExample<Network = FakeNet>>(example: E, flags: &[&str]) -> (LmModel<E>, TempDir) {
    run_with(example, config(), flags)
}

/// [`run`] with `config`.
fn run_with<E: LmExample<Network = FakeNet>>(
    example: E,
    config: TinyStoriesConfig,
    flags: &[&str],
) -> (LmModel<E>, TempDir) {
    let dir = TempDir::with_prefix("burn-stack-lm-test-").expect("a scratch directory");
    let device = test_device().autodiff();
    let mut args: Vec<OsString> = vec!["-a".into(), dir.path().into()];
    args.extend(flags.iter().map(OsString::from));
    let app_args = AppArgs::parse_from(args, "unused-").expect("valid flags");
    let model = LmModel {
        net: FakeNet::new(&device),
        example,
    };
    let model = train_epochs(
        model,
        &config,
        SgdConfig::new().init(),
        TrainingProgress::new(),
        dataloader(&TRAIN_STORIES),
        dataloader(&VALID_STORIES),
        &app_args,
        &device,
        &TrainingStepFlags::default(),
    );
    (model, dir)
}

/// The largest difference of `got` from `want`, relative to the largest
/// magnitude of `want` (see [`max_rel_diff`]).
fn rel_diff(got: &[f64], want: &[f64]) -> f32 {
    let device = test_device();
    let tensor = |values: &[f64]| {
        let values: Vec<f32> = values.iter().map(|&x| x as f32).collect();
        Tensor::<1>::from_floats(values.as_slice(), &device)
    };
    max_rel_diff(tensor(got), tensor(want))
}

/// The LM loss of `forward`, and the sum over the rows of its gradient by the
/// logits of a row. This is the closed form of [`lm_output`] on logits that
/// are the same at each position of a row.
///
/// Row `b` has the logits `z_b`. Each real position adds
/// `log Σ exp(z_b) − z_b[id]`, and on a letter, `softplus(c) − flag·c` with
/// `c` the case logit. The loss divides the sum by the count `n` of the real
/// positions. So the gradient by the vocab logits of row `b` is
/// `(scored_b · softmax(z_b) − counts_b) / n`, and by its case logit
/// `Σ (σ(c) − flag) / n` over its letters.
fn lm_closed_form(forward: &Forward) -> (f64, Vec<f64>) {
    let rows = forward.scored.len();
    let seq_len = forward.targets.len() / (2 * rows);
    let start = forward.caches.clone().unwrap_or(vec![0.0; rows * LOGITS]);
    let n: usize = forward.scored.iter().sum();
    let (mut loss, mut grad) = (0.0, vec![0.0; LOGITS]);
    for b in 0..rows {
        let z: Vec<f64> = (0..LOGITS)
            .map(|v| start[b * LOGITS + v] + forward.first[v] + forward.second[v])
            .collect();
        let max = z[..VOCAB_SIZE].iter().copied().fold(f64::MIN, f64::max);
        let log_norm = max + z[..VOCAB_SIZE].iter().map(|&x| (x - max).exp()).sum::<f64>().ln();
        let case = z[VOCAB_SIZE];
        for s in 0..forward.scored[b] {
            let k = 2 * (b * seq_len + s);
            let (id, flag) = (forward.targets[k] as usize, forward.targets[k + 1] as f64);
            loss += log_norm - z[id];
            for (v, g) in grad.iter_mut().take(VOCAB_SIZE).enumerate() {
                *g += (z[v] - log_norm).exp();
            }
            grad[id] -= 1.0;
            if id >= FIRST_LETTER {
                loss += case.exp().ln_1p() - flag * case;
                grad[VOCAB_SIZE] += 1.0 / (1.0 + (-case).exp()) - flag;
            }
        }
    }
    (loss / n as f64, grad.iter().map(|g| g / n as f64).collect())
}

/// The gradients of the training step of `forward` by `first` and by
/// `second`: the LM loss, plus the extra loss and the extra pass of `fake`.
fn closed_form_grads(fake: &Fake, forward: &Forward) -> (Vec<f64>, Vec<f64>) {
    let (_, lm) = lm_closed_form(forward);
    let positions = (BATCH * SEQ_LEN) as f64;
    let first = (0..LOGITS)
        .map(|v| lm[v] + if fake.extra_loss { 2.0 * EXTRA_LOSS_SCALE * forward.first[v] } else { 0.0 })
        .collect();
    let second = (0..LOGITS)
        .map(|v| {
            lm[v] + if fake.extra_pass { 2.0 * EXTRA_PASS_SCALE * positions * forward.second[v] } else { 0.0 }
        })
        .collect();
    (first, second)
}

/// Assert that each training step of the run of `model` updates the
/// parameters by the closed form of its window: `p − lr·g`, with the LR of
/// its group. The parameters after a training step are those of the next
/// training forward, or of the returned network after the last.
fn assert_updates(model: &LmModel<Fake>) {
    let calls = model.example.calls.borrow();
    let forwards = training_forwards(&calls);
    let rates = update_lrs(&calls);
    assert_eq!(rates.len(), forwards.len(), "one optimizer update for each training forward");
    for (k, forward) in forwards.iter().enumerate() {
        let (grad_first, grad_second) = closed_form_grads(&model.example, forward);
        let lr_second = rates[k] * if model.example.groups { SECOND_LR } else { 1.0 };
        let update = |p: &[f64], g: &[f64], lr: f64| -> Vec<f64> { p.iter().zip(g).map(|(p, g)| p - lr * g).collect() };
        let want_first = update(&forward.first, &grad_first, rates[k]);
        let want_second = update(&forward.second, &grad_second, lr_second);
        let (got_first, got_second) = match forwards.get(k + 1) {
            Some(next) => (next.first.clone(), next.second.clone()),
            None => model.net.values(),
        };
        let d = rel_diff(&got_first, &want_first);
        assert!(d < dtype_tol(1e-5), "training step {k}: `first` differs from the closed form by {d}");
        let d = rel_diff(&got_second, &want_second);
        assert!(d < dtype_tol(1e-5), "training step {k}: `second` differs from the closed form by {d}");
    }
}

/// The lines of the metrics log in `dir`.
fn log_lines(dir: &TempDir) -> Vec<String> {
    let text = std::fs::read_to_string(dir.path().join("metrics.jsonl")).expect("the metrics log");
    text.lines().map(str::to_owned).collect()
}

/// The text of the value of `key` in a line of the metrics log.
fn field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let label = format!("\"{key}\":");
    let rest = &line[line.find(&label)? + label.len()..];
    let end = rest.find([',', '}']).expect("a value ends with `,` or `}`");
    Some(rest[..end].trim_matches('"'))
}

/// The number of `key` in a line of the metrics log.
fn number(line: &str, key: &str) -> f64 {
    let value = field(line, key).unwrap_or_else(|| panic!("no {key:?} in {line}"));
    value.parse().unwrap_or_else(|_| panic!("{key:?} is not a number in {line}"))
}

#[test]
fn a_window_starts_from_the_final_caches_of_the_window_before_it() {
    let (model, _dir) = run(Fake::default(), &[]);
    {
        let calls = model.example.calls.borrow();
        let forwards = training_forwards(&calls);
        assert_eq!(forwards.len(), EPOCHS * STEPS_PER_EPOCH);
        for (k, forward) in forwards.iter().enumerate() {
            match k % WINDOWS {
                0 => assert!(forward.caches.is_none(), "training forward {k} opens a story"),
                _ => assert_eq!(
                    forward.caches.as_ref(),
                    Some(&forwards[k - 1].final_caches),
                    "training forward {k}"
                ),
            }
        }
    }
    assert_updates(&model);
}

#[test]
fn the_training_forwards_count_the_windows_of_the_call() {
    // A validation every 4 training steps runs between the training forwards.
    let (model, _dir) = run(Fake::default(), &["--valid-every", "4"]);
    let calls = model.example.calls.borrow();
    let forwards: Vec<&Forward> = calls.iter().filter_map(Call::forward).collect();
    let training: Vec<Option<u64>> = forwards.iter().filter(|f| f.training).map(|f| f.window).collect();
    let want: Vec<Option<u64>> = (0..(EPOCHS * STEPS_PER_EPOCH) as u64).map(Some).collect();
    assert_eq!(training, want, "the training forwards count from 0, across the epochs");
    let first = forwards.iter().position(|f| f.training).unwrap();
    let last = forwards.iter().rposition(|f| f.training).unwrap();
    assert!(
        forwards[first..last].iter().any(|f| !f.training),
        "a validation runs between two training forwards"
    );
    for forward in forwards.iter().filter(|f| !f.training) {
        assert_eq!(forward.window, None, "a validation forward has no window index");
    }
}

#[test]
fn the_extra_loss_trains_and_the_metrics_report_the_lm_loss() {
    let fake = Fake {
        extra_loss: true,
        ..Fake::default()
    };
    let (model, dir) = run(fake, &[]);
    assert_updates(&model);
    let calls = model.example.calls.borrow();
    let forwards = training_forwards(&calls);
    let train: Vec<String> = log_lines(&dir)
        .into_iter()
        .filter(|line| field(line, "event") == Some("train"))
        .collect();
    assert_eq!(train.len(), forwards.len(), "one train line for each training step");
    for (k, (line, forward)) in train.iter().zip(&forwards).enumerate() {
        let (want, _) = lm_closed_form(forward);
        let d = rel_diff(&[number(line, "loss")], &[want]);
        assert!(d < dtype_tol(1e-5), "train line {k}: the loss differs from the LM loss by {d}");
    }
}

#[test]
fn the_extra_pass_gets_the_positions_and_adds_its_gradients() {
    let fake = Fake {
        extra_pass: true,
        ..Fake::default()
    };
    let (model, _dir) = run(fake, &["--valid-every", "4"]);
    assert_updates(&model);
    // The calls of the training steps: no validation forward, no sample.
    let calls = model.example.calls.borrow();
    let training_calls: Vec<String> = calls
        .iter()
        .filter(|call| call.forward().is_none_or(|f| f.training) && !matches!(call, Call::Generate))
        .map(Call::name)
        .collect();
    let calls_of_one = ["forward", "extra pass at 8 positions", "end", "rates"];
    assert_eq!(BATCH * SEQ_LEN, 8);
    let want: Vec<String> = (0..EPOCHS * STEPS_PER_EPOCH)
        .flat_map(|_| calls_of_one.map(str::to_owned))
        .collect();
    assert_eq!(training_calls, want);
}

#[test]
fn each_group_trains_at_its_own_rate_from_the_lr_schedule() {
    let fake = Fake {
        groups: true,
        ..Fake::default()
    };
    let (model, _dir) = run(fake, &[]);
    assert_updates(&model);
    // The count of training steps starts at 1.
    let schedule = config().training.lr;
    let want: Vec<f64> = (1..=EPOCHS * STEPS_PER_EPOCH).map(|t| schedule.get_lr(t)).collect();
    assert_eq!(update_lrs(&model.example.calls.borrow()), want);
}

/// The fake with only the members that an example must give. The defaults of
/// the trait give the others.
struct Plain(Fake);

impl LmExample for Plain {
    type Network = FakeNet;
    type Caches = Tensor<2>;

    fn forward_window(
        &self,
        net: &FakeNet,
        batch: TinyStoriesBatch,
        caches: Option<Tensor<2>>,
        class: &mut ClassCursors,
        window: Option<u64>,
    ) -> LmWindow<Tensor<2>> {
        self.0.forward_window(net, batch, caches, class, window)
    }

    fn generate(
        &self,
        net: &FakeNet,
        device: &Device,
        prompt: Option<&str>,
        n_chars: usize,
        temperature: f64,
        seed: u64,
    ) -> String {
        self.0.generate(net, device, prompt, n_chars, temperature, seed)
    }
}

#[test]
fn the_epoch_loop_validates_at_its_cadence_and_stops_at_the_budget() {
    // A budget of 12 training steps stops after the first batch of epoch 2,
    // before the last epoch.
    let mut config = config();
    config.training.num_epochs = 3;
    let flags = ["--max-batches", "12", "--valid-every", "4", "--valid-batches", "1"];
    let (model, dir) = run_with(Plain(Fake::default()), config, &flags);
    let lines: Vec<String> = log_lines(&dir)
        .iter()
        .map(|line| {
            let event = field(line, "event").expect("an event");
            let training_step = field(line, "training_step").expect("a count of training steps");
            match field(line, "batches") {
                Some(batches) => format!("{event} {training_step}, {batches} batches"),
                None => format!("{event} {training_step}"),
            }
        })
        .collect();
    let train = |steps: std::ops::RangeInclusive<usize>| steps.map(|t| format!("train {t}"));
    // A validation of the cadence reads 1 batch, a full validation 2.
    let mut want = vec!["start 0".to_owned(), "valid 0, 1 batches".to_owned()];
    want.extend(train(1..=6));
    want.push("valid 6, 1 batches".to_owned());
    want.extend(train(7..=9));
    want.extend(["valid 9, 1 batches", "valid 9, 2 batches"].map(str::to_owned));
    want.extend(train(10..=12));
    want.extend(["valid 12, 1 batches", "valid 12, 2 batches"].map(str::to_owned));
    assert_eq!(lines, want);

    let path = dir.path().join(MODEL_NAME).with_extension(RECORD_EXT);
    let record = ModuleRecord::load(&path).expect("the saved model");
    let saved = FakeNet::new(&test_device()).load_record(record);
    assert_eq!(saved.values(), model.net.values(), "the saved model is the returned network");
    let progress = load_progress(dir.path()).expect("the saved progress");
    assert_eq!(progress.training_step, 12, "the saved progress is at the last training step");
}

/// Assert that two outputs have equal values.
fn assert_same_output(got: ClassificationOutput, want: ClassificationOutput) {
    assert_eq!(host(got.loss), host(want.loss), "the loss");
    assert_eq!(host(got.output), host(want.output), "the logits");
    let ids = |t: Tensor<1, Int>| -> Vec<i64> { t.try_into_vec_as().expect("a host read") };
    assert_eq!(ids(got.targets), ids(want.targets), "the targets");
}

#[test]
fn burns_traits_run_one_window_from_a_zero_state() {
    let device = test_device();
    let items = stories(&TRAIN_STORIES[..BATCH]);
    // A window inside the stories: the traits still start from a zero state.
    let window = TinyStoriesBatcher::new(SEQ_LEN).batch(items, &device).window(1);
    let fake = Fake {
        extra_loss: true,
        extra_pass: true,
        ..Fake::default()
    };
    let model = LmModel {
        net: FakeNet::new(&device.clone().autodiff()),
        example: fake,
    };

    let TrainOutput { grads, item } = TrainStep::step(&model, window.clone());
    let calls = model.example.calls.take();
    let [Call::Forward(forward), Call::ExtraPass { positions }, Call::EndTrainingStep] = calls.as_slice() else {
        panic!("one forward, one extra pass and one end: {:?}", names(&calls));
    };
    assert!(forward.training, "the forward runs on the training network");
    assert_eq!(forward.window, None, "the forward has no window index");
    assert_eq!(forward.caches, None, "the forward starts from a zero state");
    assert_eq!(*positions, BATCH * SEQ_LEN);
    let (want_first, want_second) = closed_form_grads(&model.example, forward);
    let grad = |param: &Param<Tensor<1>>| host(grads.get::<1>(param.id).expect("a gradient"));
    let d = rel_diff(&grad(&model.net.first), &want_first);
    assert!(d < dtype_tol(1e-5), "the gradient of `first` differs from the closed form by {d}");
    let d = rel_diff(&grad(&model.net.second), &want_second);
    assert!(d < dtype_tol(1e-5), "the gradient of `second` differs from the closed form by {d}");
    let zero_state = |model: &LmModel<Fake>| {
        let LmModel { net, example } = model;
        example
            .forward_window(net, window.clone(), None, &mut ClassCursors::stream(), None)
            .output
    };
    assert_same_output(item, zero_state(&model));

    let valid = LmModel {
        net: model.net.valid(),
        example: Fake::default(),
    };
    let output = InferenceStep::step(&valid, window.clone());
    let calls = valid.example.calls.take();
    let [Call::Forward(forward)] = calls.as_slice() else {
        panic!("one forward: {:?}", names(&calls));
    };
    assert_eq!((forward.window, &forward.caches), (None, &None));
    assert_same_output(output, zero_state(&valid));
}
