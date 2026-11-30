//! These tests drive a [`Session`] with no model, no tensor and no device. The
//! function `drive` calls the session in the order of the epoch loops of the
//! examples. The tests assert that:
//!
//! - a run with no budget trains each batch of each epoch once, at the LR of
//!   its count,
//! - the budget stops a run, and a second run resumes from its progress. The
//!   two runs record the training steps and the due checks of one run with no
//!   budget,
//! - the epoch end keeps an epoch that the budget stops before its last batch.
//!   After the last batch, it moves to batch 0 of the next epoch, also when
//!   the budget stops there,
//! - a session resumed after the last epoch has no epoch left,
//! - `batch_limit` gives the batches left in the epoch, capped by the budget,
//! - a due check is true once, at the first poll after the count passes a
//!   multiple of its interval. With no interval, it is never true,
//! - a resumed session is next due at the first multiple above its count,
//! - skipped training steps add to the count and to the due checks, and the
//!   budget does not charge them. When the budget stops an item, the loop
//!   skips the rest of its windows,
//! - `validated_now` is true at the start of a session and after a true
//!   `valid_due`, until the next training step,
//! - `meta` gives the count and the LR of the last training step, and the
//!   items of this session,
//! - the metrics log starts each session with a `start` line, and adds one
//!   line for each call of `log_train` and of `log_valid`.

use super::*;
use crate::examples::training::LinearLr;
use temp_dir::TempDir;

/// The items of one training step (the batch size).
const ITEMS: usize = 4;
/// The items of the training split.
const ITEMS_TOTAL: usize = 48;
const EPOCHS: usize = 3;
const BATCHES: usize = 4;
/// A cadence that gives the due checks different counts.
const CADENCE: Cadence = Cadence {
    checkpoint_every: Some(3),
    valid_every: Some(4),
    valid_batches: None,
};
/// A cadence that gives the two due checks the same interval.
const EVERY_4: Cadence = Cadence {
    checkpoint_every: Some(4),
    valid_every: Some(4),
    valid_batches: None,
};

fn scratch() -> TempDir {
    TempDir::with_prefix("burn-stack-session-test-").expect("a scratch directory")
}

/// The LR of the count `n` is `n` (up to 64). So a resumed run that does not
/// continue the LR schedule gives a different LR.
fn ramp() -> Lr {
    Lr::Linear(LinearLr::new(0.0, 64.0, 64))
}

/// A session at `progress`, with a budget of `max_batches` and no time cap.
fn session(
    dir: &TempDir,
    progress: TrainingProgress,
    max_batches: Option<usize>,
    cadence: Cadence,
) -> Session {
    let budget = Budget::new(max_batches, None);
    Session::new(progress, budget, cadence, ramp(), ITEMS_TOTAL, MetricsLog::open(dir.path()))
}

fn progress(training_step: usize, epoch: usize, batch: usize) -> TrainingProgress {
    TrainingProgress::new()
        .with_training_step(training_step)
        .with_epoch(epoch)
        .with_batch(batch)
}

/// The count, the epoch and the batch of a progress.
fn position(progress: &TrainingProgress) -> (usize, usize, usize) {
    (progress.training_step, progress.epoch, progress.batch)
}

/// One training step, as the loop sees it. `count` is the count of training
/// steps that `begin_training_step` returns.
#[derive(Debug, Clone, Copy, PartialEq)]
struct TrainingStep {
    count: usize,
    lr: f64,
    epoch: usize,
    batch: usize,
}

/// The due checks after one dataloader item, at the count `count`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Poll {
    count: usize,
    checkpoint: bool,
    valid: bool,
}

/// What one invocation records.
#[derive(Debug, Default)]
struct Run {
    training_steps: Vec<TrainingStep>,
    polls: Vec<Poll>,
    /// The position that the loop saves after each epoch end.
    saved: Vec<(usize, usize, usize)>,
}

/// The epoch loop of the examples with no model: `num_epochs` epochs of
/// `batches_per_epoch` dataloader items, and `windows` training steps for each
/// item. As in the character LM, an item stops when the budget is exhausted,
/// and the loop skips the windows that it did not train.
fn drive(session: &mut Session, num_epochs: usize, batches_per_epoch: usize, windows: usize) -> Run {
    let mut run = Run::default();
    for epoch in session.epochs(num_epochs) {
        assert_eq!(session.progress().epoch, epoch, "the loop and the progress agree on the epoch");
        for _ in 0..session.batch_limit(batches_per_epoch) {
            let batch = session.begin_batch();
            let mut trained = 0;
            while trained < windows {
                let (count, lr) = session.begin_training_step(ITEMS);
                trained += 1;
                run.training_steps.push(TrainingStep { count, lr, epoch, batch });
                if session.is_exhausted() {
                    break;
                }
            }
            session.skip_training_steps(windows - trained);
            let checkpoint = session.checkpoint_due();
            let valid = session.valid_due();
            let count = session.progress().training_step;
            run.polls.push(Poll { count, checkpoint, valid });
            if session.is_exhausted() {
                break;
            }
        }
        session.end_epoch(batches_per_epoch);
        run.saved.push(position(session.progress()));
        if session.is_exhausted() {
            break;
        }
    }
    run
}

/// One run of `EPOCHS` epochs with no budget.
fn one_run() -> Run {
    let dir = scratch();
    drive(&mut session(&dir, TrainingProgress::new(), None, CADENCE), EPOCHS, BATCHES, 1)
}

/// A run that a budget of `max_batches` stops, and a second run with no budget,
/// resumed from the progress of the first.
fn resumed_run(max_batches: usize) -> (Run, Run) {
    let dir = scratch();
    let mut first = session(&dir, TrainingProgress::new(), Some(max_batches), CADENCE);
    let first_run = drive(&mut first, EPOCHS, BATCHES, 1);
    assert!(first.is_exhausted());
    let mut second = session(&dir, first.progress().clone(), None, CADENCE);
    let second_run = drive(&mut second, EPOCHS, BATCHES, 1);
    (first_run, second_run)
}

/// The counts of the polls for which `due` is true.
fn due_at(polls: &[Poll], due: fn(&Poll) -> bool) -> Vec<usize> {
    polls.iter().filter(|poll| due(poll)).map(|poll| poll.count).collect()
}

/// Take `n` training steps, one for each dataloader item, with no poll.
fn train(session: &mut Session, n: usize) {
    for _ in 0..n {
        session.begin_batch();
        session.begin_training_step(ITEMS);
    }
}

#[test]
fn a_run_with_no_budget_trains_each_batch_once() {
    let run = one_run();
    let positions: Vec<_> = run.training_steps.iter().map(|taken| (taken.count, taken.epoch, taken.batch)).collect();
    let wanted: Vec<_> = (1..=12).map(|n| (n, (n - 1) / BATCHES + 1, (n - 1) % BATCHES + 1)).collect();
    assert_eq!(positions, wanted);
    for taken in &run.training_steps {
        assert_eq!(taken.lr, taken.count as f64, "the LR of the count");
    }
    assert_eq!(due_at(&run.polls, |poll| poll.checkpoint), [3, 6, 9, 12]);
    assert_eq!(due_at(&run.polls, |poll| poll.valid), [4, 8, 12]);
    assert_eq!(run.saved, [(4, 2, 0), (8, 3, 0), (12, 4, 0)]);
}

#[test]
fn a_resume_inside_an_epoch_continues_one_run() {
    // The budget stops at batch 2 of epoch 2.
    let (first, second) = resumed_run(6);
    let full = one_run();
    assert_eq!(first.training_steps.len(), 6);
    assert_eq!([first.training_steps, second.training_steps].concat(), full.training_steps);
    assert_eq!([first.polls, second.polls].concat(), full.polls);
}

#[test]
fn a_resume_after_the_last_batch_of_an_epoch_continues_one_run() {
    // The budget stops at batch 4 of epoch 2, the last one.
    let (first, second) = resumed_run(8);
    let full = one_run();
    assert_eq!(first.training_steps.len(), 8);
    let resumed_at = second.training_steps.first().map(|taken| (taken.epoch, taken.batch));
    assert_eq!(resumed_at, Some((3, 1)));
    assert_eq!([first.training_steps, second.training_steps].concat(), full.training_steps);
    assert_eq!([first.polls, second.polls].concat(), full.polls);
}

#[test]
fn the_epoch_end_keeps_an_epoch_that_the_budget_stops() {
    let (first, _) = resumed_run(6);
    assert_eq!(first.saved, [(4, 2, 0), (6, 2, 2)]);
}

#[test]
fn the_epoch_end_goes_to_the_next_epoch_when_the_budget_stops_at_the_last_batch() {
    let (first, _) = resumed_run(8);
    assert_eq!(first.saved, [(4, 2, 0), (8, 3, 0)]);
}

#[test]
fn a_session_resumed_after_the_last_epoch_has_no_epoch_left() {
    let dir = scratch();
    let mut first = session(&dir, TrainingProgress::new(), Some(12), CADENCE);
    let first_run = drive(&mut first, EPOCHS, BATCHES, 1);
    assert_eq!(first_run.saved.last(), Some(&(12, 4, 0)));
    let mut second = session(&dir, first.progress().clone(), None, CADENCE);
    assert!(second.epochs(EPOCHS).is_empty());
    assert!(drive(&mut second, EPOCHS, BATCHES, 1).training_steps.is_empty());
}

#[test]
fn the_batch_limit_is_the_rest_of_the_epoch_capped_by_the_budget() {
    let dir = scratch();
    // The progress is at batch 1 of 4, so the epoch has 3 batches left.
    let at_batch_1 = || progress(5, 2, 1);
    assert_eq!(session(&dir, at_batch_1(), None, CADENCE).batch_limit(BATCHES), 3);
    assert_eq!(session(&dir, at_batch_1(), Some(10), CADENCE).batch_limit(BATCHES), 3);
    let mut capped = session(&dir, at_batch_1(), Some(2), CADENCE);
    assert_eq!(capped.batch_limit(BATCHES), 2);
    train(&mut capped, 1);
    assert_eq!(capped.batch_limit(BATCHES), 1, "2 batches left in the epoch, 1 in the budget");
}

/// The poll `due` on a session with an interval of 4 training steps. The test
/// polls only `due`.
fn check_a_due_check(due: fn(&mut Session) -> bool) {
    let dir = scratch();
    let mut s = session(&dir, TrainingProgress::new(), None, EVERY_4);
    assert!(!due(&mut s), "a poll before any training step");
    train(&mut s, 3);
    assert!(!due(&mut s), "count 3");
    train(&mut s, 2);
    assert!(due(&mut s), "count 5 passed 4");
    assert!(!due(&mut s), "a second poll at count 5");
    train(&mut s, 3);
    assert!(due(&mut s), "count 8 is the next multiple, 3 training steps after the last true poll");
    train(&mut s, 9);
    assert!(due(&mut s), "count 17 passed 12 and 16");
    assert!(!due(&mut s), "one true poll for the two multiples");
    train(&mut s, 2);
    assert!(!due(&mut s), "count 19");
    train(&mut s, 1);
    assert!(due(&mut s), "count 20");
}

#[test]
fn a_checkpoint_is_due_once_after_each_multiple() {
    check_a_due_check(Session::checkpoint_due);
}

#[test]
fn a_validation_is_due_once_after_each_multiple() {
    check_a_due_check(Session::valid_due);
}

#[test]
fn nothing_is_due_with_no_interval() {
    let dir = scratch();
    let mut s = session(&dir, TrainingProgress::new(), None, Cadence::default());
    let run = drive(&mut s, EPOCHS, BATCHES, 1);
    assert_eq!(run.polls.len(), 12);
    assert!(run.polls.iter().all(|poll| !poll.checkpoint && !poll.valid), "{run:?}");
}

#[test]
fn a_resumed_session_is_next_due_at_the_first_multiple_above_its_count() {
    let dir = scratch();
    let polls = |s: &mut Session| (s.checkpoint_due(), s.valid_due());
    for (count, next) in [(6, 8), (8, 12)] {
        let mut s = session(&dir, progress(count, 2, 1), None, EVERY_4);
        assert_eq!(polls(&mut s), (false, false), "a poll at the count of the resume, {count}");
        for _ in count + 1..next {
            train(&mut s, 1);
            assert_eq!(polls(&mut s), (false, false), "count {}", s.progress().training_step);
        }
        train(&mut s, 1);
        assert_eq!(polls(&mut s), (true, true), "count {next}");
    }
}

#[test]
fn skipped_training_steps_count_for_the_due_checks_and_not_for_the_budget() {
    let dir = scratch();
    let mut s = session(&dir, TrainingProgress::new(), Some(2), EVERY_4);
    train(&mut s, 1);
    s.skip_training_steps(4);
    assert_eq!(position(s.progress()), (5, 1, 1));
    assert!(s.checkpoint_due(), "count 5 passed 4 through the skipped training steps");
    assert!(s.valid_due(), "count 5 passed 4 through the skipped training steps");
    assert!(!s.is_exhausted());
    assert_eq!(s.batch_limit(10), 1, "the budget charged 1 training step of 2");
}

#[test]
fn the_budget_stops_an_item_and_skips_the_rest_of_its_windows() {
    let dir = scratch();
    let cadence = Cadence {
        checkpoint_every: Some(5),
        ..Cadence::default()
    };
    // 3 windows for each item. The budget stops at the first window of item 2.
    let run = drive(&mut session(&dir, TrainingProgress::new(), Some(4), cadence), 1, BATCHES, 3);
    let positions: Vec<_> = run.training_steps.iter().map(|taken| (taken.count, taken.batch)).collect();
    assert_eq!(positions, [(1, 1), (2, 1), (3, 1), (4, 2)]);
    let last_lr = run.training_steps.last().map(|taken| taken.lr);
    assert_eq!(last_lr, Some(4.0), "the LR of the last trained window");
    assert_eq!(
        run.polls,
        [
            Poll { count: 3, checkpoint: false, valid: false },
            Poll { count: 6, checkpoint: true, valid: false },
        ],
        "the count includes the 2 skipped windows"
    );
    assert_eq!(run.saved, [(6, 1, 2)]);
}

#[test]
fn validated_now_holds_at_the_start_and_after_a_due_validation() {
    let dir = scratch();
    let cadence = Cadence {
        valid_every: Some(2),
        ..Cadence::default()
    };
    let mut s = session(&dir, TrainingProgress::new(), None, cadence);
    assert!(s.validated_now(), "the caller runs an initial validation");
    train(&mut s, 1);
    assert!(!s.validated_now(), "count 1");
    s.log_valid("valid", &[]);
    assert!(!s.validated_now(), "a validation outside `valid_due` does not count");
    assert!(!s.valid_due());
    assert!(!s.validated_now(), "count 1, after a false poll");
    train(&mut s, 1);
    assert!(s.valid_due());
    assert!(s.validated_now(), "count 2, after a true poll");
    // An item of 3 windows: one poll for 3 training steps.
    train(&mut s, 3);
    assert!(!s.validated_now(), "count 5, before the poll");
    assert!(s.valid_due());
    assert!(s.validated_now(), "count 5, after a true poll");
    s.skip_training_steps(1);
    assert!(!s.validated_now(), "count 6, after a skip");
    let resumed = session(&dir, s.progress().clone(), None, cadence);
    assert!(resumed.validated_now(), "the caller of a resumed session also runs an initial validation");
}

#[test]
fn the_metadata_gives_the_last_training_step_and_the_items_of_this_session() {
    let dir = scratch();
    let mut s = session(&dir, progress(6, 2, 2), None, CADENCE);
    let meta = |s: &Session| {
        let meta = s.meta();
        let lr = meta.lr.as_ref().map(|lr| lr.base());
        (meta.iteration, lr, meta.progress.items_processed, meta.progress.items_total)
    };
    assert_eq!(meta(&s), (Some(6), Some(6.0), 0, ITEMS_TOTAL), "a resumed session");
    s.begin_batch();
    s.begin_training_step(ITEMS);
    s.begin_training_step(ITEMS);
    assert_eq!(meta(&s), (Some(8), Some(8.0), 2 * ITEMS, ITEMS_TOTAL));
    s.skip_training_steps(2);
    let wanted = (Some(10), Some(8.0), 2 * ITEMS, ITEMS_TOTAL);
    assert_eq!(meta(&s), wanted, "a skip keeps the LR of the last training step");
}

/// A flat JSON line with `_` as the value of `elapsed` and `unix_time`. These
/// values change from run to run, so the function only checks that each one is
/// a number of seconds. The lines of the test have no comma and no colon in a
/// string.
fn with_no_clock(line: &str) -> String {
    let body = line.strip_prefix('{').and_then(|line| line.strip_suffix('}'));
    let body = body.unwrap_or_else(|| panic!("a JSON object: {line}"));
    let fields: Vec<_> = body
        .split(',')
        .map(|field| {
            let (key, value) = field.split_once(':').unwrap_or_else(|| panic!("a key and a value: {field}"));
            if [r#""elapsed""#, r#""unix_time""#].contains(&key) {
                let seconds: f64 = value.parse().unwrap_or_else(|_| panic!("a number of seconds: {field}"));
                assert!(seconds >= 0.0, "{field}");
                return format!("{key}:_");
            }
            field.to_owned()
        })
        .collect();
    format!("{{{}}}", fields.join(","))
}

#[test]
fn the_metrics_log_has_a_line_for_each_start_training_step_and_validation() {
    let dir = scratch();
    let mut first = session(&dir, TrainingProgress::new(), None, CADENCE);
    first.begin_batch();
    first.begin_training_step(ITEMS);
    first.log_train(&[("loss", 0.5), ("acc", f64::NAN)]);
    first.log_valid("valid", &[("loss", f64::INFINITY), ("batches", 2.0)]);
    let mut second = session(&dir, first.progress().clone(), None, CADENCE);
    second.begin_batch();
    second.begin_training_step(ITEMS);
    second.log_train(&[("loss", 0.25)]);

    let path = dir.path().join("metrics.jsonl");
    let text = std::fs::read_to_string(path).expect("the metrics log");
    assert!(text.ends_with('\n'), "each line ends with a new line");
    let lines: Vec<_> = text.lines().map(with_no_clock).collect();
    assert_eq!(
        lines,
        [
            r#"{"event":"start","training_step":0,"epoch":1,"batch":0,"elapsed":_,"unix_time":_}"#,
            r#"{"event":"train","training_step":1,"epoch":1,"batch":1,"elapsed":_,"lr":1,"loss":0.5,"acc":null}"#,
            r#"{"event":"valid","split":"valid","training_step":1,"epoch":1,"batch":1,"elapsed":_,"loss":null,"batches":2}"#,
            r#"{"event":"start","training_step":1,"epoch":1,"batch":1,"elapsed":_,"unix_time":_}"#,
            r#"{"event":"train","training_step":2,"epoch":1,"batch":2,"elapsed":_,"lr":2,"loss":0.25}"#,
        ]
    );
}
