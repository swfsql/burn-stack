//! The block contracts: the properties that a block must have, so that each
//! container applies to it unchanged.
//!
//! ## Two groups
//!
//! - A contract on [`Block`] applies to every block. It runs only the
//!   forward.
//! - A contract on [`CausalBlock`] applies to a causal block. It runs the
//!   step, a window split through the cache, or packed rows.
//!
//! A family crate calls each contract of a group on each block setting of
//! that group. Five properties have one contract in each group: the record
//! round trip, the JSON round trip, the cache traversal, the untied stack and
//! the cut. The contract on [`Block`] has the name of the property, and it
//! checks the forward. The contract on [`CausalBlock`] adds `_in_the_step`
//! to that name, and it checks the step.
//!
//! ## Who proves what
//!
//! - burn-stack proves "block contracts ⇒ the containers work". Its container
//!   tests compose [`RefBlock`](crate::reference::RefBlock) (ADR-0005).
//! - Each family crate proves "my blocks ⇒ block contracts". It calls each
//!   function of this module on each block setting that it ships, through the
//!   `test-helpers` feature. It does not test the containers again.
//!
//! When a family crate needs a property that no contract states, the fix is a
//! new contract in this module.
//!
//! ## The form of a contract
//!
//! - Each contract is one public function, generic over the block config.
//!   Its inputs are the config, the block options and an fp32 tolerance. A
//!   contract that does not use an input still takes it, so a family crate
//!   can call each contract in the same way.
//! - A contract that needs more than [`BlockConfig`] and [`Block`] require
//!   states it in its bounds. For example, a contract that builds a layer
//!   stack needs `C: Clone`, and a contract on a causal block needs
//!   `C::Block: CausalBlock`.
//! - The contract builds the block on [`test_device`], for one application,
//!   when its docs do not give another device or count. It draws random
//!   inputs.
//! - A contract that runs a block or a stack first adds noise to each float
//!   parameter, so no float parameter keeps its initial value. When the
//!   contract compares a block or a stack with its copy, the copy holds the
//!   same values.
//! - The tolerance goes through [`dtype_tol`]. The outputs and the caches of
//!   a real block can be large, so each check of values uses
//!   [`max_rel_diff`].
//! - A failure panics. The message starts with ``block contract `<name>`:``,
//!   where `<name>` is the name of the function. A panic inside the block
//!   also gets this start.
//! - A contract checks the bare block when it can. It puts the block in a
//!   container only when the property needs one.
//! - A contract that does not apply to a block returns early. The block gives
//!   the reason through its traits, for example a
//!   [`CausalBlock::reset_align`] of `None`.
//!
//! A contract compares two caches, and reads one row of a cache, through the
//! cache traversal ([`CacheTensors`]). So it sees only the tensors that the
//! traversal visits. [`cache_traversal_moves_every_field`] and
//! [`cache_traversal_moves_every_field_in_the_step`] check that the traversal
//! visits each field.
//!
//! ## Chunks
//!
//! A window of a contract has 7 tokens. In a block that works in chunks, a
//! window holds a chunk boundary only when the chunk is shorter than the
//! window. So a family crate gives such a block a short chunk, for example 4
//! tokens, through its config or its options.

use crate::modules::{Block, BlockConfig, CacheTensors, CausalBlock, Layers, LayersBuilder, TensorZip};
use crate::utils::test_helpers::{dtype_tol, max_rel_diff, panic_text, test_device};
use crate::utils::{GradHorizon, Packed, Schedule};
use burn::config::config_to_json;
use burn::module::{ModuleMapper, Param};
use burn::prelude::*;
use burn::store::ModuleRecord;
use burn::tensor::Distribution;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// The rows of the random inputs.
const BATCH: usize = 2;
/// The tokens of a window.
const SEQUENCE: usize = 7;
/// The tokens of the first window of a split. It is not a power of two, so
/// the split is inside a chunk for most chunk lengths.
const SPLIT: usize = 3;
/// The tokens that make a warm cache: an incoming cache, or an origin.
const WARM: usize = 2;

/// `block_forward` over a window equals `block_step` unrolled over the same
/// window, on the outputs and on the final cache. Both start from the zero
/// cache. Noise first moves each float parameter away from its initial value.
///
/// The containers rely on this: `forward` for training and prefill, `step`
/// for decode.
pub fn forward_equals_step_unrolled<C: BlockConfig>(
    config: &C,
    options: <C::Block as Block>::Options,
    f32_tol: f32,
) where
    C::Block: CausalBlock,
{
    run_contract("forward_equals_step_unrolled", || {
        let device = test_device();
        let tol = dtype_tol(f32_tol);
        let block = config.init_block(&device).map(&mut Jitter);
        let x_bsd = randn(BATCH, SEQUENCE, config.d_model(), &device);

        let zero = || block.fresh_cache(BATCH, &device);

        let (y_fwd, cache_fwd) = block.block_forward(x_bsd.clone(), zero(), options, None);
        let (y_step, cache_step) = step_unrolled(&block, x_bsd, zero());

        check("the outputs of the forward and of the step unrolled", max_rel_diff(y_fwd, y_step), tol);
        let what = "the final caches of the forward and of the step unrolled";
        check(what, cache_diff(cache_fwd, cache_step), tol);
    });
}

/// A window split in two through the cache equals one window. The forward of
/// the first part gives a cache. The forward of the second part starts from
/// that cache. Together they give the outputs and the final cache of one
/// forward over the whole window. Noise first moves each float parameter
/// away from its initial value.
///
/// The containers rely on this to continue a sequence in a later call, for
/// example a prefill and then a decode.
pub fn forward_splits_into_windows_through_the_cache<C: BlockConfig>(
    config: &C,
    options: <C::Block as Block>::Options,
    f32_tol: f32,
) where
    C::Block: CausalBlock,
    <C::Block as Block>::Options: Clone,
{
    run_contract("forward_splits_into_windows_through_the_cache", || {
        let device = test_device();
        let tol = dtype_tol(f32_tol);
        let block = config.init_block(&device).map(&mut Jitter);
        let x_bsd = randn(BATCH, SEQUENCE, config.d_model(), &device);

        let zero = || block.fresh_cache(BATCH, &device);

        let (y_all, cache_all) = block.block_forward(x_bsd.clone(), zero(), options.clone(), None);
        let first_bsd = x_bsd.clone().narrow(1, 0, SPLIT);
        let (y_first, cache_first) = block.block_forward(first_bsd, zero(), options.clone(), None);
        let second_bsd = x_bsd.narrow(1, SPLIT, SEQUENCE - SPLIT);
        let (y_second, cache_second) = block.block_forward(second_bsd, cache_first, options, None);

        let y_split = Tensor::cat(vec![y_first, y_second], 1);
        check("the outputs of the two windows and of one window", max_rel_diff(y_split, y_all), tol);
        let what = "the final caches of the two windows and of one window";
        check(what, cache_diff(cache_second, cache_all), tol);
    });
}

/// In a right-padded batch, each row gives what it gives alone: the outputs
/// at its real tokens, and its row of the final cache. The batch runs two
/// times, from a warm cache and from the fresh cache. Each row alone starts
/// from its row of the same cache as the batch. In both runs, the final cache
/// of an empty row (a row with no real token) is its row of the incoming
/// cache. Noise first moves each float parameter away from its initial value.
///
/// The containers rely on this to run rows of different lengths in one
/// batch. See the `pad` of [`Block::block_forward`].
pub fn padded_rows_equal_each_row_alone<C: BlockConfig>(
    config: &C,
    options: <C::Block as Block>::Options,
    f32_tol: f32,
) where
    <C::Block as Block>::Options: Clone,
{
    run_contract("padded_rows_equal_each_row_alone", || {
        let device = test_device();
        let tol = dtype_tol(f32_tol);
        let d_model = config.d_model();
        let block = config.init_block(&device).map(&mut Jitter);
        // A full row, a short row, and an empty row.
        let lens = [SEQUENCE, SPLIT, 0];
        let batch = lens.len();
        let x_bsd = randn(batch, SEQUENCE, d_model, &device);
        let zero = block.fresh_cache(batch, &device);
        let (_, warm) = block.block_forward(randn(batch, WARM, d_model, &device), zero.clone(), options.clone(), None);
        let lens_i64: Vec<i64> = lens.iter().map(|&len| len as i64).collect();
        let lens_bs = Tensor::<1, Int>::from_ints(lens_i64.as_slice(), &device)
            .reshape([batch, 1])
            .expand([batch, SEQUENCE]);
        let pad_bs = Tensor::<1, Int>::arange(0..SEQUENCE as i64, &device)
            .reshape([1, SEQUENCE])
            .expand([batch, SEQUENCE])
            .greater_equal(lens_bs);

        for (label, incoming) in [("from a warm cache", warm), ("from the fresh cache", zero)] {
            let (y_bsd, cache) = block.block_forward(x_bsd.clone(), incoming.clone(), options.clone(), Some(pad_bs.clone()));
            for (b, &len) in lens.iter().enumerate() {
                let incoming_b = cache_row(incoming.clone(), b);
                let cache_b = cache_row(cache.clone(), b);
                if len == 0 {
                    let what = format!("{label}, the final and the incoming caches of the empty row {b}");
                    check(&what, cache_diff(cache_b, incoming_b), tol);
                    continue;
                }
                let row_bsd = x_bsd.clone().narrow(0, b, 1).narrow(1, 0, len);
                let (y_alone, cache_alone) = block.block_forward(row_bsd, incoming_b, options.clone(), None);
                let y_row = y_bsd.clone().narrow(0, b, 1).narrow(1, 0, len);
                let what = format!("{label}, the outputs of row {b} in the batch and alone");
                check(&what, max_rel_diff(y_row, y_alone), tol);
                let what = format!("{label}, the final caches of row {b} in the batch and alone");
                check(&what, cache_diff(cache_b, cache_alone), tol);
            }
        }
    });
}

/// Over packed rows, each segment gives the outputs that it gives alone from
/// its row of the origin. The last segment of a row also gives that row of the
/// final cache. The positions before the first reset of a row continue from
/// the incoming cache.
///
/// The origin and the incoming cache are two different warm caches: the
/// caches of two forwards over random tokens. So a block that starts a
/// segment from the fresh cache or from the incoming cache fails. Noise first
/// moves each float parameter away from its initial value.
///
/// The rows hold 4 units of positions. A unit is the smallest multiple of
/// the reset alignment that is at least 3. Row 0 holds three segments. Row 1
/// continues from the incoming cache for 2 units, then holds one segment.
///
/// It returns early when [`CausalBlock::reset_align`] gives `None`: the block
/// takes no packed rows. See [`CausalBlock::block_forward_packed`].
pub fn packed_segments_equal_each_segment_alone<C: BlockConfig>(
    config: &C,
    options: <C::Block as Block>::Options,
    f32_tol: f32,
) where
    C::Block: CausalBlock,
    <C::Block as Block>::Options: Clone,
{
    run_contract("packed_segments_equal_each_segment_alone", || {
        let device = test_device();
        let tol = dtype_tol(f32_tol);
        let d_model = config.d_model();
        let block = config.init_block(&device).map(&mut Jitter);
        let Some(align) = block.reset_align(&options) else {
            return;
        };
        let unit = 3usize.next_multiple_of(align);
        let sequence = 4 * unit;
        let starts = vec![vec![0, unit, 3 * unit], vec![2 * unit]];
        let reset_bs = Packed::from_starts(&starts, align, 0, sequence, &device).reset_bs;
        let x_bsd = randn(starts.len(), sequence, d_model, &device);
        let warm_cache = || {
            let zero = block.fresh_cache(starts.len(), &device);
            let tokens_bsd = randn(starts.len(), WARM, d_model, &device);
            block.block_forward(tokens_bsd, zero, options.clone(), None).1
        };
        let (warm, origin) = (warm_cache(), warm_cache());

        let (y_bsd, cache) =
            block.block_forward_packed(x_bsd.clone(), warm.clone(), origin.clone(), options.clone(), reset_bs);

        for (b, row) in starts.iter().enumerate() {
            // Each part `[start, end)` of the row, and the cache that it
            // starts from alone: the incoming cache before the first reset,
            // else the origin.
            let mut parts = Vec::new();
            if row[0] > 0 {
                parts.push((0, row[0], cache_row(warm.clone(), b)));
            }
            for (i, &start) in row.iter().enumerate() {
                parts.push((start, row.get(i + 1).copied().unwrap_or(sequence), cache_row(origin.clone(), b)));
            }
            for (start, end, incoming) in parts {
                let part_bsd = x_bsd.clone().narrow(0, b, 1).narrow(1, start, end - start);
                let (y_alone, cache_alone) = block.block_forward(part_bsd, incoming, options.clone(), None);
                let y_part = y_bsd.clone().narrow(0, b, 1).narrow(1, start, end - start);
                let what = format!("the outputs of row {b} at [{start}, {end}) when packed and alone");
                check(&what, max_rel_diff(y_part, y_alone), tol);
                if end == sequence {
                    let what = format!("the final caches of row {b} when packed and of its last segment alone");
                    check(&what, cache_diff(cache_row(cache.clone(), b), cache_alone), tol);
                }
            }
        }
    });
}

/// A record round trip keeps the block. A new block loads the record of a
/// block, and then gives the outputs of that block in the forward. The record
/// goes through bytes.
///
/// Before the record, noise moves each float parameter away from its initial
/// value. So a float parameter that the record does not keep changes the
/// outputs, also when the block gives it the same initial value each time.
///
/// The containers save and load a model through the records of its blocks.
/// [`record_round_trip_keeps_the_block_in_the_step`] checks the step of a
/// causal block.
pub fn record_round_trip_keeps_the_block<C: BlockConfig>(
    config: &C,
    options: <C::Block as Block>::Options,
    f32_tol: f32,
) where
    <C::Block as Block>::Options: Clone,
{
    run_contract("record_round_trip_keeps_the_block", || {
        let device = test_device();
        let tol = dtype_tol(f32_tol);
        let block = config.init_block(&device).map(&mut Jitter);
        let x_bsd = randn(BATCH, SEQUENCE, config.d_model(), &device);
        let zero_of = |block: &C::Block| block.fresh_cache(BATCH, &device);
        let (want, _) = block.block_forward(x_bsd.clone(), zero_of(&block), options.clone(), None);
        let loaded = through_the_record(config, block, &device);
        let (got, _) = loaded.block_forward(x_bsd, zero_of(&loaded), options, None);

        let what = "the outputs of the forward of the block and of its record in a new block";
        check(what, max_rel_diff(got, want), tol);
    });
}

/// A record round trip keeps the step of a causal block. A new block loads
/// the record of a block, and then gives the outputs of that block in the
/// step unrolled. The record goes through bytes. Noise first moves each float
/// parameter away from its initial value, as in
/// [`record_round_trip_keeps_the_block`]. The options are not used.
///
/// The containers decode with a model that they loaded from the records of
/// its blocks.
pub fn record_round_trip_keeps_the_block_in_the_step<C: BlockConfig>(
    config: &C,
    options: <C::Block as Block>::Options,
    f32_tol: f32,
) where
    C::Block: CausalBlock,
{
    let _ = options;
    run_contract("record_round_trip_keeps_the_block_in_the_step", || {
        let device = test_device();
        let tol = dtype_tol(f32_tol);
        let block = config.init_block(&device).map(&mut Jitter);
        let x_bsd = randn(BATCH, SEQUENCE, config.d_model(), &device);
        let zero_of = |block: &C::Block| block.fresh_cache(BATCH, &device);
        let (want, _) = step_unrolled(&block, x_bsd.clone(), zero_of(&block));
        let loaded = through_the_record(config, block, &device);
        let (got, _) = step_unrolled(&loaded, x_bsd, zero_of(&loaded));

        let what = "the outputs of the step of the block and of its record in a new block";
        check(what, max_rel_diff(got, want), tol);
    });
}

/// A new block of `config` that loads the record of `block`. The record goes
/// through bytes.
fn through_the_record<C: BlockConfig>(config: &C, block: C::Block, device: &Device) -> C::Block {
    let bytes = block
        .into_record()
        .into_bytes()
        .unwrap_or_else(|e| panic!("the record does not go to bytes: {e}"));
    let record = ModuleRecord::from_bytes(bytes).unwrap_or_else(|e| panic!("the bytes do not give a record: {e}"));
    config
        .init_block(device)
        .try_load_record(record)
        .unwrap_or_else(|e| panic!("the record does not load into a new block: {e}"))
}

/// A JSON round trip keeps the config. The config writes its JSON, and the
/// JSON gives a parsed config. The check has these parts:
///
/// - the parsed config writes the same JSON,
/// - a block of the parsed config loads the record of a block of the config,
/// - the two blocks give the same outputs in the forward.
///
/// So the check finds a field that the JSON loses or changes, also when the
/// parsed config writes the same JSON. Noise first moves each float parameter
/// away from its initial value, as in [`record_round_trip_keeps_the_block`].
///
/// A family crate saves a model as the JSON of its config and the record of
/// its parameters. It loads the model in the same way.
/// [`json_round_trip_keeps_the_config_in_the_step`] checks the step of a
/// causal block.
pub fn json_round_trip_keeps_the_config<C: BlockConfig>(
    config: &C,
    options: <C::Block as Block>::Options,
    f32_tol: f32,
) where
    <C::Block as Block>::Options: Clone,
{
    run_contract("json_round_trip_keeps_the_config", || {
        let device = test_device();
        let tol = dtype_tol(f32_tol);
        let (json, parsed) = through_the_json(config);
        let json_again = config_to_json(&parsed);
        assert!(
            json_again == json,
            "the parsed config writes another JSON.\nThe JSON of the config:\n{json}\nThe JSON of the parsed \
             config:\n{json_again}",
        );

        let block = config.init_block(&device).map(&mut Jitter);
        let x_bsd = randn(BATCH, SEQUENCE, config.d_model(), &device);
        let zero_of = |block: &C::Block| block.fresh_cache(BATCH, &device);
        let (want, _) = block.block_forward(x_bsd.clone(), zero_of(&block), options.clone(), None);
        let loaded = parsed_block(&parsed, block, &device);
        let (got, _) = loaded.block_forward(x_bsd, zero_of(&loaded), options, None);

        let what = "the outputs of the forward of the block of the config and of the block of the parsed config";
        check(what, max_rel_diff(got, want), tol);
    });
}

/// A JSON round trip keeps the step of a causal block. The config writes its
/// JSON, and the JSON gives a parsed config. A block of the parsed config
/// loads the record of a block of the config. The two blocks give the same
/// outputs in the step unrolled. Noise first moves each float parameter away
/// from its initial value, as in [`record_round_trip_keeps_the_block`]. The
/// options are not used.
///
/// So the check finds a field that the JSON loses or changes and that only
/// the step reads. [`json_round_trip_keeps_the_config`] checks that the
/// parsed config writes the same JSON.
pub fn json_round_trip_keeps_the_config_in_the_step<C: BlockConfig>(
    config: &C,
    options: <C::Block as Block>::Options,
    f32_tol: f32,
) where
    C::Block: CausalBlock,
{
    let _ = options;
    run_contract("json_round_trip_keeps_the_config_in_the_step", || {
        let device = test_device();
        let tol = dtype_tol(f32_tol);
        let (_, parsed) = through_the_json(config);

        let block = config.init_block(&device).map(&mut Jitter);
        let x_bsd = randn(BATCH, SEQUENCE, config.d_model(), &device);
        let zero_of = |block: &C::Block| block.fresh_cache(BATCH, &device);
        let (want, _) = step_unrolled(&block, x_bsd.clone(), zero_of(&block));
        let loaded = parsed_block(&parsed, block, &device);
        let (got, _) = step_unrolled(&loaded, x_bsd, zero_of(&loaded));

        let what = "the outputs of the step of the block of the config and of the block of the parsed config";
        check(what, max_rel_diff(got, want), tol);
    });
}

/// The JSON of `config`, and the config that this JSON gives.
fn through_the_json<C: BlockConfig>(config: &C) -> (String, C) {
    let json = config_to_json(config);
    let parsed = C::load_binary(json.as_bytes()).unwrap_or_else(|e| panic!("the JSON of the config does not parse: {e}"));
    (json, parsed)
}

/// A new block of the parsed config that loads the record of `block`, a block
/// of the config.
fn parsed_block<C: BlockConfig>(parsed: &C, block: C::Block, device: &Device) -> C::Block {
    parsed
        .init_block(device)
        .try_load_record(block.into_record())
        .unwrap_or_else(|e| panic!("the record of a block of the config does not load into a block of the parsed config: {e}"))
}

/// The cache traversal moves every field of the cache.
/// [`assign_in_place`](CacheTensors::assign_in_place) writes the values of a
/// second cache into a first cache, which then acts as the second cache. The
/// forward from each gives the same outputs and final caches. Also, each row
/// of the second cache, alone, gives the outputs of that row.
///
/// The check reads the outputs, not the tensors that the traversal visits. So
/// a field that the traversal skips keeps its old value, and the outputs
/// show it. The first cache comes from a forward over one token. The second
/// cache comes from a forward over one more token, from the first cache. A
/// field that the second forward does not change stays unseen. Noise first
/// moves each float parameter away from its initial value.
///
/// The containers move a cache through the traversal in these operations:
///
/// - the backend hop of a gradient horizon,
/// - the detach,
/// - the cache write-back of a captured step,
/// - the row select of the H-Net step.
///
/// [`cache_traversal_moves_every_field_in_the_step`] checks the step of a
/// causal block.
pub fn cache_traversal_moves_every_field<C: BlockConfig>(
    config: &C,
    options: <C::Block as Block>::Options,
    f32_tol: f32,
) where
    <C::Block as Block>::Options: Clone,
{
    run_contract("cache_traversal_moves_every_field", || {
        let device = test_device();
        let tol = dtype_tol(f32_tol);
        let d_model = config.d_model();
        let block = config.init_block(&device).map(&mut Jitter);
        let zero = block.fresh_cache(BATCH, &device);
        let one_token = || randn(BATCH, 1, d_model, &device);
        let (_, first) = block.block_forward(one_token(), zero, options.clone(), None);
        let (_, second) = block.block_forward(one_token(), first.clone(), options.clone(), None);
        let moved = first.into_owned_buffers().assign_in_place(second.clone());
        let x_bsd = randn(BATCH, SEQUENCE, d_model, &device);

        let (y_fwd, cache_fwd) = block.block_forward(x_bsd.clone(), second.clone(), options.clone(), None);
        let (y_got, cache_got) = block.block_forward(x_bsd.clone(), moved, options.clone(), None);
        let what = "the outputs of the forward from the moved cache and from its source";
        check(what, max_rel_diff(y_got, y_fwd.clone()), tol);
        let what = "the final caches of the forward from the moved cache and from its source";
        check(what, cache_diff(cache_got, cache_fwd), tol);

        for b in 0..BATCH {
            let row_bsd = x_bsd.clone().narrow(0, b, 1);
            let (y_row, _) = block.block_forward(row_bsd, cache_row(second.clone(), b), options.clone(), None);
            let what = format!("the outputs of row {b} from its row of the cache and in the batch");
            check(&what, max_rel_diff(y_row, y_fwd.clone().narrow(0, b, 1)), tol);
        }
    });
}

/// The cache traversal moves every field of the cache that the step reads.
/// [`assign_in_place`](CacheTensors::assign_in_place) writes the values of a
/// second cache into a first cache, which then acts as the second cache. The
/// step unrolled from each gives the same outputs and final caches.
///
/// The two caches come from one step and from two steps. A field that the
/// second step does not change stays unseen. Noise first moves each float
/// parameter away from its initial value. The options are not used.
///
/// [`cache_traversal_moves_every_field`] gives the operations that move a
/// cache through the traversal. A captured step and the H-Net step move the
/// caches between two steps.
pub fn cache_traversal_moves_every_field_in_the_step<C: BlockConfig>(
    config: &C,
    options: <C::Block as Block>::Options,
    f32_tol: f32,
) where
    C::Block: CausalBlock,
{
    let _ = options;
    run_contract("cache_traversal_moves_every_field_in_the_step", || {
        let device = test_device();
        let tol = dtype_tol(f32_tol);
        let d_model = config.d_model();
        let block = config.init_block(&device).map(&mut Jitter);
        let zero = block.fresh_cache(BATCH, &device);
        let one_token = || randn(BATCH, 1, d_model, &device);
        let (_, first) = step_unrolled(&block, one_token(), zero);
        let (_, second) = step_unrolled(&block, one_token(), first.clone());
        let moved = first.into_owned_buffers().assign_in_place(second.clone());
        let x_bsd = randn(BATCH, SEQUENCE, d_model, &device);

        let (y_want, cache_want) = step_unrolled(&block, x_bsd.clone(), second);
        let (y_got, cache_got) = step_unrolled(&block, x_bsd, moved);
        let what = "the outputs of the step from the moved cache and from its source";
        check(what, max_rel_diff(y_got, y_want), tol);
        let what = "the final caches of the step from the moved cache and from its source";
        check(what, cache_diff(cache_got, cache_want), tol);
    });
}

/// An untied block in a stack equals the stack of its application views.
/// The stack has 2 real layers under 5 virtual layers (`Cyclic`: 3
/// applications and 2). In the forward, virtual layer `i` runs application
/// `index[i]` of its real layer
/// ([`Layer::application`](crate::modules::Layer::application)). Noise first
/// moves each copy of each parameter away from the others. So a read of the
/// wrong copy changes the outputs. The check has these parts:
///
/// - The forward of the untied stack equals the forward of the stack of its
///   application views.
/// - The untied stack differs from its tied view, which runs application 0
///   at each virtual layer. So the copies change the outputs.
///
/// It returns early when the block unties no parameter: the
/// [`Block::untied_params`] of the block of the config is empty.
///
/// The containers rely on this to give each application its own copy.
/// [`untied_stack_equals_the_stack_of_its_application_views_in_the_step`]
/// checks the step of a causal block.
pub fn untied_stack_equals_the_stack_of_its_application_views<C: BlockConfig + Clone>(
    config: &C,
    options: <C::Block as Block>::Options,
    f32_tol: f32,
) where
    <C::Block as Block>::Options: Clone,
{
    run_contract("untied_stack_equals_the_stack_of_its_application_views", || {
        let device = test_device();
        let tol = dtype_tol(f32_tol);
        let Some(layers) = untied_stack(config, &device) else {
            return;
        };
        let schedule = Schedule::Cyclic;
        let applications = schedule.applications(UNTIED_VIRTUAL_LAYERS, UNTIED_REAL_LAYERS);
        let views = Layers {
            n_real_layers: UNTIED_VIRTUAL_LAYERS,
            n_virtual_layers: None,
            real_layers: (0..UNTIED_VIRTUAL_LAYERS)
                .map(|i| {
                    let real = schedule.real_idx(i, UNTIED_VIRTUAL_LAYERS, UNTIED_REAL_LAYERS);
                    layers.real_layers[real].application(applications.index[i]).into_owned()
                })
                .collect(),
            ..layers.clone()
        };
        let tied = Layers {
            real_layers: layers.real_layers.iter().map(|layer| layer.application(0).into_owned()).collect(),
            ..layers.clone()
        };
        let x_bsd = randn(BATCH, SEQUENCE, config.d_model(), &device);

        let (y_untied, _) = layers.forward(x_bsd.clone(), None, options.clone(), None, None);
        let (y_views, _) = views.forward(x_bsd.clone(), None, options.clone(), None, None);
        let what = "the outputs of the untied stack and of the stack of its application views";
        check(what, max_rel_diff(y_untied.clone(), y_views), tol);
        let (y_tied, _) = tied.forward(x_bsd, None, options, None, None);
        let diff = max_rel_diff(y_untied, y_tied);
        assert!(
            diff > tol,
            "the outputs of the untied stack and of its tied view differ by {diff}, which is in the tolerance {tol}. \
             So the untied copies do not change the outputs.",
        );
    });
}

/// The step unrolled of an untied stack equals its forward. The stack is that
/// of [`untied_stack_equals_the_stack_of_its_application_views`], with the
/// same noise. So in the step too, virtual layer `i` runs application
/// `index[i]` of its real layer.
///
/// It returns early when the block unties no parameter: the
/// [`Block::untied_params`] of the block of the config is empty.
///
/// The containers rely on this to decode with the copy of each application.
pub fn untied_stack_equals_the_stack_of_its_application_views_in_the_step<C: BlockConfig + Clone>(
    config: &C,
    options: <C::Block as Block>::Options,
    f32_tol: f32,
) where
    C::Block: CausalBlock,
    <C::Block as Block>::Options: Clone,
{
    run_contract("untied_stack_equals_the_stack_of_its_application_views_in_the_step", || {
        let device = test_device();
        let tol = dtype_tol(f32_tol);
        let Some(layers) = untied_stack(config, &device) else {
            return;
        };
        let x_bsd = randn(BATCH, SEQUENCE, config.d_model(), &device);

        let (y_untied, _) = layers.forward(x_bsd.clone(), None, options, None, None);
        let (y_step, _) = layers_step_unrolled(&layers, x_bsd);
        let what = "the outputs of the forward and of the step unrolled of the untied stack";
        check(what, max_rel_diff(y_step, y_untied), tol);
    });
}

/// The stack of the untied contracts, with noise: [`UNTIED_VIRTUAL_LAYERS`]
/// virtual layers over [`UNTIED_REAL_LAYERS`] real layers, under
/// `Schedule::Cyclic`. `None` when the block unties no parameter.
fn untied_stack<C: BlockConfig + Clone>(config: &C, device: &Device) -> Option<Layers<C::Block>> {
    if config.init_block(device).untied_params().is_empty() {
        return None;
    }
    let layers = LayersBuilder {
        n_virtual_layers: Some((UNTIED_VIRTUAL_LAYERS, Schedule::Cyclic)),
        ..LayersBuilder::new(UNTIED_REAL_LAYERS, config.clone())
    }
    .init(device)
    .map(&mut Jitter);
    Some(layers)
}

/// A stack with a cut gives the outputs and the final caches of the same
/// stack with no cut, in the forward. The stack has 2 real layers. Its
/// gradient horizon is its last layer, so the cut is before that layer. The
/// stack with no cut has no gradient horizon, so each layer is a tracked
/// layer. The stacks are on the autodiff backend of the test device.
///
/// Noise first moves each float parameter of the stack with no cut away from
/// its initial value. The stack with a cut is a copy of that stack, so the
/// two stacks hold the same values.
///
/// Layer 0 of the stack with a cut is an untracked layer. It runs the block
/// of [`Module::valid`] on the inner backend, and its cache goes through the
/// backend hop ([`cache_to_inner`](crate::modules::cache_to_inner) and
/// [`cache_from_inner`](crate::modules::cache_from_inner)). So a tensor of
/// the block that `valid` does not move, for example in a `#[module(skip)]`
/// field, changes the outputs or the caches.
///
/// It returns early when the block takes no gradient horizon: the
/// [`Block::takes_grad_horizon`] of the block of the config is `false`.
///
/// The containers rely on this to run an untracked span with no graph.
/// [`cut_keeps_the_outputs_and_the_caches_in_the_step`] checks the step of a
/// causal block.
pub fn cut_keeps_the_outputs_and_the_caches<C: BlockConfig + Clone>(
    config: &C,
    options: <C::Block as Block>::Options,
    f32_tol: f32,
) where
    <C::Block as Block>::Options: Clone,
{
    run_contract("cut_keeps_the_outputs_and_the_caches", || {
        let device = test_device().autodiff();
        let tol = dtype_tol(f32_tol);
        if !config.init_block(&device).takes_grad_horizon() {
            return;
        }
        let (no_cut, cut) = cut_stacks(config, &device);
        let x_bsd = randn(BATCH, SEQUENCE, config.d_model(), &device);

        let (y_want, caches_want) = no_cut.forward(x_bsd.clone(), None, options.clone(), None, None);
        let (y_cut, caches_cut) = cut.forward(x_bsd, None, options, None, None);
        check("the outputs of the forward with a cut and with no cut", max_rel_diff(y_cut, y_want), tol);
        let what = "the final caches of the forward with a cut and with no cut";
        check(what, cache_diff(caches_cut, caches_want), tol);
    });
}

/// A stack with a cut gives the outputs and the final caches of the same
/// stack with no cut, in the step unrolled. The stacks are those of
/// [`cut_keeps_the_outputs_and_the_caches`], on the autodiff backend of the
/// test device. At each step, the cache of layer 0 goes through the backend
/// hop. The options are not used.
///
/// It returns early when the block takes no gradient horizon: the
/// [`Block::takes_grad_horizon`] of the block of the config is `false`.
///
/// The containers rely on this to decode under the cut that they train
/// under.
pub fn cut_keeps_the_outputs_and_the_caches_in_the_step<C: BlockConfig + Clone>(
    config: &C,
    options: <C::Block as Block>::Options,
    f32_tol: f32,
) where
    C::Block: CausalBlock,
    <C::Block as Block>::Options: Clone,
{
    let _ = options;
    run_contract("cut_keeps_the_outputs_and_the_caches_in_the_step", || {
        let device = test_device().autodiff();
        let tol = dtype_tol(f32_tol);
        if !config.init_block(&device).takes_grad_horizon() {
            return;
        }
        let (no_cut, cut) = cut_stacks(config, &device);
        let x_bsd = randn(BATCH, SEQUENCE, config.d_model(), &device);

        let (y_want, caches_want) = layers_step_unrolled(&no_cut, x_bsd.clone());
        let (y_cut, caches_cut) = layers_step_unrolled(&cut, x_bsd);
        check("the outputs of the step with a cut and with no cut", max_rel_diff(y_cut, y_want), tol);
        let what = "the final caches of the step with a cut and with no cut";
        check(what, cache_diff(caches_cut, caches_want), tol);
    });
}

/// The two stacks of the cut contracts on `device`. The first stack has
/// [`CUT_REAL_LAYERS`] layers, noise and no cut. The second stack is its copy
/// with a cut before its last layer.
fn cut_stacks<C: BlockConfig + Clone>(config: &C, device: &Device) -> (Layers<C::Block>, Layers<C::Block>) {
    let no_cut = LayersBuilder::new(CUT_REAL_LAYERS, config.clone()).init(device).map(&mut Jitter);
    let cut = Layers { grad_horizon: Some(GradHorizon::last(1, CUT_REAL_LAYERS)), ..no_cut.clone() };
    (no_cut, cut)
}

/// The count of real layers of the stack of the cut contract. The stack
/// applies each real layer once.
const CUT_REAL_LAYERS: usize = 2;

/// The count of real layers of the stack of the untied contract.
const UNTIED_REAL_LAYERS: usize = 2;
/// The count of virtual layers of the stack of the untied contract.
const UNTIED_VIRTUAL_LAYERS: usize = 5;

/// The Muon projections of the config name rank-2 weights that exist. Each
/// spec of [`BlockConfig::muon_projections`] has these properties:
///
/// - it selects at least one weight of the block,
/// - each weight that it selects has rank 2,
/// - the widths of its sub-projections sum to the columns of that weight. For
///   a [tiled](crate::optim::ProjSpec::tiled) spec, they sum to the columns of
///   one copy.
///
/// A spec matches under a block container (see
/// [`BLOCK_CONTAINERS`](crate::optim::BLOCK_CONTAINERS)). So the check puts
/// the block in a [`Layers`] of 2 virtual layers
/// over 1 real layer, which gives each untied weight 2 copies.
///
/// Muon takes only rank-2 weights. A spec that selects nothing leaves its
/// weight on the fallback optimizer, with no error. The options and the
/// tolerance are not used.
#[cfg(feature = "optim")]
pub fn muon_projections_name_existing_rank_2_weights<C: BlockConfig + Clone>(
    config: &C,
    options: <C::Block as Block>::Options,
    f32_tol: f32,
) {
    use crate::optim::report::{float_params, selected};
    let _ = (options, f32_tol);
    run_contract("muon_projections_name_existing_rank_2_weights", || {
        let params = float_params(&muon_stack(config).init(&test_device()));

        for spec in config.muon_projections() {
            let hits = selected(&spec, &params);
            assert!(!hits.is_empty(), "the spec `{}` selects no weight of the block.", spec.path);
            let copies = if spec.tiled { MUON_APPLICATIONS } else { 1 };
            for param in hits {
                assert!(
                    param.dims.len() == 2,
                    "the spec `{}` selects `{}`, which has the shape {:?}. Muon takes only rank-2 weights.",
                    spec.path,
                    param.path,
                    param.dims,
                );
                assert!(
                    param.dims[1] == copies * spec.width(),
                    "the spec `{}` gives {copies} × {} columns. The weight `{}` has {} columns.",
                    spec.path,
                    spec.width(),
                    param.path,
                    param.dims[1],
                );
            }
        }
    });
}

/// The Muon projections of the config select only weights of the block. A
/// network around the block holds more rank-2 weights: its I/O weights (see
/// [`crate::optim`]) and the feed-forward of each layer. No spec of
/// [`BlockConfig::muon_projections`] selects one of them.
///
/// The check puts the block in two networks of 2 virtual layers over 1 real
/// layer:
///
/// - a [`LatentNetwork`](crate::modules::LatentNetwork) with a class token,
///   a class latent, a feed-forward and a final norm. Its `in_proj` and
///   `out_proj` have the names of usual block weights.
/// - a [`VocabNetwork`](crate::modules::VocabNetwork) with an embedding and
///   its own LM head.
///
/// A spec with a block scope ([`ProjSpec::block`](crate::optim::ProjSpec::block))
/// matches only under a block container. A spec with a plain path
/// ([`ProjSpec::path`](crate::optim::ProjSpec::path)) can also select a
/// weight of the network. Muon then owns an I/O weight, which the plan must
/// leave on the fallback optimizer. The options and the tolerance are not
/// used.
#[cfg(feature = "optim")]
pub fn muon_projections_select_only_weights_of_the_block<C: BlockConfig + Clone>(
    config: &C,
    options: <C::Block as Block>::Options,
    f32_tol: f32,
) {
    use crate::modules::{GatedMlpConfig, LatentNetworkBuilder, VocabNetworkBuilder};
    use crate::optim::report::{FloatParam, float_params, selected};
    use crate::utils::{ClassLatent, ClassToken};
    use std::collections::HashSet;
    let _ = (options, f32_tol);
    run_contract("muon_projections_select_only_weights_of_the_block", || {
        let device = test_device();
        let d_model = config.d_model();
        let latent = LatentNetworkBuilder {
            input_size: d_model,
            layers: LayersBuilder {
                class_latents: vec![ClassLatent::Start],
                mlp: Some(GatedMlpConfig::new(d_model, 2 * d_model)),
                ..muon_stack(config)
            },
            output_size: d_model,
            final_norm: true,
            class_tokens: vec![ClassToken::Start],
        }
        .init(&device);
        let vocab = VocabNetworkBuilder {
            vocab_size: d_model,
            pad_vocab_size_multiple: 1,
            layers: muon_stack(config),
            missing_lm_head: false,
        }
        .init(&device);
        // Each float parameter of a network, and the ids of those of its block.
        let block_ids = |block: &C::Block| float_params(block).into_iter().map(|param| param.id).collect();
        let networks: [(&str, Vec<FloatParam>, HashSet<_>); 2] = [
            ("LatentNetwork", float_params(&latent), block_ids(&latent.layers.real_layers[0].block)),
            ("VocabNetwork", float_params(&vocab), block_ids(&vocab.layers.real_layers[0].block)),
        ];

        for spec in config.muon_projections() {
            for (network, params, of_the_block) in &networks {
                let outside = selected(&spec, params).into_iter().find(|param| !of_the_block.contains(&param.id));
                if let Some(param) = outside {
                    panic!(
                        "the spec `{}` selects `{}` of a `{network}`, which is not a weight of the block.",
                        spec.path, param.path,
                    );
                }
            }
        }
    });
}

/// The applications of the block in the stack of a Muon contract. So each
/// untied weight has 2 copies.
#[cfg(feature = "optim")]
const MUON_APPLICATIONS: usize = 2;

/// The stack of a Muon contract: [`MUON_APPLICATIONS`] virtual layers over 1
/// real layer of the block.
#[cfg(feature = "optim")]
fn muon_stack<C: BlockConfig + Clone>(config: &C) -> crate::modules::LayersBuilder<C> {
    crate::modules::LayersBuilder {
        n_virtual_layers: Some((MUON_APPLICATIONS, crate::utils::Schedule::Cyclic)),
        ..crate::modules::LayersBuilder::new(1, config.clone())
    }
}

/// Run `checks`, the body of the contract `name`. Each panic in `checks`
/// panics again, with ``block contract `<name>`:`` in front of its message.
/// So a panic of the block or of a cache traversal also names the contract.
fn run_contract(name: &str, checks: impl FnOnce()) {
    let Err(payload) = catch_unwind(AssertUnwindSafe(checks)) else {
        return;
    };
    let message = panic_text(&*payload).unwrap_or_else(|| "a check panicked with no text.".to_string());
    panic!("block contract `{name}`: {message}");
}

/// Panic unless `diff` is at most `tol`. A NaN `diff` panics.
fn check(what: &str, diff: f32, tol: f32) {
    assert!(diff <= tol, "{what} differ by {diff}. The tolerance is {tol}.");
}

/// Adds noise to each float parameter: a normal draw with a standard
/// deviation of 0.1. So no float parameter keeps its initial value.
///
/// A parameter at its initial value can hide a call that ignores it. For
/// example, the decay of [`RefBlock`](crate::reference::RefBlock) starts at
/// zero. Then a step that reads zero in place of the decay gives the same
/// outputs as a step that reads the decay.
///
/// The noise keeps the [`ParamId`](burn::module::ParamId) and the configured
/// state of each parameter ([`Param::map`]). The untied views find a
/// parameter by its id. On an autodiff device, the new value is a derived
/// tensor, not a leaf. No contract reads a gradient, so this changes no
/// check.
///
/// [`Module::map`] does not visit a plain `Tensor` field or a
/// `#[module(skip)]` field. So the noise does not reach these fields.
struct Jitter;

impl ModuleMapper for Jitter {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        param.map(|t| {
            let noise = Tensor::random(t.shape(), Distribution::Normal(0.0, 0.1), &t.device());
            t + noise
        })
    }
}

/// A random input `[batch, sequence, d_model]`.
fn randn(batch: usize, sequence: usize, d_model: usize, device: &Device) -> Tensor<3> {
    Tensor::random([batch, sequence, d_model], Distribution::Normal(0.0, 1.0), device)
}

/// The largest [`max_rel_diff`] over the matching tensors of two caches. Two
/// tensors with different shapes give infinity. A NaN stays. The container
/// tests also use it.
pub(crate) fn cache_diff<T: CacheTensors>(a: T, b: T) -> f32 {
    struct Diff(f32);
    impl TensorZip for Diff {
        fn zip<const D: usize>(&mut self, a: Tensor<D>, b: Tensor<D>) -> Tensor<D> {
            let diff = match a.dims() == b.dims() {
                true => max_rel_diff(a.clone(), b),
                false => f32::INFINITY,
            };
            if diff.is_nan() || diff > self.0 {
                self.0 = diff;
            }
            a
        }
    }
    let mut diff = Diff(0.0);
    let _ = a.zip_tensors(b, &mut diff);
    diff.0
}

/// Row `b` of `cache`, with the batch axis kept. Axis 0 of each tensor of a
/// cache is the batch (see [`CacheTensors`]).
pub(crate) fn cache_row<T: CacheTensors>(cache: T, b: usize) -> T {
    struct Row(usize);
    impl TensorZip for Row {
        fn zip<const D: usize>(&mut self, a: Tensor<D>, b: Tensor<D>) -> Tensor<D> {
            drop(b);
            a.narrow(0, self.0, 1)
        }
    }
    cache.clone().zip_tensors(cache, &mut Row(b))
}

/// [`Layers::step`] unrolled over each token of `x_bsd`, from the fresh caches
/// and with no class cursors: the outputs `[batch, sequence, d_model]` and the
/// last caches.
fn layers_step_unrolled<M: CausalBlock>(layers: &Layers<M>, x_bsd: Tensor<3>) -> (Tensor<3>, Vec<M::Cache>)
where
    M::Options: Clone,
{
    let zero = layers.fresh_caches(x_bsd.dims()[0], &x_bsd.device());
    unrolled(x_bsd, zero, |x_bd, caches| layers.step(x_bd, Some(caches), None))
}

/// `block_step` unrolled over each token of `x_bsd`, from `cache`: the
/// outputs `[batch, sequence, d_model]` and the last cache.
fn step_unrolled<M: CausalBlock>(block: &M, x_bsd: Tensor<3>, cache: M::Cache) -> (Tensor<3>, M::Cache) {
    unrolled(x_bsd, cache, |x_bd, cache| block.block_step(x_bd, cache))
}

/// `step` unrolled over each token of `x_bsd`, from `state`: the outputs
/// `[batch, sequence, d_model]` and the last state.
fn unrolled<S>(x_bsd: Tensor<3>, state: S, step: impl Fn(Tensor<2>, S) -> (Tensor<2>, S)) -> (Tensor<3>, S) {
    let [_batch, sequence, _d_model] = x_bsd.dims();
    assert!(sequence > 0, "a step needs at least one token");
    let mut state = state;
    let mut ys = Vec::with_capacity(sequence);
    for t in 0..sequence {
        let x_bd = x_bsd.clone().narrow(1, t, 1).squeeze_dim(1);
        let (y_bd, next) = step(x_bd, state);
        state = next;
        ys.push(y_bd.unsqueeze_dim(1));
    }
    (Tensor::cat(ys, 1), state)
}

#[cfg(all(test, feature = "_dev-test"))]
mod tests;
