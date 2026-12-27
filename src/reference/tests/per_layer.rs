//! A stack with a block config for each real layer, and the feed-forward
//! mask. The builder makes a mixed stack of [`EitherBlock`]s from one list.
//! The build checks the list, the widths, the mask and [`Schedule::Custom`].

use super::*;
use crate::modules::{EitherBlock, EitherBlockConfig, EitherCache, NetworkShape};
use burn::config::Config;
use crate::utils::test_helpers::panic_text;

/// A block of the mixed stack: a [`RefBlock`] in each variant.
type Mixed = EitherBlock<RefBlock, RefBlock>;
/// The config of [`Mixed`].
pub(super) type MixedConfig = EitherBlockConfig<RefBlockConfig, RefBlockConfig>;

/// The schedule of the mixed stack: `[L0, L1, R2, L0, L1, L0, R3]`.
const SCHEDULE: [usize; 7] = [0, 1, 2, 0, 1, 0, 3];

/// The config of the `Left` real layers of the mixed stack.
pub(super) fn left_config() -> RefBlockConfig {
    block_config().with_reset_align(4)
}

/// The config of the `Right` real layers of the mixed stack.
fn right_config() -> RefBlockConfig {
    block_config().with_reset_align(6)
}

/// The block configs of the mixed stack:
/// `[Left(left), Left(left), Right(right), Right(right)]`, with `right` from
/// [`right_config`].
pub(super) fn mixed_blocks(left: RefBlockConfig) -> Vec<MixedConfig> {
    let left = EitherBlockConfig::Left(left);
    let right = EitherBlockConfig::Right(right_config());
    vec![left.clone(), left, right.clone(), right]
}

/// The builder of the mixed stack: one config for each real layer, and 7
/// virtual layers under [`SCHEDULE`].
fn mixed_builder() -> LayersBuilder<MixedConfig> {
    LayersBuilder::per_layer(mixed_blocks(left_config()))
        .with_n_virtual_layers(Some((7, Schedule::Custom(SCHEDULE.to_vec()))))
}

/// The variant of the block of each real layer: `L` or `R`.
fn block_variants(layers: &Layers<Mixed>) -> Vec<char> {
    layers
        .real_layers
        .iter()
        .map(|layer| match layer.block {
            EitherBlock::Left(_) => 'L',
            EitherBlock::Right(_) => 'R',
        })
        .collect()
}

/// Each real layer of a per-layer stack holds the variant of its own config.
#[test]
fn a_per_layer_stack_holds_the_variant_of_each_config() {
    let layers = mixed_builder().init(&test_device());
    assert_eq!(block_variants(&layers), ['L', 'L', 'R', 'R']);
}

/// The [`RefCache`] of each cache, of either variant.
fn ref_caches(caches: &[EitherCache<RefCache, RefCache>]) -> Vec<RefCache> {
    caches
        .iter()
        .map(|cache| match cache {
            EitherCache::Left(cache) | EitherCache::Right(cache) => cache.clone(),
        })
        .collect()
}

/// Panic unless the forward of `layers` equals its step unrolled, on the
/// outputs and on the caches. Both runs start from no caches.
fn assert_forward_equals_step_unrolled(layers: &Layers<Mixed>, device: &Device) {
    let x = randn3(2, 5, device);
    let (y_fwd, caches_fwd) = layers.forward(x.clone(), None, ((), ()), None, None);
    let (y_step, caches_step) = step_unrolled_with_caches(layers, x);
    assert_same_outputs(y_fwd, y_step, "the forward and the step unrolled");
    assert_same_caches(&ref_caches(&caches_fwd), &ref_caches(&caches_step), "the forward and the step unrolled");
}

/// The forward of a per-layer stack equals its step unrolled.
#[test]
fn a_per_layer_stack_forward_equals_step_unrolled() {
    let device = test_device();
    assert_forward_equals_step_unrolled(&mixed_builder().init(&device), &device);
}

/// One config builds each real layer.
#[test]
fn one_config_builds_each_real_layer() {
    let layers = LayersBuilder::new(3, EitherBlockConfig::<_, RefBlockConfig>::Left(left_config())).init(&test_device());
    assert_eq!(block_variants(&layers), ['L', 'L', 'L']);
}

/// The build panics on a list of block configs that is not 1 config and not
/// 1 config for each real layer.
#[test]
#[should_panic(expected = "the stack has 3 real layers, but 2 block configs")]
fn a_block_list_of_the_wrong_length_panics() {
    let blocks: Vec<MixedConfig> = vec![EitherBlockConfig::Left(left_config()); 2];
    let _ = LayersBuilder { n_real_layers: 3, ..LayersBuilder::per_layer(blocks) }.init(&test_device());
}

/// The build panics on two block configs of different widths. The message
/// names both real layers and both widths.
#[test]
#[should_panic(expected = "real layer 0 has d_model 8, but real layer 1 has d_model 12")]
fn two_widths_in_one_stack_panic() {
    let blocks = vec![RefBlockConfig::new(8), RefBlockConfig::new(12)];
    let _ = LayersBuilder::per_layer(blocks).init(&test_device());
}

/// The build panics on a [`Schedule::Custom`] map with fewer entries than
/// virtual layers.
#[test]
#[should_panic(expected = "Schedule::Custom has 6 entries, but the stack has 7 virtual layers")]
fn a_short_custom_schedule_panics() {
    let _ = LayersBuilder::per_layer(mixed_blocks(left_config()))
        .with_n_virtual_layers(Some((7, Schedule::Custom(SCHEDULE[..6].to_vec()))))
        .init(&test_device());
}

/// The build panics on a [`Schedule::Custom`] index that is not less than the
/// real layer count. The message names the virtual layer and the index.
#[test]
#[should_panic(expected = "Schedule::Custom maps virtual layer 2 to real layer 4, but the stack has 4 real layers")]
fn a_custom_index_past_the_real_layers_panics() {
    let _ = LayersBuilder::per_layer(mixed_blocks(left_config()))
        .with_n_virtual_layers(Some((4, Schedule::Custom(vec![0, 1, 4, 3]))))
        .init(&test_device());
}

/// A real layer that [`Schedule::Custom`] does not reach stays legal. The
/// build makes it once.
#[test]
fn a_custom_schedule_that_skips_a_real_layer_builds() {
    let layers = layers_builder(3)
        .with_n_virtual_layers(Some((4, Schedule::Custom(vec![0, 0, 2, 0]))))
        .init(&test_device());
    let applications: Vec<usize> = layers.real_layers.iter().map(|layer| layer.n_applications).collect();
    assert_eq!(applications, [3, 1, 1]);
}

/// The feed-forward mask of the mixed stack: real layers 2 and 3 have the
/// feed-forward.
pub(super) const MASK: [bool; 4] = [false, false, true, true];

/// A feed-forward of each layer, with a hidden width of `2 · D_MODEL`.
fn mlp() -> GatedMlpConfig {
    GatedMlpConfig::new(D_MODEL, 2 * D_MODEL)
}

/// The mixed stack, with a feed-forward on the real layers of `mask`.
fn masked_builder(mask: &[bool]) -> LayersBuilder<MixedConfig> {
    mixed_builder().with_mlp(Some(mlp())).with_mlp_layers(Some(mask.to_vec()))
}

/// Whether each real layer has a feed-forward: its `mlp` and its `norm2`.
/// Panics when a layer has one of the two only.
fn feed_forwards<M: Block>(layers: &Layers<M>) -> Vec<bool> {
    layers
        .real_layers
        .iter()
        .enumerate()
        .map(|(real, layer)| {
            let has_mlp = layer.mlp.is_some();
            assert_eq!(layer.norm2.is_some(), has_mlp, "real layer {real} has `mlp` or `norm2` alone");
            has_mlp
        })
        .collect()
}

/// The feed-forward mask selects the real layers with a feed-forward. The
/// other real layers have no `mlp` and no `norm2`.
#[test]
fn the_feed_forward_mask_selects_the_layers_with_a_feed_forward() {
    let layers = masked_builder(&MASK).init(&test_device());
    assert_eq!(feed_forwards(&layers), MASK);
}

/// The forward of a masked stack equals its step unrolled.
#[test]
fn a_masked_stack_forward_equals_step_unrolled() {
    let device = test_device();
    assert_forward_equals_step_unrolled(&masked_builder(&MASK).init(&device), &device);
}

/// A feed-forward mask needs a feed-forward config.
#[test]
#[should_panic(expected = "mlp_layers selects the real layers with a feed-forward, but mlp is None")]
fn a_mask_without_a_feed_forward_panics() {
    let _ = mixed_builder().with_mlp_layers(Some(MASK.to_vec())).init(&test_device());
}

/// A feed-forward mask needs one flag for each real layer.
#[test]
#[should_panic(expected = "mlp_layers needs one flag for each real layer: it has 3 flags for 4 real layers")]
fn a_mask_of_the_wrong_length_panics() {
    let _ = masked_builder(&MASK[..3]).init(&test_device());
}

/// The number of copies of the `norm2` gain of each real layer with a
/// feed-forward. `None` for a real layer with no feed-forward.
fn norm2_copies<M: Block>(layers: &Layers<M>) -> Vec<Option<usize>> {
    layers
        .real_layers
        .iter()
        .map(|layer| layer.norm2.as_ref().map(|norm2| norm2.gamma.val().dims()[0] / D_MODEL))
        .collect()
}

/// `LayerUntied::Norm2` unties the `norm2` of each real layer with a
/// feed-forward, and the build passes over the real layers with none. Under
/// [`SCHEDULE`], real layers 2 and 3 have 1 application each. So a cyclic
/// schedule of 8 virtual layers gives each real layer 2 copies.
#[test]
fn norm2_unties_only_the_layers_with_a_feed_forward() {
    let device = test_device();
    let untied = vec![LayerUntied::Norm2];

    let layers = masked_builder(&MASK).with_untied(untied.clone()).init(&device);
    assert_eq!(norm2_copies(&layers), [None, None, Some(1), Some(1)]);

    let mask = [false, true, false, true];
    let layers = masked_builder(&mask)
        .with_untied(untied)
        .with_n_virtual_layers(Some((8, Schedule::Cyclic)))
        .init(&device);
    assert_eq!(norm2_copies(&layers), [None, Some(2), None, Some(2)]);
    assert_forward_equals_step_unrolled(&layers, &device);
}

/// The shape of the mixed stack, with a feed-forward on each real
/// layer.
pub(super) fn mixed_shape() -> NetworkShape {
    NetworkShape::new(4)
        .with_n_virtual_layers(Some((7, Schedule::Custom(SCHEDULE.to_vec()))))
        .with_mlp(Some(mlp()))
}

/// The residual branches count the block of each virtual layer, and the
/// feed-forward of each virtual layer whose real layer has one. Under
/// [`SCHEDULE`] and [`MASK`], virtual layers 2 and 6 have a feed-forward.
#[test]
fn the_residual_branches_count_the_feed_forward_of_each_virtual_layer() {
    assert_eq!(mixed_shape().with_mlp_layers(Some(MASK.to_vec())).residual_branches(), 7 + 2);
    assert_eq!(mixed_shape().residual_branches(), 7 * 2);
}

/// A JSON of a [`NetworkShape`] with no `mlp_layers` field loads, with no
/// mask.
#[test]
fn an_old_network_shape_json_loads_with_no_mask() {
    let json = r#"{
        "n_real_layers": 4,
        "n_virtual_layers": null,
        "grad_horizon": null,
        "class_latents": [],
        "ignore_first_residual": false,
        "ignore_last_residual": false,
        "residuals": "Standard",
        "mlp": null,
        "untied": [],
        "init": null
    }"#;
    let shape = NetworkShape::load_binary(json.as_bytes()).expect("the old JSON loads");
    assert_eq!(shape.n_real_layers, 4);
    assert_eq!(shape.mlp_layers, None);
}

/// `LayerUntied::Norm2` on a stack with no feed-forward on any real layer
/// panics: with no `mlp`, and with a mask of `false` flags only.
#[test]
fn norm2_without_any_feed_forward_panics() {
    let untied = vec![LayerUntied::Norm2];
    let no_mlp = mixed_builder().with_untied(untied.clone());
    let no_flag = masked_builder(&[false; 4]).with_untied(untied);
    for (label, builder) in [("no mlp", no_mlp), ("no flag", no_flag)] {
        let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| builder.init(&test_device()))) else {
            panic!("{label}: the build does not panic");
        };
        let message = panic_text(&*payload).unwrap_or_default();
        assert!(message.contains("but this layer has no feed-forward"), "{label}: the panic `{message}`");
    }
}
