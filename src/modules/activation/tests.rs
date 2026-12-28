use super::bias::ActivationBias;
use super::gelu::Gelu;
use super::relu::Relu;
use super::sigmoid::Sigmoid;
use super::silu::Silu;
use super::tanh::Tanh;
use crate::modules::hnet::Router;
use crate::modules::{
    Block, CausalBlock, GatedMlpConfig, HNetStageShape, NetworkShape, RmsNormGatedConfig,
    RouterKind, RoutingMode,
};
use crate::reference::RefBlockConfig;
use crate::utils::test_helpers::{FixedDraws, dtype_tol, max_abs_diff, test_device};
use burn::config::{Config, config_to_json};
use burn::module::{Module, Param};
use burn::tensor::{Distribution, einsum};
use burn::prelude::*;

/// The analytical constants match the paper formulas under `Z ~ N(0, 1/3)`.
#[test]
fn fixed_bias_constants_match_paper_formulas() {
    let pi = std::f64::consts::PI;
    assert!((ActivationBias::RELU_SHIFT - 1.0 / (6.0 * pi).sqrt()).abs() < 1e-15);
    assert!((ActivationBias::GELU_SHIFT - 1.0 / (24.0 * pi).sqrt()).abs() < 1e-15);
    assert!((ActivationBias::SILU_SHIFT - 0.0773343406723402).abs() < 1e-15);
    assert_eq!(ActivationBias::TANH_SHIFT, 0.0);
    assert_eq!(ActivationBias::SIGMOID_SHIFT, 0.5);
    assert_eq!(ActivationBias::fixed_swish(), ActivationBias::fixed_silu());
}

/// Every wrapper matches its raw activation, its fixed shift and zero-mean
/// adaptive centering. Rank-3 positions also match rank-2 slices.
#[test]
fn wrappers_match_unshifted_fixed_and_adaptive() {
    let device = test_device();
    let x = Tensor::<3>::random([2, 4, 16], Distribution::Normal(0.0, 1.0), &device);
    let tol = dtype_tol(1e-5);

    macro_rules! check_wrapper {
        ($ty:ident, $shift:expr) => {{
            let plain = $ty::new().forward(x.clone());
            let fixed = $ty::fixed_bias().forward(x.clone());
            assert!(
                max_abs_diff(fixed, plain.clone().sub_scalar($shift)) < tol,
                "{}: fixed shift disagrees",
                stringify!($ty)
            );

            let adaptive = $ty::adaptive().forward(x.clone());
            let expected = plain.clone() - plain.mean_dim(2);
            assert!(
                max_abs_diff(adaptive.clone(), expected) < tol,
                "{}: adaptive centering disagrees",
                stringify!($ty)
            );

            // Channel mean after adaptive centering is zero at every position.
            let means = adaptive
                .clone()
                .mean_dim(2)
                .into_data()
                .try_into_vec_as::<f32>()
                .unwrap();
            assert!(
                means.iter().all(|v| v.abs() < dtype_tol(1e-5)),
                "{}: adaptive output is not zero-mean ({means:?})",
                stringify!($ty)
            );

            // Sequence-pointwise parity between rank 3 and rank 2.
            for t in 0..4 {
                let x_t: Tensor<2> = x.clone().narrow(1, t, 1).squeeze_dim::<2>(1);
                let y_t: Tensor<2> = adaptive.clone().narrow(1, t, 1).squeeze_dim::<2>(1);
                let step = $ty::adaptive().forward(x_t);
                assert!(
                    max_abs_diff(step, y_t) < tol,
                    "{}: rank-2 slice disagrees at position {t}",
                    stringify!($ty)
                );
            }
        }};
    }

    check_wrapper!(Silu, ActivationBias::SILU_SHIFT);
    check_wrapper!(Relu, ActivationBias::RELU_SHIFT);
    check_wrapper!(Gelu, ActivationBias::GELU_SHIFT);
    check_wrapper!(Sigmoid, ActivationBias::SIGMOID_SHIFT);
    check_wrapper!(Tanh, ActivationBias::TANH_SHIFT);
}

/// Gradients stay finite and non-zero through both fixed and adaptive bias
/// correction for every activation wrapper.
#[test]
fn wrappers_propagate_gradients() {
    let device = test_device();
    let base = Tensor::<2>::random([3, 12], Distribution::Normal(0.3, 1.0), &device);
    let weights = Tensor::<2>::random([3, 12], Distribution::Normal(0.0, 1.0), &device);

    macro_rules! check_grads {
        ($ty:ident) => {{
            for module in [$ty::fixed_bias(), $ty::adaptive()] {
                let x = Param::from_tensor(Tensor::from_inner(base.clone()));
                let w_bd = Tensor::from_inner(weights.clone());
                let loss = einsum!("bd,bd->", module.forward(x.val()), w_bd);
                let grads = loss.backward();
                let grad = x
                    .val()
                    .grad(&grads)
                    .expect("input gradient exists")
                    .into_data()
                    .try_into_vec_as::<f32>()
                    .unwrap();
                assert!(
                    grad.iter().all(|v| v.is_finite()),
                    "{}: non-finite gradient",
                    stringify!($ty)
                );
                assert!(
                    grad.iter().any(|v| v.abs() > 1e-6),
                    "{}: zero gradient",
                    stringify!($ty)
                );
            }
        }};
    }

    check_grads!(Silu);
    check_grads!(Relu);
    check_grads!(Gelu);
    check_grads!(Sigmoid);
    check_grads!(Tanh);
}

#[test]
#[should_panic(expected = "must be finite")]
fn fixed_bias_rejects_nan() {
    let _ = Silu::new().with_bias(Some(ActivationBias::Fixed(f64::NAN)));
}

#[test]
#[should_panic(expected = "must be finite")]
fn fixed_bias_rejects_inf() {
    let _ = Relu::new().with_bias(Some(ActivationBias::Fixed(f64::INFINITY)));
}

/// `GatedMlp` applies `activation_bias` identically in forward and step,
/// preserves record compatibility, and supports JSON round-trip.
#[test]
fn gated_mlp_activation_bias_parity_and_config() {
    let device = test_device();
    // A bias that shifts the activation by `s` (the fixed `b`, or the channel
    // mean) moves the output by `−fc2(s · value)`. The `> 1e-4` assert needs
    // draws where that change is not near 0. Seed 0 fixes the draws.
    let _draws = FixedDraws::new(&device, 0);
    let x = Tensor::<3>::random([2, 3, 16], Distribution::Normal(0.0, 1.0), &device);
    let base = GatedMlpConfig::new(16, 32).with_multiple_of(16).init(&device);
    let record = base.clone().into_record();
    let base_out = base.forward(x.clone());

    for bias in [ActivationBias::fixed_silu(), ActivationBias::Adaptive] {
        let cfg = GatedMlpConfig::new(16, 32)
            .with_multiple_of(16)
            .with_activation_bias(Some(bias));
        let json = config_to_json(&cfg);
        let reloaded = GatedMlpConfig::load_binary(json.as_bytes()).expect("config reloads");
        assert_eq!(reloaded.activation_bias, Some(bias));

        let mlp = reloaded.init(&device).load_record(record.clone());
        let full = mlp.forward(x.clone());
        assert!(
            max_abs_diff(full.clone(), base_out.clone()) > 1e-4,
            "bias {bias:?} must change GatedMlp output (the draws need |fc2(s · value)| > 1e-4)"
        );
        for t in 0..3 {
            let x_t: Tensor<2> = x.clone().narrow(1, t, 1).squeeze_dim::<2>(1);
            let y_t: Tensor<2> = full.clone().narrow(1, t, 1).squeeze_dim::<2>(1);
            assert!(max_abs_diff(mlp.forward(x_t), y_t) < dtype_tol(1e-5));
        }
    }

    // Older JSON without `activation_bias` loads as `None`.
    let legacy = r#"{"d_model":16,"d_intermediate":32,"multiple_of":16,"has_proj_bias":false}"#;
    let loaded = GatedMlpConfig::load_binary(legacy.as_bytes()).expect("legacy config loads");
    assert_eq!(loaded.activation_bias, None);
}

/// `RmsNormGated` applies `activation_bias` in both gate orders, preserves
/// record compatibility, and supports JSON round-trip.
#[test]
fn rms_norm_gated_activation_bias_and_config() {
    let device = test_device();
    // A bias that shifts the gate by `s` (the fixed `b`, or the channel mean)
    // changes the output only through the gated values of `x`. The `> 1e-4`
    // assert needs draws where that change is not near 0. Seed 0 fixes the
    // draws.
    let _draws = FixedDraws::new(&device, 0);
    let x = Tensor::<3>::random([2, 3, 16], Distribution::Normal(0.0, 1.0), &device);
    let z =Tensor::<3>::random([2, 3, 16], Distribution::Normal(0.0, 1.0), &device);

    for norm_before_gate in [false, true] {
        let base = RmsNormGatedConfig::new(16)
            .with_norm_before_gate(norm_before_gate)
            .init(&device);
        let record = base.clone().into_record();
        let base_out = base.forward(x.clone(), z.clone());

        for bias in [ActivationBias::fixed_silu(), ActivationBias::Adaptive] {
            let cfg = RmsNormGatedConfig::new(16)
                .with_norm_before_gate(norm_before_gate)
                .with_activation_bias(Some(bias));
            let json = config_to_json(&cfg);
            let reloaded =
                RmsNormGatedConfig::load_binary(json.as_bytes()).expect("config reloads");
            assert_eq!(reloaded.activation_bias, Some(bias));

            let norm = reloaded.init(&device).load_record(record.clone());
            let full = norm.forward(x.clone(), z.clone());
            assert!(
                max_abs_diff(full.clone(), base_out.clone()) > 1e-4,
                "bias {bias:?} must change RmsNormGated output (the draws need a change above 1e-4)"
            );
            for t in 0..3 {
                let x_t: Tensor<2> = x.clone().narrow(1, t, 1).squeeze_dim::<2>(1);
                let z_t: Tensor<2> = z.clone().narrow(1, t, 1).squeeze_dim::<2>(1);
                let y_t: Tensor<2> = full.clone().narrow(1, t, 1).squeeze_dim::<2>(1);
                assert!(max_abs_diff(norm.forward(x_t, z_t), y_t) < dtype_tol(1e-5));
            }
        }
    }

    let legacy = r#"{"d_model":16,"norm_before_gate":true}"#;
    let loaded = RmsNormGatedConfig::load_binary(legacy.as_bytes()).expect("legacy config loads");
    assert_eq!(loaded.activation_bias, None);
}

/// `ΣW₂`: the sum of the output weights of an MLP router.
///
/// A bias that shifts each hidden unit by the same `c` moves the logit by
/// `−c·ΣW₂`. The fixed bias shifts by a constant, and the adaptive bias by the
/// channel mean of each position. So when `ΣW₂ ≈ 0`, neither bias changes the
/// router probabilities. The fixed SiLU shift is `c ≈ 0.077` and `σ′ ≤ ¼`, so a
/// change above `1e-4` needs `|ΣW₂| > 1e-4 / (0.077 · ¼) ≈ 0.005`.
fn fc2_weight_sum(router: &Router) -> f32 {
    let w2 = match router {
        Router::MlpPredictor(r) => r.fc2.weight.val(),
        Router::DeltaMlp(r) => r.fc2.weight.val(),
        _ => panic!("the router is not an MLP router"),
    };
    w2.sum().into_scalar::<f32>()
}

/// H-Net MLP routers apply `activation_bias` identically in `probs` and
/// `step_prob`, and `HNetStageShape` serializes `router_activation_bias`.
#[test]
fn hnet_mlp_routers_activation_bias_parity() {
    let device = test_device();
    // With random draws, `ΣW₂` can be near 0 (`fc2_weight_sum`). With seed 0,
    // `|ΣW₂| > 0.6` for each router.
    let _draws = FixedDraws::new(&device, 0);
    let (batch, seq, d_model) = (2, 4, 16);
    let x = Tensor::<3>::random([batch, seq, d_model], Distribution::Normal(0.0, 1.0), &device);

    for (kind, mode) in [
        (RouterKind::MlpPredictor, RoutingMode::End),
        (RouterKind::DeltaMlp, RoutingMode::Start),
    ] {
        let base = Router::init(kind, d_model, &device);
        let record = base.clone().into_record();
        let cache = base.fresh_cache(batch, d_model, &device);
        let base_probs = base.probs(x.clone(), &cache, mode);
        let w2_sum = fc2_weight_sum(&base);
        assert!(
            w2_sum.abs() > 0.005,
            "{kind:?}: ΣW₂ = {w2_sum} is near 0, so no activation bias can change the probabilities"
        );

        for bias in [ActivationBias::fixed_silu(), ActivationBias::Adaptive] {
            let router = Router::init(kind, d_model, &device)
                .with_activation_bias(Some(bias))
                .load_record(record.clone());
            let probs = router.probs(x.clone(), &cache, mode);
            assert!(
                max_abs_diff(probs.clone(), base_probs.clone()) > 1e-4,
                "{kind:?} bias {bias:?} must change router probabilities"
            );

            let mut step_cache = router.fresh_cache(batch, d_model, &device);
            for t in 0..seq {
                let x_t: Tensor<2> = x.clone().narrow(1, t, 1).squeeze_dim::<2>(1);
                let p_t = router.step_prob(x_t.clone(), &step_cache, mode);
                let want: Tensor<1> = probs.clone().narrow(1, t, 1).squeeze_dim::<1>(1);
                assert!(
                    max_abs_diff(p_t, want) < dtype_tol(1e-5),
                    "{kind:?} bias {bias:?} step mismatch at position {t}"
                );
                step_cache = step_cache.after_step(x_t);
            }
        }
    }

    let stage = HNetStageShape::new(NetworkShape::new(1))
        .with_router_kind(RouterKind::DeltaMlp)
        .with_router_activation_bias(Some(ActivationBias::Adaptive));
    let json = config_to_json(&stage);
    let reloaded = HNetStageShape::load_binary(json.as_bytes()).expect("stage reloads");
    assert_eq!(reloaded.router_activation_bias, Some(ActivationBias::Adaptive));
}

/// `RefBlock` applies `activation_bias` identically in `block_forward` and
/// `block_step`, preserves record compatibility, and supports JSON round-trip.
#[test]
fn ref_block_activation_bias_parity_and_config() {
    let device = test_device();
    // A bias that shifts the gate by `s` (the fixed `b`, or the channel mean)
    // moves the output by `−out_proj(s · state)`. The `> 1e-4` assert needs
    // draws where that change is not near 0. Seed 0 fixes the draws.
    let _draws = FixedDraws::new(&device, 0);
    let (batch, seq, d_model) = (2, 4, 12);
    let x = Tensor::<3>::random([batch, seq, d_model], Distribution::Normal(0.0, 1.0), &device);
    let base = RefBlockConfig::new(d_model).init(&device);
    let record = base.clone().into_record();
    let (base_out, _) = base.block_forward(x.clone(), base.fresh_cache(batch, &device), (), None);

    for bias in [ActivationBias::fixed_silu(), ActivationBias::Adaptive] {
        let cfg = RefBlockConfig::new(d_model).with_activation_bias(Some(bias));
        let json = config_to_json(&cfg);
        let reloaded = RefBlockConfig::load_binary(json.as_bytes()).expect("config reloads");
        assert_eq!(reloaded.activation_bias, Some(bias));

        let block = reloaded.init(&device).load_record(record.clone());
        let (full, full_cache) =
            block.block_forward(x.clone(), block.fresh_cache(batch, &device), (), None);
        assert!(
            max_abs_diff(full.clone(), base_out.clone()) > 1e-4,
            "bias {bias:?} must change RefBlock output (the draws need |out_proj(s · state)| > 1e-4)"
        );

        let mut cache = block.fresh_cache(batch, &device);
        for t in 0..seq {
            let x_t: Tensor<2> = x.clone().narrow(1, t, 1).squeeze_dim::<2>(1);
            let (y_t, next) = block.block_step(x_t, cache);
            cache = next;
            let want: Tensor<2> = full.clone().narrow(1, t, 1).squeeze_dim::<2>(1);
            assert!(max_abs_diff(y_t, want) < dtype_tol(1e-5));
        }
        assert!(max_abs_diff(cache.state_bd, full_cache.state_bd) < dtype_tol(1e-5));
    }
}
