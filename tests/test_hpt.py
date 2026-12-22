"""Unit tests for the hpt package (run from the repository root: python -m pytest -q tests).

Groups (in file order):
  * parametrisation rules (hpt/parametrization.py): muP == SP at the base width, effective update
    and init scaling of muP / u-muP, width-independent pre-activations, v2 muP readout, abc-symmetry
    arms, framework-default ("std_*") arms, tapered nets, depth-muP for residual MLPs
  * quantisers (hpt/quant.py): straight-through gradients, exact integer codes, power-of-two scale
    choice, calibrated (re-picked) formats, auto-scale variants, unit-scale QKeras equivalence
  * training (hpt/train.py): per-group Adam LRs, AUC, LR schedules, short smoke runs
  * run-id stability: every option added after the first sweeps must leave the run ids of existing
    results unchanged at its default value (otherwise finished runs would be recomputed by
    sweeps/make_sweep.py), and must change the id when set
  * legacy HGQ layers, training diagnostics (--diag), BitNet ablation precisions
  * hls4ml export / fixed-point emulator (hpt/hls_export.py, hpt/fixed_emu.py); the hls4ml test is
    skipped when hls4ml is not installed
"""
import math

import numpy as np
import pytest
import tensorflow as tf

from hpt.model import build_mlp
from hpt.parametrization import ARMS, get_tensor_rule, layer_shapes
from hpt.quant import WeightQuantizer, optimal_po2_scale


# ---- parametrisation rules ----

def test_mup_equals_sp_at_base_width():
    """At width == d_base (64) muP and SP-sqrtD reduce exactly to SP for every layer."""
    for role, fan_in, fan_out in layer_shapes(64):
        assert get_tensor_rule("mup", role, fan_in, fan_out, 64, 64) == get_tensor_rule("sp", role, fan_in, fan_out, 64, 64)
        assert get_tensor_rule("sp_sqrtD", role, fan_in, fan_out, 64, 64) == get_tensor_rule("sp", role, fan_in, fan_out, 64, 64)


def test_effective_update_scaling():
    """Adam moves the stored weight by ~eta*lr_mult; effective change = multiplier * that.
    muP and u-muP hidden layers must both have effective LR ~ 1/fan_in (relative to base)."""
    for D in (64, 256, 1024):
        mup_rule = get_tensor_rule("mup", "hidden", D, D, D, 64)
        umup_rule = get_tensor_rule("umup", "hidden", D, D, D, 64)
        assert mup_rule.lr_mult * mup_rule.multiplier == pytest.approx(64 / D)
        assert umup_rule.lr_mult * umup_rule.multiplier == pytest.approx(math.sqrt(2) / D)
        # init: effective std of mup and umup hidden weights coincide
        assert mup_rule.init_std * mup_rule.multiplier == pytest.approx(umup_rule.init_std * umup_rule.multiplier)


@pytest.mark.parametrize("arm", ["mup", "umup"])
def test_preactivation_rms_width_independent(arm):
    """Hidden pre-activation RMS at init is the same at D=64 and D=1024 (and ~1 for u-muP)."""
    x = tf.constant(np.random.default_rng(0).normal(size=(4096, 16)).astype("float32"))
    rms = []
    for D in (64, 1024):
        model, _ = build_mlp(arm, D, seed=1)
        _, preactivations = model(x, return_hidden=True)
        rms.append([float(tf.sqrt(tf.reduce_mean(z ** 2))) for z in preactivations[:-1]])
    np.testing.assert_allclose(rms[0], rms[1], rtol=0.1)
    if arm == "umup":
        np.testing.assert_allclose(rms[0], 1.0, rtol=0.15)


# ---- quantisers ----

def test_ste_gradient_passes():
    """The straight-through estimator lets a non-zero gradient through the quantiser."""
    weights = tf.Variable(tf.random.normal((32, 8)))
    quantizer = WeightQuantizer("fixed", 4, "latent", sigma_ref=1.0)
    with tf.GradientTape() as tape:
        y = tf.reduce_sum(quantizer(weights))
    grad = tape.gradient(y, weights).numpy()
    assert np.isfinite(grad).all() and np.abs(grad).sum() > 0


@pytest.mark.parametrize("kind,bits", [("fixed", 8), ("fixed", 4), ("fixed", 2), ("ternary", None),
                                       ("binary", None)])
def test_codes_are_exact(kind, bits):
    """codes() are integers, code * scale * lsb reproduces the quantised weights, and there are at
    most 2^bits (or 3 for ternary / binary) distinct levels."""
    quantizer = WeightQuantizer(kind, bits, "latent", sigma_ref=0.2)
    weights = tf.random.normal((64, 64), stddev=0.2)
    codes = quantizer.codes(weights).numpy()
    np.testing.assert_array_equal(codes, np.round(codes))
    np.testing.assert_allclose(codes * quantizer.s * quantizer.lsb, quantizer(weights).numpy(), atol=1e-6)
    assert len(np.unique(codes)) <= (2 ** bits if bits else 3)


def test_po2_scale_tracks_sigma():
    """The MSE-optimal power-of-two scale is proportional to the weight std."""
    scale_sigma_1 = optimal_po2_scale("fixed", 4, 1.0)
    scale_sigma_1_8 = optimal_po2_scale("fixed", 4, 1.0 / 8)
    assert scale_sigma_1 / scale_sigma_1_8 == pytest.approx(8.0)


# ---- training ----

def test_group_lrs_applied():
    """One Adam step moves each variable by ~eta0*lr_mult (Adam's first step is sign-like)."""
    from hpt.train import main  # noqa: F401  (import check)
    model, _ = build_mlp("mup", 256, seed=0)
    eta0 = 1e-3
    x = tf.random.normal((256, 16))
    y = tf.random.uniform((256,), 0, 5, dtype=tf.int64)
    values_before = [variable.numpy().copy() for variable in model.trainable_variables]
    for variable in model.trainable_variables:
        opt = tf.keras.optimizers.Adam(eta0 * variable.lr_mult)
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(
                y, model(x), from_logits=True))
        grad = tape.gradient(loss, variable)
        opt.apply_gradients([(grad, variable)])
    for value_before, variable in zip(values_before, model.trainable_variables):
        step = np.abs(variable.numpy() - value_before)
        moved = step[step > 0]
        if moved.size:
            assert np.median(moved) == pytest.approx(eta0 * variable.lr_mult, rel=0.05)


def test_auc_scores():
    """Macro one-vs-rest AUC: 1 for perfect scores, ~0.5 for random ones."""
    from hpt.train import auc_scores
    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, 5000)
    perfect = np.eye(5)[y]
    assert auc_scores(y, perfect)[0] == pytest.approx(1.0)
    rand = rng.dirichlet(np.ones(5), 5000)
    assert auc_scores(y, rand)[0] == pytest.approx(0.5, abs=0.03)


# ---- run-id stability (and the parametrisation options that introduced new keys) ----

def test_run_id_backward_compatible():
    """Adding optional keys (range_mode='init', tag='') must not change existing run ids."""
    from hpt.train import CONFIG_KEYS, parse_args, run_id
    args = parse_args(["--arm", "mup", "--width", "64", "--eta0", "0.01"])
    cfg = {key: getattr(args, key) for key in CONFIG_KEYS}
    old = {key: value for key, value in cfg.items() if key not in ("range_mode", "tag")}
    assert run_id(cfg) == run_id(old)
    assert run_id({**cfg, "tag": "own"}) != run_id(cfg)


def test_resmlp_depth_scaling():
    """depth-muP: block multiplier and block LR x sqrt(L_base/L); identity at L = L_base."""
    from hpt.model import build_resmlp
    x = tf.random.normal((64, 16))
    model_l2, info_l2 = build_resmlp("mup", 32, depth=2, depth_scaling="sqrt", depth_base=2)
    model_l2_unscaled, info_l2_unscaled = build_resmlp("mup", 32, depth=2, depth_scaling="none", depth_base=2)
    assert model_l2.branch_mult == model_l2_unscaled.branch_mult == 1.0
    model_l8, info_l8 = build_resmlp("mup", 32, depth=8, depth_scaling="sqrt", depth_base=2)
    assert model_l8.branch_mult == pytest.approx(0.5)
    blocks = [layer_info for layer_info in info_l8 if layer_info["role"] == "hidden"]
    assert len(blocks) == 8 and blocks[0]["lr_mult"] == pytest.approx(0.5 * 64 / 32)
    out, preactivations = model_l8(x, return_hidden=True)
    assert out.shape == (64, 5) and len(preactivations) == 10


def test_new_keys_keep_run_ids():
    """The residual-MLP keys (arch, depth_scaling, depth_base) leave old run ids unchanged."""
    from hpt.train import CONFIG_KEYS, parse_args, run_id
    args = parse_args(["--arm", "sp", "--width", "128", "--eta0", "0.004", "--precision", "fixed4"])
    cfg = {key: getattr(args, key) for key in CONFIG_KEYS}
    legacy = {key: value for key, value in cfg.items()
              if key not in ("range_mode", "tag", "arch", "depth_scaling", "depth_base")}
    assert run_id(cfg) == run_id(legacy)
    assert run_id({**cfg, "arch": "resmlp"}) != run_id(cfg)


def test_mup_readout_scales_as_one_over_width():
    """v2 muP readout: effective std (stored std x multiplier) = sqrt(d_base)/D, i.e. ~1/D, and muP == SP
    at the base width. The legacy (v1) readout scaled as D^(-3/2)."""
    for D in (64, 256, 2048):
        rule = get_tensor_rule("mup", "output", D, 5, D, 64)
        assert rule.init_std * rule.multiplier == pytest.approx(math.sqrt(64) / D)
        assert rule.init_std == pytest.approx(1 / 8) and rule.lr_mult == 1.0
        legacy_rule = get_tensor_rule("mup", "output", D, 5, D, 64, mup_readout="legacy")
        assert legacy_rule.init_std * legacy_rule.multiplier == pytest.approx(64 / D ** 1.5)
    assert get_tensor_rule("mup", "output", 64, 5, 64, 64) == get_tensor_rule("sp", "output", 64, 5, 64, 64)


def test_v2_settings_change_run_ids_but_v1_ids_stay():
    """v1 runs (Adam eps 1e-8, legacy readout) keep their ids; the v2 defaults (eps 1e-14, base
    readout) give new ids, so v1 and v2 results never collide."""
    from hpt.train import CONFIG_KEYS, parse_args, run_id
    v1_args = parse_args(["--arm", "mup", "--width", "256", "--eta0", "0.008", "--adam-eps", "1e-8",
                          "--mup-readout", "legacy"])
    cfg_v1 = {key: getattr(v1_args, key) for key in CONFIG_KEYS}
    legacy = {key: value for key, value in cfg_v1.items()
              if key not in ("range_mode", "tag", "arch", "depth_scaling", "depth_base", "mup_readout")}
    assert run_id(cfg_v1) == run_id(legacy)
    v2_args = parse_args(["--arm", "mup", "--width", "256", "--eta0", "0.008"])
    assert v2_args.adam_eps == 1e-14 and v2_args.mup_readout == "base"
    assert run_id({key: getattr(v2_args, key) for key in CONFIG_KEYS}) != run_id(cfg_v1)


@pytest.mark.parametrize("ref,alt", [("mup", "mup_u"), ("umup", "umup_m")])
def test_abc_symmetry_arms_are_exactly_equivalent(ref, alt):
    """mup_u / umup_m are exact abc-reparametrisations of mup / umup: same effective weights at init and
    the same Adam trajectory (up to float rounding), only the stored scale differs."""
    tf.random.set_seed(0)
    x = tf.random.normal((512, 16))
    y = tf.random.uniform((512,), 0, 5, dtype=tf.int64)
    outs, stored = [], []
    for arm in (ref, alt):
        model, info = build_mlp(arm, 128, seed=3)
        # one Adam instance per LR group, as in hpt.train
        vars_by_lr_mult = {}
        for variable in model.trainable_variables:
            vars_by_lr_mult.setdefault(float(variable.lr_mult), []).append(variable)
        optimizers = [(tf.keras.optimizers.Adam(0.01 * lr_mult, epsilon=1e-14), group_vars)
                      for lr_mult, group_vars in vars_by_lr_mult.items()]
        all_vars = [variable for _, group_vars in optimizers for variable in group_vars]
        for _ in range(20):
            with tf.GradientTape() as tape:
                loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(y, model(x), from_logits=True))
            grads = tape.gradient(loss, all_vars)
            offset = 0
            for optimizer, group_vars in optimizers:
                optimizer.apply_gradients(zip(grads[offset:offset + len(group_vars)], group_vars))
                offset += len(group_vars)
        outs.append(model(x).numpy())
        stored.append([layer_info["init_std"] for layer_info in info])
    np.testing.assert_allclose(outs[1], outs[0], rtol=1e-3, atol=1e-4)
    assert stored[0] != stored[1]          # but the stored scales differ
    if alt == "mup_u":
        assert all(s == pytest.approx(1.0) for s in stored[1])


def test_rms_norm_and_weight_decay_and_no_bias():
    """RMS norm normalises each hidden pre-activation, --no-bias drops biases, and the three new
    options change the run id when set but not at their defaults."""
    model, _ = build_mlp("umup", 64, norm="rms", use_bias=False, seed=0)
    _, preactivations = model(tf.random.normal((256, 16)) * 7.0, return_hidden=True)
    for z in preactivations[:-1]:
        np.testing.assert_allclose(np.sqrt(np.mean(z.numpy() ** 2, axis=-1)), 1.0, rtol=1e-3)
    assert all(not layer.use_bias for layer in model.dense_layers)
    assert len(model.trainable_variables) == 4   # kernels only
    from hpt.train import CONFIG_KEYS, parse_args, run_id
    args = parse_args(["--arm", "mup", "--width", "64", "--eta0", "0.01"])
    cfg = {key: getattr(args, key) for key in CONFIG_KEYS}
    args_new = parse_args(["--arm", "mup", "--width", "64", "--eta0", "0.01", "--norm", "rms", "--weight-decay",
                           "1e-4", "--no-bias"])
    assert run_id({key: getattr(args_new, key) for key in CONFIG_KEYS}) != run_id(cfg)
    legacy = {key: value for key, value in cfg.items() if key not in ("norm", "weight_decay", "no_bias")}
    assert run_id(cfg) == run_id(legacy)


def test_calibrated_weight_formats():
    """Re-picked latent formats: 'max' covers the largest trained weight with a power of two, 'mse' minimises
    quantisation error; weights-only calibration keeps the init-based bias range."""
    from hpt.quant import cover_po2, layer_quantizers, optimal_po2_scale_samples
    rng = np.random.default_rng(0)
    weights = rng.normal(0, 0.3, 50_000).astype("float32")
    weights[0] = 2.7                                   # one outlier
    kernel_q_max, bias_q_max = layer_quantizers("fixed4", "hidden", "latent", 1.0,
                                                {"kernel": weights, "rule": "max", "absmax": 2.7})
    assert kernel_q_max.s == 4.0 == cover_po2(2.7)
    kernel_q_mse, bias_q_mse = layer_quantizers("fixed4", "hidden", "latent", 1.0,
                                                {"kernel": weights, "rule": "mse", "absmax": 2.7})
    assert kernel_q_mse.s == optimal_po2_scale_samples("fixed", 4, weights) < kernel_q_max.s   # MSE accepts clipping the outlier
    _, bias_q_init = layer_quantizers("fixed4", "hidden", "latent", 1.0, None)
    assert bias_q_max.s == bias_q_mse.s == bias_q_init.s


# ---- side project: standard (framework-default) arms, tapered nets, benchmark protocol ----

@pytest.mark.parametrize("arm,expect", [
    ("std_lecun", lambda fan_in, fan_out: 1 / math.sqrt(fan_in)),
    ("std_glorot", lambda fan_in, fan_out: math.sqrt(2 / (fan_in + fan_out))),
    ("std_torch", lambda fan_in, fan_out: 1 / math.sqrt(3 * fan_in)),
])
def test_std_arms_init(arm, expect):
    """Framework-default arms: uniform kernels with the expected std (and bound sqrt(3) * std), no
    multipliers / LR scaling; biases zero except PyTorch's U(-1/sqrt(fan_in), 1/sqrt(fan_in))."""
    for D in (64, 1024):
        model, info = build_mlp(arm, D, seed=3)
        for layer, layer_info in zip(model.dense_layers, info):
            kernel = layer.kernel.numpy()
            assert layer_info["lr_mult"] == 1.0 and layer_info["multiplier"] == 1.0 and layer_info["dist"] == "uniform"
            assert kernel.std() == pytest.approx(expect(layer_info["fan_in"], layer_info["fan_out"]),
                                                 rel=0.1 if kernel.size > 500 else 0.3)
            assert np.abs(kernel).max() <= expect(layer_info["fan_in"], layer_info["fan_out"]) * math.sqrt(3) * (1 + 1e-6)
            bias = layer.bias.numpy()
            if arm == "std_torch":
                assert np.abs(bias).max() <= 1 / math.sqrt(layer_info["fan_in"]) + 1e-7 and bias.std() > 0
            else:
                assert not bias.any()


def test_existing_arms_init_unchanged():
    """the new TensorRule fields default to the old behaviour (normal kernel, zero bias)"""
    rule = get_tensor_rule("sp", "hidden", 64, 64, 64, 64)
    assert rule.dist == "normal" and rule.bias_init_std == 0.0
    model, _ = build_mlp("sp", 64, seed=1)
    assert not model.dense_layers[0].bias.numpy().any()


def test_tapered_net_and_mup_equals_sp_at_base():
    """hidden_dims "64,32,32" is scaled by width/64, and muP == SP at width 64 for tapered nets too."""
    from hpt.parametrization import scaled_hidden_dims
    assert scaled_hidden_dims("64,32,32", 128) == [128, 64, 64]
    assert scaled_hidden_dims("64,32,32", 32) == [32, 16, 16]
    _, sp_info = build_mlp("sp", 64, hidden_dims="64,32,32", n_out=1)
    _, mup_info = build_mlp("mup", 64, hidden_dims="64,32,32", n_out=1)
    assert [(layer_info["fan_in"], layer_info["fan_out"]) for layer_info in sp_info] == [(16, 64), (64, 32), (32, 32), (32, 1)]
    for sp_layer, mup_layer in zip(sp_info, mup_info):
        assert (sp_layer["init_std"], sp_layer["multiplier"], sp_layer["lr_mult"]) == pytest.approx(
            (mup_layer["init_std"], mup_layer["multiplier"], mup_layer["lr_mult"]))
    _, mup_info_d256 = build_mlp("mup", 256, hidden_dims="64,32,32")
    assert [layer_info["lr_mult"] for layer_info in mup_info_d256] == pytest.approx([1.0, 0.25, 0.25, 1.0])
    assert mup_info_d256[-1]["multiplier"] == pytest.approx(0.25)


def test_side_project_keys_keep_run_ids():
    """hidden_dims / schedule / task leave old run ids unchanged at their defaults."""
    from hpt.train import CONFIG_KEYS, parse_args, run_id
    args = parse_args(["--arm", "mup", "--width", "256", "--eta0", "0.01", "--precision", "fixed8"])
    cfg = {key: getattr(args, key) for key in CONFIG_KEYS}
    legacy = {key: value for key, value in cfg.items() if key not in ("hidden_dims", "schedule", "task")}
    assert run_id(cfg) == run_id(legacy)
    for key, value in (("hidden_dims", "64,32,32"), ("schedule", "constant"), ("task", "qg_vs_wzt")):
        assert run_id({**cfg, key: value}) != run_id(cfg)


def test_schedules():
    """lr_factor: constant schedule, cosine end points, warmup_cosine is the default."""
    from hpt.train import lr_factor
    assert lr_factor(500, 1000, 0.05, 0.1, "constant") == 1.0
    assert lr_factor(0, 1000, 0.05, 0.1, "cosine") == 1.0
    assert lr_factor(1000, 1000, 0.05, 0.1, "cosine") == pytest.approx(0.0)
    assert lr_factor(10, 1000, 0.05, 0.1) == lr_factor(10, 1000, 0.05, 0.1, "warmup_cosine")


def test_binary_task_smoke(tmp_path):
    """20-step run of the benchmark protocol (binary q/g vs W/Z/top task) writes a sane result JSON.
    Needs the dataset at data/jets_hlf.npz."""
    import json
    from hpt.train import main
    out = main(["--arm", "std_lecun", "--width", "32", "--hidden-dims", "64,32,32", "--eta0", "0.001",
                "--task", "qg_vs_wzt", "--schedule", "constant", "--adam-eps", "1e-7",
                "--max-steps", "20", "--threads", "0", "--out-dir", str(tmp_path), "--sweep", "t"])
    result = json.load(open(out))
    assert result["layers"][-1]["fan_out"] == 1 and 0.4 < result["final_val_auc"] <= 1.0


# ---- legacy HGQ ----

def _hgq(arm, width, **kw):
    """Build a legacy-HGQ MLP with the given parametrisation arm."""
    from hpt.hgq_layers import build_hgq_mlp
    from hpt.model import layer_plan
    return build_hgq_mlp(layer_plan(arm, width), width=width, **kw)


def test_hgq_multiplier_one_equals_plain_hdense():
    """ScaledHDense with multiplier 1 computes exactly what HGQ's HDense computes"""
    from HGQ.layers import HDense
    model, _ = _hgq("sp", 64)
    x = tf.random.normal((128, 16), seed=1)
    h_in = model.hgq_layers[0](x, training=False)
    layer = model.dense_layers[0]
    ref = HDense(64, activation="relu", beta=0.0)
    ref.build((None, 16))
    ref.kernel.assign(layer.kernel)
    ref.bias.assign(layer.bias)
    ref.kq.fbw.assign(layer.kq.fbw)
    ref.paq.fbw.assign(layer.paq.fbw)
    np.testing.assert_allclose(layer(h_in, training=False).numpy(), ref(h_in, training=False).numpy(), atol=1e-6)


def test_hgq_mup_multiplier_lr_and_bops():
    """muP multiplier / LR multiplier reach the HGQ layers, and the BOPs penalty is part of the graph."""
    model, info = _hgq("mup", 256)
    assert model.dense_layers[-1]._mult == pytest.approx(64 / 256)
    assert model.dense_layers[1].kernel.lr_mult == pytest.approx(64 / 256)
    assert all(hasattr(variable, "lr_mult") for variable in model.trainable_variables)
    model(tf.random.normal((64, 16)), training=True)
    assert len(model.losses) >= 4 and model.bops() > 0   # BOPs penalty is connected (functional graph)
    out, preactivations = model(tf.random.normal((8, 16)), return_hidden=True)
    assert out.shape == (8, 5) and len(preactivations) == 4


def test_hgq_beta_width_scaling_and_run_ids():
    """beta * (64/D)^beta_exp: 3e-6 at D=256 with exponent 2 gives 3e-6/16; hgq_* keys keep old run ids."""
    model, _ = _hgq("sp", 256, beta=3e-6, beta_exp=2.0)
    assert float(model.dense_layers[0].beta) == pytest.approx(3e-6 / 16)
    from hpt.train import CONFIG_KEYS, parse_args, run_id
    args = parse_args(["--arm", "sp", "--width", "64", "--eta0", "0.01"])
    cfg = {key: getattr(args, key) for key in CONFIG_KEYS}
    legacy = {key: value for key, value in cfg.items() if not key.startswith("hgq_")}
    assert run_id(cfg) == run_id(legacy)
    assert run_id({**cfg, "hgq_beta": 3e-5}) != run_id(cfg)


# ---- training diagnostics (--diag) ----

def test_diag_keeps_run_ids_and_records(tmp_path):
    """--diag does not change the run id and records per-variable / per-layer statistics at
    steps 0..9 and the last step. Needs the dataset at data/jets_hlf.npz."""
    import json
    from hpt.train import CONFIG_KEYS, main, parse_args, run_id
    args = parse_args(["--arm", "mup", "--width", "64", "--eta0", "0.01"])
    cfg = {key: getattr(args, key) for key in CONFIG_KEYS}
    assert run_id(cfg) == run_id({key: value for key, value in cfg.items() if key != "diag"})
    for width in (32, 64):
        out = main(["--arm", "mup", "--width", str(width), "--eta0", "0.01", "--precision", "fixed4",
                    "--scale-mode", "auto", "--max-steps", "12", "--threads", "0", "--diag",
                    "--out-dir", str(tmp_path), "--sweep", "d"])
        diag = json.load(open(out))["history"]["diag"]
        assert [record["step"] for record in diag] == list(range(10)) + [11]
        kinds = {variable_stats["kind"] for variable_stats in diag[0]["vars"]}
        assert kinds == {"kernel", "bias"} and len(diag[0]["layers"]) == 4
        assert all(layer_stats["scale_mean"] > 0 and layer_stats["grad_act_rms"] > 0
                   for layer_stats in diag[0]["layers"])


# ---- study 1: auto-scale quantisation ----

def test_hidden_lr_exp():
    """hidden_lr_exp gamma: muP hidden-layer LR multiplier (d_base/D)^gamma; gamma=1 is plain muP,
    other layers and SP are unaffected, and the key keeps old run ids at its default."""
    from hpt.train import CONFIG_KEYS, parse_args, run_id
    for D in (64, 256, 1024):
        assert get_tensor_rule("mup", "hidden", D, D, D, 64, hidden_lr_exp=1.0) == get_tensor_rule("mup", "hidden", D, D, D, 64)
        rule = get_tensor_rule("mup", "hidden", D, D, D, 64, hidden_lr_exp=0.5)
        assert rule.lr_mult == pytest.approx(math.sqrt(64 / D))
        for role, fan_in, fan_out in (("input", 16, D), ("output", D, 5)):   # only hidden layers change
            assert get_tensor_rule("mup", role, fan_in, fan_out, D, 64, hidden_lr_exp=0.5) == get_tensor_rule("mup", role, fan_in, fan_out, D, 64)
    assert get_tensor_rule("sp", "hidden", 256, 256, 256, 64, hidden_lr_exp=0.5) == get_tensor_rule("sp", "hidden", 256, 256, 256, 64)
    args = parse_args(["--arm", "mup", "--width", "64", "--eta0", "0.01"])
    cfg = {key: getattr(args, key) for key in CONFIG_KEYS}
    assert run_id(cfg) == run_id({key: value for key, value in cfg.items() if key != "hidden_lr_exp"})
    assert run_id({**cfg, "hidden_lr_exp": 0.5}) != run_id(cfg)


def test_auto_scale_variants():
    """auto_epoch (scale frozen between refreshes), auto_tensor (one po2 scale per tensor) and
    auto_float (per-channel float scale) behave as described, and all pass STE gradients."""
    rng = np.random.default_rng(0)
    weights = tf.constant(rng.normal(scale=0.05, size=(64, 32)).astype("float32"))
    auto = WeightQuantizer("fixed", 4, "auto")
    ref = auto(weights).numpy()
    # auto_epoch right after a refresh reproduces auto; after the weights move, its scale stays frozen
    epoch_q = WeightQuantizer("fixed", 4, "auto_epoch")
    epoch_q.refresh(weights)
    np.testing.assert_allclose(epoch_q(weights).numpy(), ref, atol=1e-7)
    scale_after_refresh = epoch_q.epoch_scale.numpy().copy()
    moved_weights = weights * 3.0
    _ = epoch_q(moved_weights)
    np.testing.assert_array_equal(epoch_q.epoch_scale.numpy(), scale_after_refresh)
    codes = epoch_q.codes(moved_weights).numpy()
    assert np.all(np.abs(codes) <= 7) and np.allclose(codes, np.round(codes))
    # auto_tensor: one power-of-two scale for the whole tensor
    tensor_q = WeightQuantizer("fixed", 4, "auto_tensor")
    out = tensor_q(weights).numpy()
    assert tensor_q.q.scale.shape == (1, 1)
    tensor_scale = float(np.asarray(tensor_q.q.scale).ravel()[0])
    assert math.log2(tensor_scale) == pytest.approx(round(math.log2(tensor_scale)))
    assert len(np.unique(np.round(out / (tensor_scale / 8), 4))) <= 15
    # auto_float: per-channel scale, not restricted to powers of two
    float_q = WeightQuantizer("fixed", 4, "auto_float")
    float_q(weights)
    channel_scales = np.asarray(float_q.q.scale).ravel()
    assert channel_scales.shape == (32,) and not np.allclose(np.log2(channel_scales), np.round(np.log2(channel_scales)))
    # STE gradient passes for all variants
    for quantizer in (epoch_q, tensor_q, float_q):
        variable = tf.Variable(weights)
        with tf.GradientTape() as tape:
            y = tf.reduce_sum(quantizer(variable) * 2.0)
        np.testing.assert_allclose(tape.gradient(y, variable).numpy(), 2.0)


def test_auto_epoch_trains_and_refreshes(tmp_path):
    """1200 steps with auto_epoch scales train without diverging. Needs data/jets_hlf.npz."""
    import json
    from hpt.train import main
    out = main(["--arm", "mup", "--width", "64", "--eta0", "0.01", "--precision", "fixed4",
                "--scale-mode", "auto_epoch", "--max-steps", "1200", "--threads", "0",
                "--out-dir", str(tmp_path), "--sweep", "e"])
    result = json.load(open(out))
    assert not result["diverged"] and result["history"]["val_loss"][-1] < result["init_val_loss"]


# ---- docs/derivations.md: rule table generated from the code ----

def test_derivations_rules_table_matches_code():
    """The rule table in docs/derivations.md is up to date (python -m analysis.rules_table --check)."""
    import os, subprocess, sys
    completed = subprocess.run([sys.executable, "-m", "analysis.rules_table", "--check"],
                               cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               capture_output=True, text=True)
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_bitnet_ablation_precisions():
    """bitnet_tern_frozen: beta frozen at the Q1.7-rounded expected |W| at init (does not follow the
    weights); bitnet_bin_noact: no input quantiser; plain bitnet_bin: dynamic beta + input quantiser."""
    import math
    import numpy as np
    from hpt.bitnet import BitNetWeightQuantizer, expected_absmean
    from hpt.model import build_mlp
    model, info = build_mlp("mup", 64, precision="bitnet_tern_frozen", seed=0)
    assert len(model.dense_layers) == 4
    for layer in model.dense_layers:
        kernel_q = layer.kernel_quantizer
        init_absmean = expected_absmean(layer.rule.init_std, layer.rule.dist)
        assert abs(kernel_q.frozen_beta - min(max(round(init_absmean * 128), 1) / 128, 1 - 1 / 128)) < 1e-12
        weights = layer.kernel.numpy() * 3.0          # beta must not follow |W|
        quantised = BitNetWeightQuantizer("tern", 7, init_absmean)(weights).numpy()
        magnitudes = np.abs(quantised)
        assert np.allclose(magnitudes[magnitudes > 1e-4], kernel_q.frozen_beta, atol=1e-5) and (magnitudes <= 1e-4).any()
        assert layer.input_quantizer is not None
    model_noact = build_mlp("mup", 64, precision="bitnet_bin_noact", seed=0)[0]
    assert all(layer.input_quantizer is None for layer in model_noact.dense_layers)
    model_plain = build_mlp("mup", 64, precision="bitnet_bin", seed=0)[0]
    assert all(layer.kernel_quantizer.frozen_beta is None and layer.input_quantizer is not None
               for layer in model_plain.dense_layers)
    assert math.isclose(expected_absmean(1.0), math.sqrt(2 / math.pi))


# ---- study 6: hls4ml export / emulation ----

def test_hls_keys_keep_run_ids():
    """save_model is an output path (not part of the run id); latent_scale keeps old ids at its default."""
    from hpt.train import CONFIG_KEYS, parse_args, run_id
    args = parse_args(["--arm", "mup", "--width", "256", "--eta0", "0.01", "--precision", "fixed4"])
    cfg = {key: getattr(args, key) for key in CONFIG_KEYS}
    assert "save_model" not in CONFIG_KEYS             # output path, not part of the run
    legacy = {key: value for key, value in cfg.items() if key != "latent_scale"}
    assert run_id(cfg) == run_id(legacy)
    assert run_id({**cfg, "latent_scale": "unit"}) != run_id(cfg)


def test_latent_scale_unit_is_standard_qkeras():
    """latent_scale="unit" quantisers are bit-identical to plain QKeras quantized_bits / quantized_relu."""
    from qkeras import quantized_bits, quantized_relu
    from hpt.quant import act_quantizer, layer_quantizers
    weights = tf.constant(np.random.default_rng(0).normal(0, 0.4, (64, 32)).astype(np.float32))
    for bits in (4, 8):
        kernel_q, bias_q = layer_quantizers(f"fixed{bits}", "hidden", "latent", 0.05, latent_scale="unit")
        ref = quantized_bits(bits, 0, alpha=1)(weights).numpy()
        np.testing.assert_array_equal(kernel_q(weights).numpy(), ref)
        np.testing.assert_array_equal(bias_q(weights).numpy(), ref)
        activations = tf.constant(np.random.default_rng(1).normal(0.3, 0.6, (256,)).astype(np.float32))
        np.testing.assert_array_equal(act_quantizer(f"fixed{bits}", latent_scale="unit")(activations).numpy(),
                                      quantized_relu(bits, 0)(activations).numpy())


def test_exact_grid():
    """exact_grid(values, max_bits) finds the narrowest fixed<W,I> type that represents all values exactly."""
    from hpt.hls_export import exact_grid
    # small values must not collapse to code 0 (regression: fixed<1,17> zeroed a readout)
    type_name, values = exact_grid([0.031005859375, 0.0, -0.031005859375], 16)
    assert type_name == "fixed<8,-4>" and values[0] == 0.031005859375
    # STE float noise is snapped away
    type_name, values = exact_grid([0.2265625 + 3e-8, -0.2265625], 16)
    assert type_name == "fixed<6,-1>" and values[0] == 0.2265625
    # non-dyadic (u-muP multiplier sqrt(2)/8 at fan_in 64) -> no exact type within the cap
    assert exact_grid(np.array([1, 2, 3]) * 2 ** -2.5, 12)[0] is None


def _toy_model(arm, width, precision, seed=0):
    """Untrained 3-hidden-layer MLP (latent scale mode, d_base 64) for the export tests."""
    from hpt.model import build_mlp
    model, _ = build_mlp(arm, width, 3, precision, "latent", 64, seed)
    return model


def test_hls_export_exact_and_emulator(tmp_path):
    """exact policy through hls4ml reproduces the Python model; the NumPy emulator equals
    hls4ml's compiled C++ under narrow policies; u-muP at fan_in 64 is flagged non-exact."""
    pytest.importorskip("hls4ml")
    from hpt.fixed_emu import emulate
    from hpt.hls_export import convert, effective_layers, hls_config, keras_twin, profile_ranges
    X = np.random.default_rng(0).normal(0, 1.5, (300, 16)).astype(np.float32)
    model = _toy_model("mup", 32, "fixed4")
    layers = effective_layers(model)
    keras_model = keras_twin(layers)
    cfg, notes = hls_config(keras_model, layers, "exact")
    assert notes["nonexact_weights"] == []
    hls_model = convert(keras_model, cfg, tmp_path / "exact")
    np.testing.assert_allclose(np.asarray(hls_model.predict(X)).reshape(-1, 5), model.predict(X, verbose=0), atol=1e-6)
    ranges = profile_ranges(keras_model, X)
    for policy in ("default16", "scan12", "auto"):
        cfg, _ = hls_config(keras_model, layers, policy, "fixed", ranges)
        hls_model = convert(keras_model, cfg, tmp_path / policy)
        hls_out = np.asarray(hls_model.predict(X), np.float64).reshape(-1, 5)
        np.testing.assert_allclose(emulate(hls_model, X), hls_out, rtol=0, atol=1e-6 * max(1, np.abs(hls_out).max()))
    umup_model = _toy_model("umup", 64, "fixed4")
    umup_layers = effective_layers(umup_model)
    _, notes = hls_config(keras_twin(umup_layers), umup_layers, "exact")
    assert notes["nonexact_weights"] == ["dense_1.weight", "dense_2.weight"]


def test_fixed_emu_rounding_modes():
    """_round_shift(k, 2, mode) == k / 4 rounded with the ap_fixed rounding mode."""
    from hpt.fixed_emu import _round_shift
    codes = np.array([-7, -6, -5, -3, -2, -1, 1, 2, 3, 5, 6, 7], np.int64)       # / 4
    expected = {"TRN": np.floor(codes / 4), "RND": np.floor(codes / 4 + 0.5),
                "RND_CONV": np.round(codes / 4), "TRN_ZERO": np.trunc(codes / 4)}
    for mode, expected_codes in expected.items():
        np.testing.assert_array_equal(_round_shift(codes, 2, mode), expected_codes.astype(np.int64), err_msg=mode)


def test_fixed_emu_c_kernel_matches_numpy():
    """The C dense kernel dense_round (compiled with g++ on first use) equals the NumPy reference for every rounding mode."""
    from hpt.fixed_emu import _round_shift, dense_round
    rng = np.random.default_rng(0)
    x = rng.integers(-2 ** 12, 2 ** 12, (40, 24))
    w = rng.integers(-2 ** 15, 2 ** 15, (24, 16))
    for mode in ("TRN", "RND", "RND_CONV", "TRN_ZERO", "RND_ZERO", "RND_MIN_INF", "RND_INF"):
        np.testing.assert_array_equal(dense_round(x, w, 7, mode),
                                      _round_shift(x[:, :, None] * w[None], 7, mode).sum(1), err_msg=mode)
