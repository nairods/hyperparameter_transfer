import math

import numpy as np
import pytest
import tensorflow as tf

from hpt.model import build_mlp
from hpt.parametrization import ARMS, get_tensor_rule, layer_shapes
from hpt.quant import WeightQuantizer, optimal_po2_scale


def test_mup_equals_sp_at_base_width():
    for role, fi, fo in layer_shapes(64):
        assert get_tensor_rule("mup", role, fi, fo, 64, 64) == get_tensor_rule("sp", role, fi, fo, 64, 64)
        assert get_tensor_rule("sp_sqrtD", role, fi, fo, 64, 64) == get_tensor_rule("sp", role, fi, fo, 64, 64)


def test_effective_update_scaling():
    """Adam moves the stored weight by ~eta*lr_mult; effective change = multiplier * that.
    muP and u-muP hidden layers must both have effective LR ~ 1/fan_in (relative to base)."""
    for D in (64, 256, 1024):
        m = get_tensor_rule("mup", "hidden", D, D, D, 64)
        u = get_tensor_rule("umup", "hidden", D, D, D, 64)
        assert m.lr_mult * m.multiplier == pytest.approx(64 / D)
        assert u.lr_mult * u.multiplier == pytest.approx(math.sqrt(2) / D)
        # init: effective std of mup and umup hidden weights coincide
        assert m.init_std * m.multiplier == pytest.approx(u.init_std * u.multiplier)


@pytest.mark.parametrize("arm", ["mup", "umup"])
def test_preactivation_rms_width_independent(arm):
    x = tf.constant(np.random.default_rng(0).normal(size=(4096, 16)).astype("float32"))
    rms = []
    for D in (64, 1024):
        model, _ = build_mlp(arm, D, seed=1)
        _, pre = model(x, return_hidden=True)
        rms.append([float(tf.sqrt(tf.reduce_mean(z ** 2))) for z in pre[:-1]])
    np.testing.assert_allclose(rms[0], rms[1], rtol=0.1)
    if arm == "umup":
        np.testing.assert_allclose(rms[0], 1.0, rtol=0.15)


def test_ste_gradient_passes():
    w = tf.Variable(tf.random.normal((32, 8)))
    q = WeightQuantizer("fixed", 4, "latent", sigma_ref=1.0)
    with tf.GradientTape() as t:
        y = tf.reduce_sum(q(w))
    g = t.gradient(y, w).numpy()
    assert np.isfinite(g).all() and np.abs(g).sum() > 0


@pytest.mark.parametrize("kind,bits", [("fixed", 8), ("fixed", 4), ("fixed", 2), ("ternary", None),
                                       ("binary", None)])
def test_codes_are_exact(kind, bits):
    q = WeightQuantizer(kind, bits, "latent", sigma_ref=0.2)
    w = tf.random.normal((64, 64), stddev=0.2)
    c = q.codes(w).numpy()
    np.testing.assert_array_equal(c, np.round(c))
    np.testing.assert_allclose(c * q.s * q.lsb, q(w).numpy(), atol=1e-6)
    assert len(np.unique(c)) <= (2 ** bits if bits else 3)


def test_po2_scale_tracks_sigma():
    s1 = optimal_po2_scale("fixed", 4, 1.0)
    s2 = optimal_po2_scale("fixed", 4, 1.0 / 8)
    assert s1 / s2 == pytest.approx(8.0)


def test_group_lrs_applied():
    """One Adam step moves each variable by ~eta0*lr_mult (Adam's first step is sign-like)."""
    from hpt.train import main  # noqa: F401  (import check)
    model, _ = build_mlp("mup", 256, seed=0)
    eta0 = 1e-3
    x = tf.random.normal((256, 16))
    y = tf.random.uniform((256,), 0, 5, dtype=tf.int64)
    before = [v.numpy().copy() for v in model.trainable_variables]
    for v in model.trainable_variables:
        opt = tf.keras.optimizers.Adam(eta0 * v.lr_mult)
        with tf.GradientTape() as t:
            loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(
                y, model(x), from_logits=True))
        g = t.gradient(loss, v)
        opt.apply_gradients([(g, v)])
    for b, v in zip(before, model.trainable_variables):
        step = np.abs(v.numpy() - b)
        moved = step[step > 0]
        if moved.size:
            assert np.median(moved) == pytest.approx(eta0 * v.lr_mult, rel=0.05)


def test_auc_scores():
    from hpt.train import auc_scores
    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, 5000)
    perfect = np.eye(5)[y]
    assert auc_scores(y, perfect)[0] == pytest.approx(1.0)
    rand = rng.dirichlet(np.ones(5), 5000)
    assert auc_scores(y, rand)[0] == pytest.approx(0.5, abs=0.03)


def test_run_id_backward_compatible():
    """Adding optional keys (range_mode='init', tag='') must not change existing run ids."""
    from hpt.train import CONFIG_KEYS, parse_args, run_id
    a = parse_args(["--arm", "mup", "--width", "64", "--eta0", "0.01"])
    cfg = {k: getattr(a, k) for k in CONFIG_KEYS}
    old = {k: v for k, v in cfg.items() if k not in ("range_mode", "tag")}
    assert run_id(cfg) == run_id(old)
    assert run_id({**cfg, "tag": "own"}) != run_id(cfg)


def test_resmlp_depth_scaling():
    """depth-muP: block multiplier and block LR x sqrt(L_base/L); identity at L = L_base."""
    from hpt.model import build_resmlp
    x = tf.random.normal((64, 16))
    m2, info2 = build_resmlp("mup", 32, depth=2, depth_scaling="sqrt", depth_base=2)
    m2n, info2n = build_resmlp("mup", 32, depth=2, depth_scaling="none", depth_base=2)
    assert m2.branch_mult == m2n.branch_mult == 1.0
    m8, info8 = build_resmlp("mup", 32, depth=8, depth_scaling="sqrt", depth_base=2)
    assert m8.branch_mult == pytest.approx(0.5)
    blk = [i for i in info8 if i["role"] == "hidden"]
    assert len(blk) == 8 and blk[0]["lr_mult"] == pytest.approx(0.5 * 64 / 32)
    out, pre = m8(x, return_hidden=True)
    assert out.shape == (64, 5) and len(pre) == 10


def test_new_keys_keep_run_ids():
    from hpt.train import CONFIG_KEYS, parse_args, run_id
    a = parse_args(["--arm", "sp", "--width", "128", "--eta0", "0.004", "--precision", "fixed4"])
    cfg = {k: getattr(a, k) for k in CONFIG_KEYS}
    legacy = {k: v for k, v in cfg.items()
              if k not in ("range_mode", "tag", "arch", "depth_scaling", "depth_base")}
    assert run_id(cfg) == run_id(legacy)
    assert run_id({**cfg, "arch": "resmlp"}) != run_id(cfg)


def test_mup_readout_scales_as_one_over_width():
    """v2 muP readout: effective std (stored std x multiplier) = sqrt(d_base)/D, i.e. ~1/D, and muP == SP
    at the base width. The legacy (v1) readout scaled as D^(-3/2)."""
    for D in (64, 256, 2048):
        r = get_tensor_rule("mup", "output", D, 5, D, 64)
        assert r.init_std * r.multiplier == pytest.approx(math.sqrt(64) / D)
        assert r.init_std == pytest.approx(1 / 8) and r.lr_mult == 1.0
        old = get_tensor_rule("mup", "output", D, 5, D, 64, mup_readout="legacy")
        assert old.init_std * old.multiplier == pytest.approx(64 / D ** 1.5)
    assert get_tensor_rule("mup", "output", 64, 5, 64, 64) == get_tensor_rule("sp", "output", 64, 5, 64, 64)


def test_v2_settings_change_run_ids_but_v1_ids_stay():
    from hpt.train import CONFIG_KEYS, parse_args, run_id
    v1 = parse_args(["--arm", "mup", "--width", "256", "--eta0", "0.008", "--adam-eps", "1e-8",
                     "--mup-readout", "legacy"])
    cfg1 = {k: getattr(v1, k) for k in CONFIG_KEYS}
    legacy = {k: v for k, v in cfg1.items()
              if k not in ("range_mode", "tag", "arch", "depth_scaling", "depth_base", "mup_readout")}
    assert run_id(cfg1) == run_id(legacy)
    v2 = parse_args(["--arm", "mup", "--width", "256", "--eta0", "0.008"])
    assert v2.adam_eps == 1e-14 and v2.mup_readout == "base"
    assert run_id({k: getattr(v2, k) for k in CONFIG_KEYS}) != run_id(cfg1)


@pytest.mark.parametrize("ref,alt", [("mup", "mup_u"), ("umup", "umup_m")])
def test_abc_symmetry_arms_are_exactly_equivalent(ref, alt):
    """mup_u / umup_m are exact abc-reparametrisations of mup / umup: same effective weights at init and
    the same Adam trajectory (up to float rounding), only the stored scale differs."""
    tf.random.set_seed(0)
    x = tf.random.normal((512, 16))
    y = tf.random.uniform((512,), 0, 5, dtype=tf.int64)
    outs, stored = [], []
    for arm in (ref, alt):
        m, info = build_mlp(arm, 128, seed=3)
        opts = {}
        for v in m.trainable_variables:
            opts.setdefault(float(v.lr_mult), []).append(v)
        opt_list = [(tf.keras.optimizers.Adam(0.01 * k, epsilon=1e-14), vs) for k, vs in opts.items()]
        allv = [v for _, vs in opt_list for v in vs]
        for _ in range(20):
            with tf.GradientTape() as t:
                loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(y, m(x), from_logits=True))
            g = t.gradient(loss, allv)
            i = 0
            for o, vs in opt_list:
                o.apply_gradients(zip(g[i:i + len(vs)], vs))
                i += len(vs)
        outs.append(m(x).numpy())
        stored.append([l["init_std"] for l in info])
    np.testing.assert_allclose(outs[1], outs[0], rtol=1e-3, atol=1e-4)
    assert stored[0] != stored[1]          # but the stored scales differ
    if alt == "mup_u":
        assert all(s == pytest.approx(1.0) for s in stored[1])


def test_rms_norm_and_weight_decay_and_no_bias():
    m, _ = build_mlp("umup", 64, norm="rms", use_bias=False, seed=0)
    _, pre = m(tf.random.normal((256, 16)) * 7.0, return_hidden=True)
    for z in pre[:-1]:
        np.testing.assert_allclose(np.sqrt(np.mean(z.numpy() ** 2, axis=-1)), 1.0, rtol=1e-3)
    assert all(not l.use_bias for l in m.dense_layers)
    assert len(m.trainable_variables) == 4   # kernels only
    from hpt.train import CONFIG_KEYS, parse_args, run_id
    a = parse_args(["--arm", "mup", "--width", "64", "--eta0", "0.01"])
    cfg = {k: getattr(a, k) for k in CONFIG_KEYS}
    b = parse_args(["--arm", "mup", "--width", "64", "--eta0", "0.01", "--norm", "rms", "--weight-decay",
                    "1e-4", "--no-bias"])
    assert run_id({k: getattr(b, k) for k in CONFIG_KEYS}) != run_id(cfg)
    legacy = {k: v for k, v in cfg.items() if k not in ("norm", "weight_decay", "no_bias")}
    assert run_id(cfg) == run_id(legacy)


def test_calibrated_weight_formats():
    """Re-picked latent formats: 'max' covers the largest trained weight with a power of two, 'mse' minimises
    quantisation error; weights-only calibration keeps the init-based bias range."""
    from hpt.quant import cover_po2, layer_quantizers, optimal_po2_scale_samples
    rng = np.random.default_rng(0)
    w = rng.normal(0, 0.3, 50_000).astype("float32")
    w[0] = 2.7                                   # one outlier
    kq, bq = layer_quantizers("fixed4", "hidden", "latent", 1.0, {"kernel": w, "rule": "max", "absmax": 2.7})
    assert kq.s == 4.0 == cover_po2(2.7)
    kq2, bq2 = layer_quantizers("fixed4", "hidden", "latent", 1.0, {"kernel": w, "rule": "mse", "absmax": 2.7})
    assert kq2.s == optimal_po2_scale_samples("fixed", 4, w) < kq.s   # MSE accepts clipping the outlier
    _, bq_init = layer_quantizers("fixed4", "hidden", "latent", 1.0, None)
    assert bq.s == bq2.s == bq_init.s


# ---- side project: standard (framework-default) arms, tapered nets, benchmark protocol ----

@pytest.mark.parametrize("arm,expect", [
    ("std_lecun", lambda fi, fo: 1 / math.sqrt(fi)),
    ("std_glorot", lambda fi, fo: math.sqrt(2 / (fi + fo))),
    ("std_torch", lambda fi, fo: 1 / math.sqrt(3 * fi)),
])
def test_std_arms_init(arm, expect):
    for D in (64, 1024):
        model, info = build_mlp(arm, D, seed=3)
        for l, i in zip(model.dense_layers, info):
            k = l.kernel.numpy()
            assert i["lr_mult"] == 1.0 and i["multiplier"] == 1.0 and i["dist"] == "uniform"
            assert k.std() == pytest.approx(expect(i["fan_in"], i["fan_out"]), rel=0.1 if k.size > 500 else 0.3)
            assert np.abs(k).max() <= expect(i["fan_in"], i["fan_out"]) * math.sqrt(3) * (1 + 1e-6)
            b = l.bias.numpy()
            if arm == "std_torch":
                assert np.abs(b).max() <= 1 / math.sqrt(i["fan_in"]) + 1e-7 and b.std() > 0
            else:
                assert not b.any()


def test_existing_arms_init_unchanged():
    """the new TensorRule fields default to the old behaviour (normal kernel, zero bias)"""
    r = get_tensor_rule("sp", "hidden", 64, 64, 64, 64)
    assert r.dist == "normal" and r.bias_init_std == 0.0
    model, _ = build_mlp("sp", 64, seed=1)
    assert not model.dense_layers[0].bias.numpy().any()


def test_tapered_net_and_mup_equals_sp_at_base():
    from hpt.parametrization import scaled_hidden_dims
    assert scaled_hidden_dims("64,32,32", 128) == [128, 64, 64]
    assert scaled_hidden_dims("64,32,32", 32) == [32, 16, 16]
    _, sp = build_mlp("sp", 64, hidden_dims="64,32,32", n_out=1)
    _, mu = build_mlp("mup", 64, hidden_dims="64,32,32", n_out=1)
    assert [(i["fan_in"], i["fan_out"]) for i in sp] == [(16, 64), (64, 32), (32, 32), (32, 1)]
    for a, b in zip(sp, mu):
        assert (a["init_std"], a["multiplier"], a["lr_mult"]) == pytest.approx((b["init_std"], b["multiplier"], b["lr_mult"]))
    _, mu4 = build_mlp("mup", 256, hidden_dims="64,32,32")
    assert [i["lr_mult"] for i in mu4] == pytest.approx([1.0, 0.25, 0.25, 1.0])
    assert mu4[-1]["multiplier"] == pytest.approx(0.25)


def test_side_project_keys_keep_run_ids():
    from hpt.train import CONFIG_KEYS, parse_args, run_id
    a = parse_args(["--arm", "mup", "--width", "256", "--eta0", "0.01", "--precision", "fixed8"])
    cfg = {k: getattr(a, k) for k in CONFIG_KEYS}
    legacy = {k: v for k, v in cfg.items() if k not in ("hidden_dims", "schedule", "task")}
    assert run_id(cfg) == run_id(legacy)
    for k, v in (("hidden_dims", "64,32,32"), ("schedule", "constant"), ("task", "qg_vs_wzt")):
        assert run_id({**cfg, k: v}) != run_id(cfg)


def test_schedules():
    from hpt.train import lr_factor
    assert lr_factor(500, 1000, 0.05, 0.1, "constant") == 1.0
    assert lr_factor(0, 1000, 0.05, 0.1, "cosine") == 1.0
    assert lr_factor(1000, 1000, 0.05, 0.1, "cosine") == pytest.approx(0.0)
    assert lr_factor(10, 1000, 0.05, 0.1) == lr_factor(10, 1000, 0.05, 0.1, "warmup_cosine")


def test_binary_task_smoke(tmp_path):
    import json
    from hpt.train import main
    out = main(["--arm", "std_lecun", "--width", "32", "--hidden-dims", "64,32,32", "--eta0", "0.001",
                "--task", "qg_vs_wzt", "--schedule", "constant", "--adam-eps", "1e-7",
                "--max-steps", "20", "--threads", "0", "--out-dir", str(tmp_path), "--sweep", "t"])
    r = json.load(open(out))
    assert r["layers"][-1]["fan_out"] == 1 and 0.4 < r["final_val_auc"] <= 1.0


# ---- legacy HGQ ----

def _hgq(arm, width, **kw):
    from hpt.hgq_layers import build_hgq_mlp
    from hpt.model import layer_plan
    return build_hgq_mlp(layer_plan(arm, width), width=width, **kw)


def test_hgq_multiplier_one_equals_plain_hdense():
    """ScaledHDense with multiplier 1 computes exactly what HGQ's HDense computes"""
    from HGQ.layers import HDense
    model, _ = _hgq("sp", 64)
    x = tf.random.normal((128, 16), seed=1)
    h_in = model.hgq_layers[0](x, training=False)
    l = model.dense_layers[0]
    ref = HDense(64, activation="relu", beta=0.0)
    ref.build((None, 16))
    ref.kernel.assign(l.kernel)
    ref.bias.assign(l.bias)
    ref.kq.fbw.assign(l.kq.fbw)
    ref.paq.fbw.assign(l.paq.fbw)
    np.testing.assert_allclose(l(h_in, training=False).numpy(), ref(h_in, training=False).numpy(), atol=1e-6)


def test_hgq_mup_multiplier_lr_and_bops():
    model, info = _hgq("mup", 256)
    assert model.dense_layers[-1]._mult == pytest.approx(64 / 256)
    assert model.dense_layers[1].kernel.lr_mult == pytest.approx(64 / 256)
    assert all(hasattr(v, "lr_mult") for v in model.trainable_variables)
    model(tf.random.normal((64, 16)), training=True)
    assert len(model.losses) >= 4 and model.bops() > 0   # BOPs penalty is connected (functional graph)
    out, pre = model(tf.random.normal((8, 16)), return_hidden=True)
    assert out.shape == (8, 5) and len(pre) == 4


def test_hgq_beta_width_scaling_and_run_ids():
    m, _ = _hgq("sp", 256, beta=3e-6, beta_exp=2.0)
    assert float(m.dense_layers[0].beta) == pytest.approx(3e-6 / 16)
    from hpt.train import CONFIG_KEYS, parse_args, run_id
    a = parse_args(["--arm", "sp", "--width", "64", "--eta0", "0.01"])
    cfg = {k: getattr(a, k) for k in CONFIG_KEYS}
    legacy = {k: v for k, v in cfg.items() if not k.startswith("hgq_")}
    assert run_id(cfg) == run_id(legacy)
    assert run_id({**cfg, "hgq_beta": 3e-5}) != run_id(cfg)


# ---- training diagnostics (--diag) ----

def test_diag_keeps_run_ids_and_records(tmp_path):
    import json
    from hpt.train import CONFIG_KEYS, main, parse_args, run_id
    a = parse_args(["--arm", "mup", "--width", "64", "--eta0", "0.01"])
    cfg = {k: getattr(a, k) for k in CONFIG_KEYS}
    assert run_id(cfg) == run_id({k: v for k, v in cfg.items() if k != "diag"})
    for w in (32, 64):
        out = main(["--arm", "mup", "--width", str(w), "--eta0", "0.01", "--precision", "fixed4",
                    "--scale-mode", "auto", "--max-steps", "12", "--threads", "0", "--diag",
                    "--out-dir", str(tmp_path), "--sweep", "d"])
        d = json.load(open(out))["history"]["diag"]
        assert [x["step"] for x in d] == list(range(10)) + [11]
        kinds = {v["kind"] for v in d[0]["vars"]}
        assert kinds == {"kernel", "bias"} and len(d[0]["layers"]) == 4
        assert all(l["scale_mean"] > 0 and l["grad_act_rms"] > 0 for l in d[0]["layers"])


# ---- study 1: auto-scale quantisation ----

def test_hidden_lr_exp():
    from hpt.train import CONFIG_KEYS, parse_args, run_id
    for D in (64, 256, 1024):
        assert get_tensor_rule("mup", "hidden", D, D, D, 64, hidden_lr_exp=1.0) == get_tensor_rule("mup", "hidden", D, D, D, 64)
        r = get_tensor_rule("mup", "hidden", D, D, D, 64, hidden_lr_exp=0.5)
        assert r.lr_mult == pytest.approx(math.sqrt(64 / D))
        for role, fi, fo in (("input", 16, D), ("output", D, 5)):   # only hidden layers change
            assert get_tensor_rule("mup", role, fi, fo, D, 64, hidden_lr_exp=0.5) == get_tensor_rule("mup", role, fi, fo, D, 64)
    assert get_tensor_rule("sp", "hidden", 256, 256, 256, 64, hidden_lr_exp=0.5) == get_tensor_rule("sp", "hidden", 256, 256, 256, 64)
    a = parse_args(["--arm", "mup", "--width", "64", "--eta0", "0.01"])
    cfg = {k: getattr(a, k) for k in CONFIG_KEYS}
    assert run_id(cfg) == run_id({k: v for k, v in cfg.items() if k != "hidden_lr_exp"})
    assert run_id({**cfg, "hidden_lr_exp": 0.5}) != run_id(cfg)


def test_auto_scale_variants():
    rng = np.random.default_rng(0)
    w = tf.constant(rng.normal(scale=0.05, size=(64, 32)).astype("float32"))
    auto = WeightQuantizer("fixed", 4, "auto")
    ref = auto(w).numpy()
    # auto_epoch right after a refresh reproduces auto; after the weights move, its scale stays frozen
    ep = WeightQuantizer("fixed", 4, "auto_epoch")
    ep.refresh(w)
    np.testing.assert_allclose(ep(w).numpy(), ref, atol=1e-7)
    s0 = ep.epoch_scale.numpy().copy()
    w2 = w * 3.0
    _ = ep(w2)
    np.testing.assert_array_equal(ep.epoch_scale.numpy(), s0)
    codes = ep.codes(w2).numpy()
    assert np.all(np.abs(codes) <= 7) and np.allclose(codes, np.round(codes))
    # auto_tensor: one power-of-two scale for the whole tensor
    t = WeightQuantizer("fixed", 4, "auto_tensor")
    out = t(w).numpy()
    assert t.q.scale.shape == (1, 1)
    sc = float(np.asarray(t.q.scale).ravel()[0])
    assert math.log2(sc) == pytest.approx(round(math.log2(sc)))
    assert len(np.unique(np.round(out / (sc / 8), 4))) <= 15
    # auto_float: per-channel scale, not restricted to powers of two
    f = WeightQuantizer("fixed", 4, "auto_float")
    f(w)
    s = np.asarray(f.q.scale).ravel()
    assert s.shape == (32,) and not np.allclose(np.log2(s), np.round(np.log2(s)))
    # STE gradient passes for all variants
    for q in (ep, t, f):
        v = tf.Variable(w)
        with tf.GradientTape() as tape:
            y = tf.reduce_sum(q(v) * 2.0)
        np.testing.assert_allclose(tape.gradient(y, v).numpy(), 2.0)


def test_auto_epoch_trains_and_refreshes(tmp_path):
    import json
    from hpt.train import main
    out = main(["--arm", "mup", "--width", "64", "--eta0", "0.01", "--precision", "fixed4",
                "--scale-mode", "auto_epoch", "--max-steps", "1200", "--threads", "0",
                "--out-dir", str(tmp_path), "--sweep", "e"])
    r = json.load(open(out))
    assert not r["diverged"] and r["history"]["val_loss"][-1] < r["init_val_loss"]


# ---- docs/derivations.md: rule table generated from the code ----

def test_derivations_rules_table_matches_code():
    import os, subprocess, sys
    r = subprocess.run([sys.executable, "-m", "analysis.rules_table", "--check"],
                       cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_bitnet_ablation_precisions():
    import math
    import numpy as np
    from hpt.bitnet import BitNetWeightQuantizer, expected_absmean
    from hpt.model import build_mlp
    m, info = build_mlp("mup", 64, precision="bitnet_tern_frozen", seed=0)
    assert len(m.dense_layers) == 4
    for l in m.dense_layers:
        kq = l.kernel_quantizer
        b = expected_absmean(l.rule.init_std, l.rule.dist)
        assert abs(kq.frozen_beta - min(max(round(b * 128), 1) / 128, 1 - 1 / 128)) < 1e-12
        w = l.kernel.numpy() * 3.0          # beta must not follow |W|
        q = BitNetWeightQuantizer("tern", 7, b)(w).numpy()
        a = np.abs(q)
        assert np.allclose(a[a > 1e-4], kq.frozen_beta, atol=1e-5) and (a <= 1e-4).any()
        assert l.input_quantizer is not None
    m2 = build_mlp("mup", 64, precision="bitnet_bin_noact", seed=0)[0]
    assert all(l.input_quantizer is None for l in m2.dense_layers)
    m3 = build_mlp("mup", 64, precision="bitnet_bin", seed=0)[0]
    assert all(l.kernel_quantizer.frozen_beta is None and l.input_quantizer is not None
               for l in m3.dense_layers)
    assert math.isclose(expected_absmean(1.0), math.sqrt(2 / math.pi))


# ---- study 6: hls4ml export / emulation ----

def test_hls_keys_keep_run_ids():
    from hpt.train import CONFIG_KEYS, parse_args, run_id
    a = parse_args(["--arm", "mup", "--width", "256", "--eta0", "0.01", "--precision", "fixed4"])
    cfg = {k: getattr(a, k) for k in CONFIG_KEYS}
    assert "save_model" not in CONFIG_KEYS             # output path, not part of the run
    legacy = {k: v for k, v in cfg.items() if k != "latent_scale"}
    assert run_id(cfg) == run_id(legacy)
    assert run_id({**cfg, "latent_scale": "unit"}) != run_id(cfg)


def test_latent_scale_unit_is_standard_qkeras():
    from qkeras import quantized_bits, quantized_relu
    from hpt.quant import act_quantizer, layer_quantizers
    w = tf.constant(np.random.default_rng(0).normal(0, 0.4, (64, 32)).astype(np.float32))
    for bits in (4, 8):
        kq, bq = layer_quantizers(f"fixed{bits}", "hidden", "latent", 0.05, latent_scale="unit")
        ref = quantized_bits(bits, 0, alpha=1)(w).numpy()
        np.testing.assert_array_equal(kq(w).numpy(), ref)
        np.testing.assert_array_equal(bq(w).numpy(), ref)
        h = tf.constant(np.random.default_rng(1).normal(0.3, 0.6, (256,)).astype(np.float32))
        np.testing.assert_array_equal(act_quantizer(f"fixed{bits}", latent_scale="unit")(h).numpy(),
                                      quantized_relu(bits, 0)(h).numpy())


def test_exact_grid():
    from hpt.hls_export import exact_grid
    # small values must not collapse to code 0 (regression: fixed<1,17> zeroed a readout)
    t, v = exact_grid([0.031005859375, 0.0, -0.031005859375], 16)
    assert t == "fixed<8,-4>" and v[0] == 0.031005859375
    # STE float noise is snapped away
    t, v = exact_grid([0.2265625 + 3e-8, -0.2265625], 16)
    assert t == "fixed<6,-1>" and v[0] == 0.2265625
    # non-dyadic (u-muP multiplier sqrt(2)/8 at fan_in 64) -> no exact type within the cap
    assert exact_grid(np.array([1, 2, 3]) * 2 ** -2.5, 12)[0] is None


def _toy_model(arm, width, precision, seed=0):
    from hpt.model import build_mlp
    m, _ = build_mlp(arm, width, 3, precision, "latent", 64, seed)
    return m


def test_hls_export_exact_and_emulator(tmp_path):
    """exact policy through hls4ml reproduces the Python model; the NumPy emulator equals
    hls4ml's compiled C++ under narrow policies; u-muP at fan_in 64 is flagged non-exact."""
    pytest.importorskip("hls4ml")
    from hpt.fixed_emu import emulate
    from hpt.hls_export import convert, effective_layers, hls_config, keras_twin, profile_ranges
    X = np.random.default_rng(0).normal(0, 1.5, (300, 16)).astype(np.float32)
    m = _toy_model("mup", 32, "fixed4")
    L = effective_layers(m)
    km = keras_twin(L)
    cfg, notes = hls_config(km, L, "exact")
    assert notes["nonexact_weights"] == []
    hm = convert(km, cfg, tmp_path / "exact")
    np.testing.assert_allclose(np.asarray(hm.predict(X)).reshape(-1, 5), m.predict(X, verbose=0), atol=1e-6)
    rng = profile_ranges(km, X)
    for pol in ("default16", "scan12", "auto"):
        cfg, _ = hls_config(km, L, pol, "fixed", rng)
        hm = convert(km, cfg, tmp_path / pol)
        h = np.asarray(hm.predict(X), np.float64).reshape(-1, 5)
        np.testing.assert_allclose(emulate(hm, X), h, rtol=0, atol=1e-6 * max(1, np.abs(h).max()))
    mu = _toy_model("umup", 64, "fixed4")
    Lu = effective_layers(mu)
    _, notes = hls_config(keras_twin(Lu), Lu, "exact")
    assert notes["nonexact_weights"] == ["dense_1.weight", "dense_2.weight"]


def test_fixed_emu_rounding_modes():
    from hpt.fixed_emu import _round_shift
    k = np.array([-7, -6, -5, -3, -2, -1, 1, 2, 3, 5, 6, 7], np.int64)       # / 4
    exp = {"TRN": np.floor(k / 4), "RND": np.floor(k / 4 + 0.5),
           "RND_CONV": np.round(k / 4), "TRN_ZERO": np.trunc(k / 4)}
    for mode, e in exp.items():
        np.testing.assert_array_equal(_round_shift(k, 2, mode), e.astype(np.int64), err_msg=mode)


def test_fixed_emu_c_kernel_matches_numpy():
    from hpt.fixed_emu import _round_shift, dense_round
    rng = np.random.default_rng(0)
    x = rng.integers(-2 ** 12, 2 ** 12, (40, 24))
    w = rng.integers(-2 ** 15, 2 ** 15, (24, 16))
    for mode in ("TRN", "RND", "RND_CONV", "TRN_ZERO", "RND_ZERO", "RND_MIN_INF", "RND_INF"):
        np.testing.assert_array_equal(dense_round(x, w, 7, mode),
                                      _round_shift(x[:, :, None] * w[None], 7, mode).sum(1), err_msg=mode)
