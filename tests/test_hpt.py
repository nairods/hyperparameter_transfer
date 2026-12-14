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
