"""The TF BitNet port (hpt/bitnet.py) reproduces the benchmark's PyTorch BitLinear / BitLinear158b:
forward output, STE gradients and the (Q1.7-rounded) beta scales of a 16-64-32-32-1 model.
Reference data: tests/make_bitnet_ref.py (fb-torch env)."""
import os

import numpy as np
import pytest
import tensorflow as tf

from hpt.model import build_mlp

REF = os.path.join(os.path.dirname(__file__), "data", "bitnet_ref.npz")
PREC = {"bin_f7": "bitnet_bin", "tern_f7": "bitnet_tern",
        "bin_float": "bitnet_bin_float", "tern_float": "bitnet_tern_float"}


@pytest.mark.parametrize("tag", list(PREC))
def test_bitnet_matches_torch(tag):
    ref = np.load(REF)
    model, info = build_mlp("std_torch", 64, hidden_dims="64,32,32", n_out=1, precision=PREC[tag])
    assert [i["fan_out"] for i in info] == [64, 32, 32, 1]
    for i, l in enumerate(model.dense_layers):
        l.kernel.assign(ref[f"{tag}_k{i}"])
        l.bias.assign(ref[f"{tag}_b{i}"])
    x = tf.constant(ref[f"{tag}_x"])
    with tf.GradientTape() as tape:
        tape.watch(x)
        y = model(x)
        loss = tf.reduce_sum(y * ref[f"{tag}_r"])
    ks = [l.kernel for l in model.dense_layers]
    bs = [l.bias for l in model.dense_layers]
    g = tape.gradient(loss, [x] + ks + bs)
    np.testing.assert_allclose(y.numpy(), ref[f"{tag}_y"], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(g[0].numpy(), ref[f"{tag}_dx"], rtol=1e-4, atol=1e-5)
    for i, l in enumerate(model.dense_layers):
        beta = float(l.kernel_quantizer._beta(l.kernel))
        assert beta == pytest.approx(float(ref[f"{tag}_beta{i}"]), rel=1e-6)
        np.testing.assert_allclose(g[1 + i].numpy(), ref[f"{tag}_dk{i}"], rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(g[1 + len(ks) + i].numpy(), ref[f"{tag}_db{i}"], rtol=1e-4, atol=1e-5)


def test_bitnet_codes():
    model, _ = build_mlp("sp", 128, precision="bitnet_tern")
    for l in model.dense_layers:
        c = l.kernel_codes().numpy()
        assert set(np.unique(c)) <= {-1.0, 0.0, 1.0}
    model, _ = build_mlp("mup", 128, precision="bitnet_bin")
    assert set(np.unique(model.dense_layers[1].kernel_codes().numpy())) <= {-1.0, 1.0}


def test_existing_precisions_get_no_input_quantizer():
    for p in ("fp32", "fixed8", "ternary"):
        model, _ = build_mlp("sp", 64, precision=p)
        assert all(l.input_quantizer is None for l in model.dense_layers)
