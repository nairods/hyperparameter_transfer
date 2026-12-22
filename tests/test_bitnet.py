"""The TF BitNet port (hpt/bitnet.py) reproduces the benchmark's PyTorch BitLinear / BitLinear158b:
forward output, STE gradients and the (Q1.7-rounded) beta scales of a 16-64-32-32-1 model.
Reference data: tests/make_bitnet_ref.py (fb-torch env).

The reference file tests/data/bitnet_ref.npz is committed, so these tests need only TensorFlow.
Regenerate it (see make_bitnet_ref.py) only if the PyTorch reference layers change.

Run: python -m pytest -q tests/test_bitnet.py   (from the repository root)
"""
import os

import numpy as np
import pytest
import tensorflow as tf

from hpt.model import build_mlp

REF = os.path.join(os.path.dirname(__file__), "data", "bitnet_ref.npz")
# reference tag in bitnet_ref.npz -> hpt precision name. bin = BitLinear (binary weights),
# tern = BitLinear158b (ternary, "1.58 bit"); f7 = beta / bias rounded to Q1.7, float = unrounded.
PREC = {"bin_f7": "bitnet_bin", "tern_f7": "bitnet_tern",
        "bin_float": "bitnet_bin_float", "tern_float": "bitnet_tern_float"}


@pytest.mark.parametrize("tag", list(PREC))
def test_bitnet_matches_torch(tag):
    """Load the PyTorch weights into the TF model, then compare output, input / weight / bias
    gradients of sum(y * r) for a fixed random r, and each layer's beta scale."""
    ref = np.load(REF)
    # std_torch arm: PyTorch-default init and no parametrisation multipliers, like the reference
    model, info = build_mlp("std_torch", 64, hidden_dims="64,32,32", n_out=1, precision=PREC[tag])
    assert [layer_info["fan_out"] for layer_info in info] == [64, 32, 32, 1]
    for i, layer in enumerate(model.dense_layers):
        layer.kernel.assign(ref[f"{tag}_k{i}"])
        layer.bias.assign(ref[f"{tag}_b{i}"])
    x = tf.constant(ref[f"{tag}_x"])
    with tf.GradientTape() as tape:
        tape.watch(x)
        y = model(x)
        loss = tf.reduce_sum(y * ref[f"{tag}_r"])   # random projection: tests the full backward pass
    kernels = [layer.kernel for layer in model.dense_layers]
    biases = [layer.bias for layer in model.dense_layers]
    grads = tape.gradient(loss, [x] + kernels + biases)   # [dx, dk0..dk3, db0..db3]
    np.testing.assert_allclose(y.numpy(), ref[f"{tag}_y"], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(grads[0].numpy(), ref[f"{tag}_dx"], rtol=1e-4, atol=1e-5)
    for i, layer in enumerate(model.dense_layers):
        beta = float(layer.kernel_quantizer._beta(layer.kernel))
        assert beta == pytest.approx(float(ref[f"{tag}_beta{i}"]), rel=1e-6)
        np.testing.assert_allclose(grads[1 + i].numpy(), ref[f"{tag}_dk{i}"], rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(grads[1 + len(kernels) + i].numpy(), ref[f"{tag}_db{i}"], rtol=1e-4, atol=1e-5)


def test_bitnet_codes():
    """kernel_codes() returns the integer weight levels: {-1, 0, 1} (ternary) or {-1, 1} (binary)."""
    model, _ = build_mlp("sp", 128, precision="bitnet_tern")
    for layer in model.dense_layers:
        codes = layer.kernel_codes().numpy()
        assert set(np.unique(codes)) <= {-1.0, 0.0, 1.0}
    model, _ = build_mlp("mup", 128, precision="bitnet_bin")
    assert set(np.unique(model.dense_layers[1].kernel_codes().numpy())) <= {-1.0, 1.0}


def test_existing_precisions_get_no_input_quantizer():
    """Only BitNet precisions quantise layer inputs; fp32 / QKeras precisions must be unaffected."""
    for precision in ("fp32", "fixed8", "ternary"):
        model, _ = build_mlp("sp", 64, precision=precision)
        assert all(layer.input_quantizer is None for layer in model.dense_layers)
