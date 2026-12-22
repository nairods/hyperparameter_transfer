"""Reference outputs/gradients of the benchmark's PyTorch BitNet layers, for tests/test_bitnet.py.

Run in the fb-torch env:
    python tests/make_bitnet_ref.py [/path/to/fastml_large_benchmark]
Writes tests/data/bitnet_ref.npz (torch weights stored as TF kernels, i.e. transposed).

For each of the four variants (binary BitLinear / ternary BitLinear158b, with Q1.7-rounded or float
beta) a 16-64-32-32-1 ReLU MLP is built with PyTorch's default init. One batch of 64 random inputs
x is pushed through it and sum(y * r) is back-propagated for a random r. Stored per variant <tag>:
    <tag>_x, <tag>_r, <tag>_y, <tag>_dx      input, projection, output, input gradient
    <tag>_k{i}, <tag>_b{i}                   layer i kernel (fan_in x fan_out) and bias
    <tag>_dk{i}, <tag>_db{i}, <tag>_beta{i}  their gradients and the layer's weight scale beta
The file is committed, so the TF tests do not need PyTorch.
"""
import os
import sys

import numpy as np
import torch

# location of the benchmark repository that provides bitnet_layers.py
BENCH = sys.argv[1] if len(sys.argv) > 1 else "/eos/home-d/dsloot/fastml_large_benchmark"
sys.path.insert(0, BENCH)
from bitnet_layers import BitLinear, BitLinear158b  # noqa: E402

torch.manual_seed(0)
rng = np.random.default_rng(0)
out = {}
x0 = torch.tensor(rng.normal(size=(64, 16)).astype(np.float32))
dims = [16, 64, 32, 32, 1]
for kind, layer_class in (("bin", BitLinear), ("tern", BitLinear158b)):
    for frac_bits in (7, None):                 # 7: beta/bias rounded to Q1.7; None: float
        tag = f"{kind}_{'f7' if frac_bits else 'float'}"
        layers = [layer_class(fan_in, fan_out, b=8, frac_bits=frac_bits)
                  for fan_in, fan_out in zip(dims[:-1], dims[1:])]
        x = x0.clone().requires_grad_(True)
        hidden = x
        for i, layer in enumerate(layers):
            hidden = layer(hidden)
            if i < len(layers) - 1:             # ReLU after every layer except the output
                hidden = torch.relu(hidden)
        r = torch.tensor(rng.normal(size=hidden.shape).astype(np.float32))
        (hidden * r).sum().backward()
        out[f"{tag}_x"] = x0.numpy()
        out[f"{tag}_r"] = r.numpy()
        out[f"{tag}_y"] = hidden.detach().numpy()
        out[f"{tag}_dx"] = x.grad.numpy()
        for i, layer in enumerate(layers):
            # torch Linear weight is (fan_out, fan_in); the TF kernel is its transpose
            out[f"{tag}_k{i}"] = layer.weight.detach().numpy().T
            out[f"{tag}_b{i}"] = layer.bias.detach().numpy()
            out[f"{tag}_dk{i}"] = layer.weight.grad.numpy().T
            out[f"{tag}_db{i}"] = layer.bias.grad.numpy()
            out[f"{tag}_beta{i}"] = np.float32(layer.beta.detach())
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "bitnet_ref.npz")
np.savez(path, **out)
print("wrote", path, f"torch {torch.__version__}")
