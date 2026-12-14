"""Reference outputs/gradients of the benchmark's PyTorch BitNet layers, for tests/test_bitnet.py.

Run in the fb-torch env:
    python tests/make_bitnet_ref.py [/path/to/fastml_large_benchmark]
Writes tests/data/bitnet_ref.npz (torch weights stored as TF kernels, i.e. transposed).
"""
import os
import sys

import numpy as np
import torch

BENCH = sys.argv[1] if len(sys.argv) > 1 else "/eos/home-d/dsloot/fastml_large_benchmark"
sys.path.insert(0, BENCH)
from bitnet_layers import BitLinear, BitLinear158b  # noqa: E402

torch.manual_seed(0)
rng = np.random.default_rng(0)
out = {}
x0 = torch.tensor(rng.normal(size=(64, 16)).astype(np.float32))
dims = [16, 64, 32, 32, 1]
for kind, cls in (("bin", BitLinear), ("tern", BitLinear158b)):
    for frac in (7, None):
        tag = f"{kind}_{'f7' if frac else 'float'}"
        layers = [cls(a, b, b=8, frac_bits=frac) for a, b in zip(dims[:-1], dims[1:])]
        x = x0.clone().requires_grad_(True)
        h = x
        for i, l in enumerate(layers):
            h = l(h)
            if i < len(layers) - 1:
                h = torch.relu(h)
        r = torch.tensor(rng.normal(size=h.shape).astype(np.float32))
        (h * r).sum().backward()
        out[f"{tag}_x"] = x0.numpy()
        out[f"{tag}_r"] = r.numpy()
        out[f"{tag}_y"] = h.detach().numpy()
        out[f"{tag}_dx"] = x.grad.numpy()
        for i, l in enumerate(layers):
            out[f"{tag}_k{i}"] = l.weight.detach().numpy().T
            out[f"{tag}_b{i}"] = l.bias.detach().numpy()
            out[f"{tag}_dk{i}"] = l.weight.grad.numpy().T
            out[f"{tag}_db{i}"] = l.bias.grad.numpy()
            out[f"{tag}_beta{i}"] = np.float32(l.beta.detach())
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "bitnet_ref.npz")
np.savez(path, **out)
print("wrote", path, f"torch {torch.__version__}")
