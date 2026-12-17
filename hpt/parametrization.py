"""Per-tensor rules (init std, forward multiplier, Adam LR multiplier) for SP / muP / u-muP.

Effective layer:  y = multiplier * (x @ Q(W)) + b,   W ~ N(0, init_std^2),   Adam LR = eta0 * lr_mult.

Roles: "input" (16 -> D, fan_in fixed), "hidden" (D -> D), "output" (D -> 5, fan_out fixed).
ReLU gain sqrt(2) is applied to layers whose input is a ReLU output (hidden, output) so that
pre-activations are ~unit RMS at init in every arm.

Arms
----
sp        standard parametrisation, global LR eta0 (He/LeCun init).
sp_sqrtD  SP with global LR eta0 * sqrt(d_base / D)  (the eta ~ 1/sqrt(D) hypothesis).
mup       muP (Tensor Programs V, Adam), written so that mup == sp exactly at D == d_base:
            hidden LR eta0 * d_base/fan_in, readout multiplier d_base/fan_in (mup-package MuReadout style).
umup      u-muP (Blake et al. 2024, Table 2): unit-variance weights, width-dependent scale in the
            forward multiplier; hidden LR eta0 / sqrt(fan_in), output multiplier 1/fan_in.
mup_u     muP training dynamics stored at unit scale: every muP tensor shifted by the abc-symmetry
            A <- A*theta, B <- B/theta, C <- C/theta with theta = B_muP (identical to mup in FP32;
            only what a quantiser sees changes).
umup_m    u-muP training dynamics stored like muP (theta = B_umup / B_muP): identical to umup in FP32.

"Standard" framework-default arms (global LR, no multipliers; SP in scaling terms, with each
framework's own constants -- the models of the fastml benchmarking study):
std_lecun   Keras/QKeras lecun_uniform: U(+-sqrt(3/fan_in)), zero bias.
std_glorot  Keras/HGQ glorot_uniform: U(+-sqrt(6/(fan_in+fan_out))), zero bias. The input layer's
            std shrinks with width (16 -> D), unlike SP.
std_torch   PyTorch nn.Linear default: kernel and bias U(+-1/sqrt(fan_in)).
"""
import math
from dataclasses import dataclass, asdict

STD_ARMS = ("std_lecun", "std_glorot", "std_torch")
ARMS = ("sp", "sp_sqrtD", "mup", "umup", "mup_u", "umup_m") + STD_ARMS
ROLES = ("input", "hidden", "output")
RELU_GAIN = math.sqrt(2.0)


@dataclass(frozen=True)
class TensorRule:
    init_std: float        # std of the stored (latent) kernel
    multiplier: float      # constant forward multiplier applied after the matmul
    lr_mult: float         # kernel Adam LR = eta0 * lr_mult
    bias_lr_mult: float    # bias Adam LR = eta0 * bias_lr_mult
    dist: str = "normal"   # kernel init distribution with std init_std: "normal" or "uniform"
    bias_init_std: float = 0.0   # bias init std (same distribution as the kernel); 0 -> zeros

    def as_dict(self):
        return asdict(self)


def get_tensor_rule(arm, role, fan_in, fan_out, width, d_base=64,
                    umup_input_lr="const", readout_zero_init=False, mup_readout="base",
                    hidden_lr_exp=1.0):
    """Return the TensorRule for one dense layer.

    umup_input_lr: "const" (muP / muS style, default) or "fan_out" (u-muP paper's eta/sqrt(fan_out)).
    readout_zero_init: zero-initialise the output kernel (TP-V recommendation) in mup / umup.
    mup_readout: "base" (default, muP-correct readout std 1/sqrt(d_base)) or "legacy" (v1: 1/sqrt(D)).
    hidden_lr_exp: muP hidden-layer LR multiplier (d_base/fan_in)**hidden_lr_exp; 1.0 is muP, 0.5 keeps
        the update relative to the weight scale (1/sqrt(fan_in)) width-independent, the candidate rule
        for auto-scaled quantisers whose grid step follows |W|. Affects mup (and mup_u) only.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; choose from {ARMS}")
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}")
    if arm in ("mup_u", "umup_m"):
        # exact abc-symmetry of an existing arm (Tensor Programs V, J.2.1): same Adam dynamics,
        # different stored scale. Biases are unaffected.
        kw = dict(umup_input_lr=umup_input_lr, readout_zero_init=readout_zero_init,
                  mup_readout=mup_readout, hidden_lr_exp=hidden_lr_exp)
        m = get_tensor_rule("mup", role, fan_in, fan_out, width, d_base, **kw)
        if arm == "mup_u":
            src, theta = m, m.init_std                 # stored std -> 1
        else:
            src = get_tensor_rule("umup", role, fan_in, fan_out, width, d_base, **kw)
            theta = src.init_std / m.init_std if m.init_std > 0 else 0.0   # stored std -> muP's
        if theta == 0.0:                               # zero-initialised readout: nothing to shift
            return src
        return TensorRule(src.init_std / theta, src.multiplier * theta, src.lr_mult / theta,
                          src.bias_lr_mult)
    if arm in STD_ARMS:
        if arm == "std_lecun":
            return TensorRule(1.0 / math.sqrt(fan_in), 1.0, 1.0, 1.0, dist="uniform")
        if arm == "std_glorot":
            return TensorRule(math.sqrt(2.0 / (fan_in + fan_out)), 1.0, 1.0, 1.0, dist="uniform")
        s = 1.0 / math.sqrt(3.0 * fan_in)          # U(+-1/sqrt(fan_in))
        return TensorRule(s, 1.0, 1.0, 1.0, dist="uniform", bias_init_std=s)

    gain = 1.0 if role == "input" else RELU_GAIN

    if arm in ("sp", "sp_sqrtD"):
        std = (gain if role == "hidden" else 1.0) / math.sqrt(fan_in)
        lr = 1.0 if arm == "sp" else math.sqrt(d_base / width)
        return TensorRule(std, 1.0, lr, lr)

    if arm == "mup":
        if role == "input":
            return TensorRule(1.0 / math.sqrt(fan_in), 1.0, 1.0, 1.0)
        if role == "hidden":
            return TensorRule(gain / math.sqrt(fan_in), 1.0, (d_base / fan_in) ** hidden_lr_exp, 1.0)
        # readout: multiplier d_base/D and a width-independent stored std 1/sqrt(d_base), so the
        # effective readout weights scale as 1/D (muP). "legacy" (v1 results) used std 1/sqrt(D),
        # i.e. effective weights ~ D^(-3/2).
        if readout_zero_init:
            std = 0.0
        elif mup_readout == "legacy":
            std = 1.0 / math.sqrt(fan_in)
        else:
            std = 1.0 / math.sqrt(d_base)
        return TensorRule(std, d_base / fan_in, 1.0, 1.0)

    # umup
    if role == "input":
        lr = 1.0 if umup_input_lr == "const" else 1.0 / math.sqrt(fan_out)
        return TensorRule(1.0, 1.0 / math.sqrt(fan_in), lr, 1.0)
    if role == "hidden":
        return TensorRule(1.0, gain / math.sqrt(fan_in), 1.0 / math.sqrt(fan_in), 1.0)
    return TensorRule(0.0 if readout_zero_init else 1.0, 1.0 / fan_in, 1.0, 1.0)


def layer_shapes(width, depth=3, n_in=16, n_out=5):
    """[(role, fan_in, fan_out), ...] for an MLP with `depth` hidden layers of size `width`."""
    shapes = [("input", n_in, width)]
    shapes += [("hidden", width, width)] * (depth - 1)
    shapes.append(("output", width, n_out))
    return shapes


def tapered_shapes(hidden_dims, n_in=16, n_out=5):
    """[(role, fan_in, fan_out), ...] for an MLP with explicit hidden sizes, e.g. [64, 32, 32]."""
    dims = [n_in, *hidden_dims, n_out]
    roles = ["input"] + ["hidden"] * (len(hidden_dims) - 1) + ["output"]
    return [(r, a, b) for r, a, b in zip(roles, dims[:-1], dims[1:])]


def scaled_hidden_dims(base_dims, width):
    """Scale a base architecture (e.g. "64,32,32") so that its first hidden layer has `width` units."""
    base = [int(x) for x in str(base_dims).split(",")] if isinstance(base_dims, str) else list(base_dims)
    m = width / base[0]
    return [max(1, int(round(h * m))) for h in base]
