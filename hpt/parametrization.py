"""Per-tensor rules (init std, forward multiplier, Adam LR multiplier) for SP / muP / u-muP.

Effective layer:  y = multiplier * (x @ Q(W)) + b,   W ~ N(0, init_std^2),   Adam LR = eta0 * lr_mult.

This module is pure Python (no TensorFlow): it only decides the numbers. ``hpt.model`` turns each
rule into a ``ScaledQDense`` layer, and ``hpt.train`` puts every variable into an Adam instance with
LR ``eta0 * lr_mult``. The derivation of every exponent is in docs/derivations.md, sections 2-3.

Main entry points:
    get_tensor_rule(arm, role, fan_in, fan_out, width, d_base)  -> TensorRule for one dense layer
    layer_shapes / tapered_shapes / scaled_hidden_dims           -> (role, fan_in, fan_out) lists

Example:
    >>> get_tensor_rule("mup", "hidden", 256, 256, 256).lr_mult    # d_base / fan_in = 64 / 256
    0.25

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
RELU_GAIN = math.sqrt(2.0)   # He gain: E[relu(z)^2] = E[z^2] / 2 for symmetric z


@dataclass(frozen=True)
class TensorRule:
    """Scaling rule of one dense layer (the "abc" of Tensor Programs V, plus init details).

    Only the products multiplier * init_std (init scale) and multiplier * lr_mult (update scale)
    affect the FP32 training trajectory under Adam; how they are split matters for quantisers,
    which see the stored kernel.
    """
    init_std: float        # std of the stored (latent) kernel
    multiplier: float      # constant forward multiplier applied after the matmul
    lr_mult: float         # kernel Adam LR = eta0 * lr_mult
    bias_lr_mult: float    # bias Adam LR = eta0 * bias_lr_mult
    dist: str = "normal"   # kernel init distribution with std init_std: "normal" or "uniform"
    bias_init_std: float = 0.0   # bias init std (same distribution as the kernel); 0 -> zeros

    def as_dict(self):
        """Plain dict of the fields (stored in each run's result JSON under "layers")."""
        return asdict(self)


def get_tensor_rule(arm, role, fan_in, fan_out, width, d_base=64,
                    umup_input_lr="const", readout_zero_init=False, mup_readout="base",
                    hidden_lr_exp=1.0):
    """Return the TensorRule for one dense layer.

    arm: one of ARMS. role: "input", "hidden" or "output". fan_in / fan_out: the layer's own sizes.
    width: the network width D that enters the SP-sqrtD global LR factor (for a tapered net, the
        layer's own width). d_base: base width at which mup / sp_sqrtD coincide with sp.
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
        shared_kwargs = dict(umup_input_lr=umup_input_lr, readout_zero_init=readout_zero_init,
                             mup_readout=mup_readout, hidden_lr_exp=hidden_lr_exp)
        mup_rule = get_tensor_rule("mup", role, fan_in, fan_out, width, d_base, **shared_kwargs)
        if arm == "mup_u":
            source_rule, theta = mup_rule, mup_rule.init_std        # stored std -> 1
        else:
            source_rule = get_tensor_rule("umup", role, fan_in, fan_out, width, d_base, **shared_kwargs)
            # stored std -> muP's
            theta = source_rule.init_std / mup_rule.init_std if mup_rule.init_std > 0 else 0.0
        if theta == 0.0:                               # zero-initialised readout: nothing to shift
            return source_rule
        # (std, multiplier, LR) -> (std / theta, multiplier * theta, LR / theta): W_eff and dW_eff unchanged
        return TensorRule(source_rule.init_std / theta, source_rule.multiplier * theta,
                          source_rule.lr_mult / theta, source_rule.bias_lr_mult)
    if arm in STD_ARMS:
        # framework defaults: init_std is the std of the uniform distribution U(+-a), i.e. a / sqrt(3)
        if arm == "std_lecun":
            return TensorRule(1.0 / math.sqrt(fan_in), 1.0, 1.0, 1.0, dist="uniform")
        if arm == "std_glorot":
            return TensorRule(math.sqrt(2.0 / (fan_in + fan_out)), 1.0, 1.0, 1.0, dist="uniform")
        torch_std = 1.0 / math.sqrt(3.0 * fan_in)          # U(+-1/sqrt(fan_in))
        return TensorRule(torch_std, 1.0, 1.0, 1.0, dist="uniform", bias_init_std=torch_std)

    # the input layer sees the raw (standardised) features, every other layer a ReLU output
    gain = 1.0 if role == "input" else RELU_GAIN

    if arm in ("sp", "sp_sqrtD"):
        # He init for hidden layers, LeCun (no gain) for input and readout
        std = (gain if role == "hidden" else 1.0) / math.sqrt(fan_in)
        lr = 1.0 if arm == "sp" else math.sqrt(d_base / width)
        return TensorRule(std, 1.0, lr, lr)

    if arm == "mup":
        if role == "input":
            return TensorRule(1.0 / math.sqrt(fan_in), 1.0, 1.0, 1.0)
        if role == "hidden":
            # Adam updates add coherently over fan_in terms (dz ~ lr * fan_in), so the LR ~ 1/fan_in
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

    # umup: unit-variance storage; the width dependence lives in the multiplier (and hidden LR)
    if role == "input":
        lr = 1.0 if umup_input_lr == "const" else 1.0 / math.sqrt(fan_out)
        return TensorRule(1.0, 1.0 / math.sqrt(fan_in), lr, 1.0)
    if role == "hidden":
        # multiplier D^-1/2 times LR D^-1/2 times coherent sum over D terms -> dz = Theta(1)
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
    return [(role, fan_in, fan_out) for role, fan_in, fan_out in zip(roles, dims[:-1], dims[1:])]


def scaled_hidden_dims(base_dims, width):
    """Scale a base architecture (e.g. "64,32,32") so that its first hidden layer has `width` units.

    base_dims: comma-separated string or sequence of ints. Returns a list of ints (each >= 1),
    e.g. scaled_hidden_dims("64,32,32", 256) == [256, 128, 128].
    """
    base_widths = ([int(x) for x in str(base_dims).split(",")] if isinstance(base_dims, str)
                   else list(base_dims))
    width_mult = width / base_widths[0]
    return [max(1, int(round(h * width_mult))) for h in base_widths]
