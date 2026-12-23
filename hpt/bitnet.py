"""TF port of the BitNet layers of the fastml benchmarking study (bitnet_layers.py, PyTorch).

BitLinear (precision "bitnet_bin"):     W_q = sign(W - mean W) * beta,            beta = mean|W|
BitLinear158b (precision "bitnet_tern"): W_q = clip(round(W / beta), -1, 1) * beta, beta = mean|W|
Every layer's *input* is quantised per sample (absmax, b bits): x_q = round(x*g).clip / g with
g = Q_b / max|x|, Q_b = 2^(b-1) - 1. With frac_bits set (benchmark: 7), beta and the bias are
rounded to the Q1.frac_bits grid ("fixed" beta_quant, the benchmark default); the rounded beta is
kept at >= one step 2^-frac_bits (hpt guard: a mean|W| below half a step would round to 0). All
roles (input, hidden, output) are BitLinear, as in the benchmark's DenseMLP. Straight-through
estimators everywhere (identity gradient, as `w + (q(w) - w).detach()` in torch).

In hpt the layer is y = multiplier * (Q_in(x) @ Q_w(W)) + Q_b(b), so muP/u-muP multipliers and LR
rules apply unchanged. Note: beta = mean|W| follows the stored scale, so there is no frozen grid
for the weights; only beta's Q1.7 rounding (step 2^-7) is width-sensitive.

Ablation precisions (why do SP / std transfer better than muP in BitNet?):
  bitnet_*_noact   no per-sample absmax input quantiser (layer inputs in float)
  bitnet_*_frozen  beta frozen at its expected init value E|W| (sigma*sqrt(2/pi) normal,
                   sigma*sqrt(3)/2 uniform), Q1.7-rounded: the codes keep thresholds at fixed latent
                   positions, as a QKeras-style frozen grid, instead of following |W|. Binary codes
                   sign(W - mean W) never depend on beta, so there only the output scale is frozen.

Entry points (called through hpt.quant, which dispatches on is_bitnet(precision)):
    layer_quantizers(precision, rule) -> (BitNetWeightQuantizer, FixedPointQ or None)
    input_quantizer(precision)        -> BitNetInputQuantizer or None
tests/test_bitnet.py checks the port against reference outputs of the PyTorch layers.
"""
import math

import tensorflow as tf

EPS = 1e-8   # guards divisions by mean|W| and max|x| (all-zero tensors), as in the PyTorch code


def _ste(x, q):
    """Straight-through estimator: the forward value is q, the gradient w.r.t. x is the identity."""
    return x + tf.stop_gradient(q - x)


class FixedPointQ:
    """Q1.f fixed point as BitLinear.quantize_fixed: round to 2^-f, clamp to [-1, 1 - 2^-f]."""

    def __init__(self, frac_bits):
        self.frac_bits = int(frac_bits)
        self.s = 2.0 ** -self.frac_bits                    # step (LSB)
        self.max_val = (2 ** self.frac_bits - 1) * self.s  # largest code, 1 - 2^-f

    def quantize(self, x):
        """Rounded value without gradient handling (lower clip -max_val - s = -1)."""
        return tf.clip_by_value(tf.round(x / self.s) * self.s, -self.max_val - self.s, self.max_val)

    def __call__(self, x):
        return _ste(x, self.quantize(x))

    def describe(self):
        return {"kind": "q1_fixed", "frac_bits": self.frac_bits, "s": self.s}


class BitNetWeightQuantizer:
    """Binary ("bin") or ternary ("tern") BitNet kernel quantiser with a per-tensor scale beta.

    Args:
        kind: "bin" (BitLinear) or "tern" (BitLinear158b).
        frac_bits: beta is rounded to Q1.frac_bits; None keeps beta in float.
        frozen_beta: if given, beta is this constant (rounded to Q1.frac_bits, at least one step)
            instead of mean|W| recomputed at every forward pass (the *_frozen ablation).
    """

    def __init__(self, kind, frac_bits=7, frozen_beta=None):
        if kind not in ("bin", "tern"):
            raise ValueError(kind)
        self.kind = kind
        self.beta_q = FixedPointQ(frac_bits) if frac_bits is not None else None
        self.s = None          # no fixed grid (beta follows the weights)
        self.frozen_beta = None
        if frozen_beta is not None:
            beta_value = float(frozen_beta)
            if self.beta_q is not None:   # Q1.f, at least one step
                beta_value = min(max(round(beta_value / self.beta_q.s), 1) * self.beta_q.s,
                                 self.beta_q.max_val)
            self.frozen_beta = beta_value

    def _beta(self, w):
        """Scale of the codes: the frozen constant, or mean|W| (Q1.f-rounded if frac_bits is set).

        The Q1.f-rounded beta is at least one step (as the frozen beta): mean|W| < 2^-(f+1) would
        otherwise round to 0 and the ternary codes round(W / beta) would divide by zero. This
        floor leaves every beta that rounds to >= one step unchanged.
        Also used by hpt.diagnostics and tests/test_bitnet.py (hence a stable name)."""
        if self.frozen_beta is not None:
            return tf.constant(self.frozen_beta, w.dtype)
        beta = tf.maximum(tf.reduce_mean(tf.abs(w)), EPS)
        if self.beta_q is None:
            return beta
        return tf.maximum(self.beta_q.quantize(beta), self.beta_q.s)

    def _codes(self, w):
        """(codes in {-1, 1} or {-1, 0, 1}, beta). Binary codes compare with the tensor mean."""
        beta = self._beta(w)
        if self.kind == "bin":
            return tf.sign(w - tf.reduce_mean(w)), beta
        return tf.clip_by_value(tf.round(w / beta), -1.0, 1.0), beta

    def __call__(self, w):
        codes, beta = self._codes(w)
        return _ste(w, codes * beta)

    def codes(self, w):
        """Discrete codes of the kernel (for transition rates)."""
        return self._codes(w)[0]

    def describe(self):
        return {"kind": f"bitnet_{self.kind}", "frozen_beta": self.frozen_beta,
                "beta_frac_bits": None if self.beta_q is None else self.beta_q.frac_bits}


class BitNetInputQuantizer:
    """Per-sample absmax activation quantiser (BitLinear.quantize_activations).

    Each row x of the layer input (shape (batch, fan_in)) is scaled by gamma = Q_b / max|x| so its
    largest entry maps to Q_b, rounded to b-bit integers and scaled back.
    """

    def __init__(self, bits=8):
        self.bits = bits
        self.Q_b = 2.0 ** (bits - 1) - 1.0   # 127 for 8 bits
        self.s = None

    def __call__(self, x):
        gamma = self.Q_b / tf.maximum(tf.reduce_max(tf.abs(x), axis=-1, keepdims=True), EPS)
        x_quantized = tf.clip_by_value(tf.round(x * gamma), -(self.Q_b + 1), self.Q_b) / gamma
        return _ste(x, x_quantized)

    def describe(self):
        return {"kind": "absmax_per_sample", "bits": self.bits}


# precision name -> (weight kind, activation bits, frac bits); the benchmark used b=8, frac_bits=7
PRECISIONS = {
    "bitnet_bin": ("bin", 8, 7),
    "bitnet_tern": ("tern", 8, 7),
    "bitnet_bin_float": ("bin", 8, None),     # float beta/bias (frac_bits=None)
    "bitnet_tern_float": ("tern", 8, None),
    "bitnet_bin_noact": ("bin", None, 7),     # ablation: no input quantiser
    "bitnet_tern_noact": ("tern", None, 7),
    "bitnet_bin_frozen": ("bin", 8, 7),       # ablation: beta frozen at E|W| at init
    "bitnet_tern_frozen": ("tern", 8, 7),
}


def is_bitnet(precision):
    """True if `precision` is one of the BitNet precisions above."""
    return precision in PRECISIONS


def expected_absmean(init_std, dist="normal"):
    """E|W| for W ~ N(0, init_std^2) (sqrt(2/pi) * std) or uniform with that std (sqrt(3)/2 * std)."""
    return init_std * (math.sqrt(3.0) / 2.0 if dist == "uniform" else math.sqrt(2.0 / math.pi))


def layer_quantizers(precision, rule=None):
    """(kernel quantiser, bias quantiser or None) of one BitNet layer.

    rule: the layer's TensorRule; required for *_frozen (beta frozen at E|W| of the init)."""
    kind, _, frac_bits = PRECISIONS[precision]
    frozen_beta = None
    if precision.endswith("_frozen"):
        if rule is None:
            raise ValueError("bitnet *_frozen needs the layer's TensorRule")
        frozen_beta = expected_absmean(rule.init_std, rule.dist)
    return (BitNetWeightQuantizer(kind, frac_bits, frozen_beta),
            (FixedPointQ(frac_bits) if frac_bits is not None else None))


def input_quantizer(precision):
    """Per-sample absmax input quantiser of a BitNet precision; None for the *_noact ablation."""
    bits = PRECISIONS[precision][1]
    return BitNetInputQuantizer(bits) if bits is not None else None
