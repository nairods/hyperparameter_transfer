"""Precision configurations built from QKeras quantisers.

A weight quantiser is applied to the *stored* (latent) parameter as   W_q = s * Q(W / s),
where Q is a unit-format QKeras quantiser (STE gradients) and s is a fixed power of two.

scale_mode
  "latent": s is the MSE-optimal power of two for N(0, sigma_ref^2), where sigma_ref is the init std
            of the stored kernel at the *base* width. The grid is then frozen across widths, like a
            fixed hardware format (e.g. ap_fixed<b, i>).  Under SP / muP the latent std shrinks like
            1/sqrt(D) so the grid becomes relatively coarse; under u-muP the latent std is 1 at every
            width so the grid is matched.
  "auto":   QKeras data-dependent scales (alpha="auto_po2" per channel for fixed point,
            alpha="auto" for ternary / binary), s = 1.  Approximately scale invariant (control).
  "auto_float" / "auto_tensor" / "auto_epoch": side-study variants of "auto" (see WeightQuantizer).

Precisions: "fp32" (no quantisers), "fixedB" (B-bit weights and activations, biases >= 8 bits),
"ternary" / "binary" (hidden kernels only; edge layers and activations 8-bit), and the BitNet
precisions of hpt.bitnet (dispatched from here, so callers only need this module).

Main entry points used by hpt.model:
    layer_quantizers(precision, role, scale_mode, sigma_ref, ...) -> (kernel_q, bias_q)
    act_quantizer(precision, ...)                                    -> ActQuantizer or None
    input_quantizer(precision)                                       -> BitNet input quantiser or None
See docs/derivations.md section 4 for the formulas.
"""
import functools
import math

import numpy as np
import tensorflow as tf
from qkeras import binary, quantized_bits, quantized_relu, ternary

from .bitnet import input_quantizer as bitnet_input_quantizer
from .bitnet import is_bitnet
from .bitnet import layer_quantizers as bitnet_layer_quantizers

PRECISIONS = ("fp32", "fixed8", "fixed6", "fixed4", "fixed3", "fixed2", "ternary", "binary")
SCALE_MODES = ("latent", "auto")
EXTREME_EDGE_BITS = 8   # first/last layer + activations for ternary / binary networks
ACT_BITS_FOR_EXTREME = 8
MIN_BIAS_BITS = 8


def _fixed_point_bits(precision):
    """Bit width of a "fixedB" precision (e.g. "fixed4" -> 4); None for other precisions."""
    return int(precision[len("fixed"):]) if precision.startswith("fixed") else None


def make_unit_quantizer(kind, bits=None, auto=False):
    """Unit-format QKeras quantiser. kind in {"fixed", "ternary", "binary", "relu"}.
    auto: False, True (power-of-two auto scale) or "float" (fixed point: float auto scale)."""
    if kind == "fixed":
        # quantized_bits(b, 0): b-bit signed, 0 integer bits -> range [-1, 1), step 2^(1-b)
        return quantized_bits(bits, 0, alpha=("auto" if auto == "float" else "auto_po2") if auto else 1)
    if kind == "ternary":
        return ternary(alpha="auto" if auto else 1)
    if kind == "binary":
        return binary(alpha="auto" if auto else 1)
    if kind == "relu":
        return quantized_relu(bits, 0)
    raise ValueError(kind)


@functools.lru_cache(maxsize=None)
def optimal_po2_scale(kind, bits, sigma, relu=False, n=200_000, seed=0):
    """Power-of-two s minimising E[(s Q(x/s) - x)^2] for x ~ N(0, sigma^2) (or ReLU of it).

    Monte Carlo estimate with n samples from a fixed seed, so the result is deterministic (and
    cached: every layer of every width with the same sigma reuses it). Scans s = 2^k for k within
    +-6 of log2(sigma).
    """
    if sigma <= 0:
        raise ValueError("sigma must be > 0")
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, sigma, n).astype(np.float32)
    if relu:
        x = np.maximum(x, 0.0)
    unit_quantizer = make_unit_quantizer(kind, bits)
    x_tensor = tf.constant(x)
    best_mse_and_scale = None
    center_exponent = int(round(math.log2(sigma)))
    for exponent in range(center_exponent - 6, center_exponent + 7):
        scale = 2.0 ** exponent
        mse = float(tf.reduce_mean((scale * unit_quantizer(x_tensor / scale) - x_tensor) ** 2))
        if best_mse_and_scale is None or mse < best_mse_and_scale[0]:
            best_mse_and_scale = (mse, scale)
    return best_mse_and_scale[1]


def optimal_po2_scale_samples(kind, bits, samples, relu=False):
    """Power-of-two s minimising the quantisation MSE of the given (calibration) samples.

    Scans s = 2^k for k from -6 to +7 around log2(RMS of the samples).
    """
    x = np.asarray(samples, np.float32).ravel()
    if relu:
        x = np.maximum(x, 0.0)
    rms_ref = float(np.sqrt(np.mean(x ** 2))) or 1.0     # all-zero samples: centre the scan on 1
    unit_quantizer = make_unit_quantizer(kind, bits)
    x_tensor = tf.constant(x)
    best_mse_and_scale = None
    center_exponent = int(round(math.log2(rms_ref)))
    for exponent in range(center_exponent - 6, center_exponent + 8):
        scale = 2.0 ** exponent
        mse = float(tf.reduce_mean((scale * unit_quantizer(x_tensor / scale) - x_tensor) ** 2))
        if best_mse_and_scale is None or mse < best_mse_and_scale[0]:
            best_mse_and_scale = (mse, scale)
    return best_mse_and_scale[1]


def cover_po2(max_abs, floor=2.0 ** -3):
    """Smallest power of two >= max_abs (range of a signed unit-format quantiser is [-s, s))."""
    # the 1.0001 factor puts a value that is exactly a power of two into the next range up, since
    # +s itself is not representable in [-s, s)
    return max(floor, 2.0 ** math.ceil(math.log2(max(max_abs, 1e-12) * 1.0001)))


AUTO_VARIANTS = ("auto_float", "auto_tensor", "auto_epoch")   # side studies; fixed point only


class WeightQuantizer:
    """Callable W -> s * Q(W / s) with STE, plus integer-code extraction for transition rates.

    scale_mode: "latent" (fixed power-of-two scale), "auto" (QKeras auto_po2 per output channel,
    every step), and the variants "auto_float" (QKeras float auto scale per channel),
    "auto_tensor" (auto_po2 with one scale per tensor), "auto_epoch" (per-channel auto_po2 scale
    frozen between refresh() calls, i.e. recomputed once per epoch).

    Args:
        kind: "fixed", "ternary" or "binary". bits: bit width for "fixed".
        sigma_ref: latent mode: std of the reference distribution the scale is fitted to.
        samples: latent mode: calibration samples to fit the scale to instead (range_mode calib).
        s: latent mode: explicit scale (overrides sigma_ref / samples).
    Attributes: q (the QKeras unit quantiser), s (fixed scale; 1.0 in auto modes), lsb (step of
    the unit grid).
    """

    def __init__(self, kind, bits=None, scale_mode="latent", sigma_ref=None, samples=None, s=None):
        self.kind, self.bits, self.scale_mode = kind, bits, scale_mode
        if scale_mode in AUTO_VARIANTS and kind != "fixed":
            raise ValueError(f"scale_mode {scale_mode} is implemented for fixed point only")
        auto = scale_mode == "auto" or scale_mode in AUTO_VARIANTS
        self.q = make_unit_quantizer(kind, bits, auto="float" if scale_mode == "auto_float" else auto)
        self.epoch_scale = None
        if auto:
            self.s = 1.0          # QKeras computes the scale itself
        elif s is not None:
            self.s = float(s)
        elif samples is not None:
            self.s = optimal_po2_scale_samples(kind, bits, samples)
        else:
            if sigma_ref is None:
                raise ValueError("latent scale mode needs sigma_ref")
            self.s = optimal_po2_scale(kind, bits, float(sigma_ref))
        # LSB of the unit grid (codes = Q(w/s) / lsb are integers in latent mode)
        self.lsb = 2.0 ** -(bits - 1) if kind == "fixed" else 1.0

    def __call__(self, w):
        if self.scale_mode == "auto_tensor":
            # a single "channel": QKeras then computes one scale for the whole flattened tensor
            return tf.reshape(self.q(tf.reshape(w, (-1, 1))), tf.shape(w))
        if self.scale_mode == "auto_epoch":
            if self.epoch_scale is None:     # before the first refresh (model build): live auto scale
                return self.q(w)
            # straight-through estimator: forward Q(w), backward identity
            return w + tf.stop_gradient(self._frozen(w)[0] - w)
        return self.s * self.q(w / self.s)

    def codes(self, w):
        """Discrete codes of the quantised weights (exact integers in latent mode)."""
        if self.scale_mode == "auto_epoch":
            return self._frozen(w)[1] if self.epoch_scale is not None else self.q(w)
        if self.scale_mode == "auto_tensor":
            return self(w)
        return tf.round(self.q(w / self.s) / self.lsb) if self.scale_mode == "latent" else self.q(w / self.s)

    def refresh(self, w):
        """auto_epoch: recompute the per-channel auto_po2 scale from the current weights."""
        self.q(w)          # QKeras stores the scale it computed on the quantiser (q.scale)
        channel_scale = tf.cast(self.q.scale, tf.float32)
        if self.epoch_scale is None:
            self.epoch_scale = tf.Variable(channel_scale, trainable=False, name="epoch_scale")
        else:
            self.epoch_scale.assign(channel_scale)

    def _frozen(self, w):
        """QKeras quantized_bits(alpha=auto_po2) rounding with the frozen scale: (W_q, integer codes)."""
        unit_steps = 2.0 ** (self.bits - 1)              # number of LSBs in the unit range [0, 1)
        levels = (2 ** (self.bits - 1) - 1) * 2 if self.q.symmetric else 2 ** self.bits - 1
        step = self.epoch_scale / unit_steps
        # round |w| half up and clip to the largest code, as QKeras' auto-scale path does
        magnitude_code = tf.minimum(tf.floor(tf.abs(w) / step + 0.5), levels / 2)
        signed_code = tf.sign(w) * magnitude_code
        return step * signed_code, signed_code

    def describe(self):
        """Dict summary stored in the result JSON (layer_info["kernel_quantizer"])."""
        return {"kind": self.kind, "bits": self.bits, "scale_mode": self.scale_mode, "s": self.s,
                "lsb_effective": self.s * self.lsb if self.scale_mode == "latent" else None}


class ActQuantizer:
    """Quantised ReLU with a fixed power-of-two range (activations are O(1) in every arm).

    The scale s is MSE-optimal for ReLU(N(0, sigma_pre^2)) unless calibration samples or an explicit
    s are given; since every arm keeps pre-activations at unit scale, one width-independent range
    is consistent.
    """

    def __init__(self, bits, sigma_pre=1.0, samples=None, s=None):
        self.bits = bits
        self.q = make_unit_quantizer("relu", bits)
        if s is not None:
            self.s = float(s)
        elif samples is not None:
            self.s = optimal_po2_scale_samples("relu", bits, samples, relu=True)
        else:
            self.s = optimal_po2_scale("relu", bits, float(sigma_pre), relu=True)

    def __call__(self, x):
        return self.s * self.q(x / self.s)

    def describe(self):
        return {"bits": self.bits, "s": self.s}


def layer_quantizers(precision, role, scale_mode, sigma_ref, calib=None, latent_scale="init", rule=None):
    """(kernel_quantizer, bias_quantizer) for one layer; None means full precision.

    sigma_ref: init std of this tensor at the base width (fixes the frozen grid in latent mode).
    calib: optional dict with the trained base-width FP32 layer ("kernel", "bias" arrays). If given,
    the latent kernel grid is MSE-optimal for the trained kernel and the bias range covers max|b|
    (range_mode "calib"); otherwise the kernel grid is MSE-optimal for the init std (range_mode "init").
    latent_scale: "init" (scale from sigma_ref / calib) or "unit" (s = 1, plain QKeras workflow).
    rule: the layer's TensorRule (only needed by the BitNet *_frozen precisions).
    """
    if precision == "fp32":
        return None, None
    if is_bitnet(precision):   # BitNet (absmean weights, Q1.7 beta and bias), all roles
        return bitnet_layer_quantizers(precision, rule)   # rule: only for *_frozen
    if latent_scale == "unit" and scale_mode == "latent":
        # standard QKeras workflow: quantized_bits(b, 0, alpha=1) / ternary(1) / binary(1) for kernel
        # and bias, i.e. unit range [-1, 1), no width- or init-dependent scale
        if precision in ("ternary", "binary"):
            kernel_quantizer = (WeightQuantizer(precision, None, "latent", s=1.0) if role == "hidden"
                                else WeightQuantizer("fixed", EXTREME_EDGE_BITS, "latent", s=1.0))
            return kernel_quantizer, WeightQuantizer("fixed", MIN_BIAS_BITS, "latent", s=1.0)
        bits = _fixed_point_bits(precision)
        return (WeightQuantizer("fixed", bits, "latent", s=1.0),
                WeightQuantizer("fixed", bits, "latent", s=1.0))
    kernel_samples = None if calib is None else calib["kernel"]
    if calib is not None and calib.get("rule") == "max" and precision not in ("ternary", "binary"):
        # no-overflow rule: smallest power of two covering the largest trained weight
        bits = _fixed_point_bits(precision)
        kernel_quantizer = WeightQuantizer("fixed", bits, scale_mode, sigma_ref, s=cover_po2(calib["absmax"]))
        return kernel_quantizer, _bias_quantizer(max(bits, MIN_BIAS_BITS), calib)
    if precision in ("ternary", "binary"):
        # only the hidden D x D kernels are ternary / binary; the edge layers stay 8-bit fixed point
        if role == "hidden":
            kernel_quantizer = WeightQuantizer(precision, None, scale_mode, sigma_ref, samples=kernel_samples)
        else:
            kernel_quantizer = WeightQuantizer("fixed", EXTREME_EDGE_BITS, scale_mode, sigma_ref,
                                               samples=kernel_samples)
        bias_bits = MIN_BIAS_BITS
    else:
        bits = _fixed_point_bits(precision)
        kernel_quantizer = WeightQuantizer("fixed", bits, scale_mode, sigma_ref, samples=kernel_samples)
        bias_bits = max(bits, MIN_BIAS_BITS)
    return kernel_quantizer, _bias_quantizer(bias_bits, calib)


def _bias_quantizer(bias_bits, calib):
    """Bias range from the calibration model if it carries biases, otherwise the fixed init range."""
    if calib is None or calib.get("bias") is None:
        # biases start at zero, so there is no init std; 0.25 is a fixed, width-independent choice
        return WeightQuantizer("fixed", bias_bits, "latent", sigma_ref=0.25)
    return WeightQuantizer("fixed", bias_bits, "latent", s=cover_po2(np.abs(calib["bias"]).max()))


def act_quantizer(precision, calib_acts=None, latent_scale="init"):
    """Activation quantiser (quantised ReLU) of a hidden layer, or None for fp32 / BitNet.

    calib_acts: optional post-ReLU activation samples of this layer from the calibration model.
    latent_scale "unit": QKeras quantized_relu(b, 0), range [0, 1) (standard QKeras workflow)."""
    if precision == "fp32" or is_bitnet(precision):   # BitNet quantises layer inputs instead
        return None
    bits = ACT_BITS_FOR_EXTREME if precision in ("ternary", "binary") else _fixed_point_bits(precision)
    return ActQuantizer(bits, samples=calib_acts, s=1.0 if latent_scale == "unit" else None)


def input_quantizer(precision):
    """Quantiser applied to each dense layer's input (BitNet per-sample absmax); None otherwise."""
    return bitnet_input_quantizer(precision) if is_bitnet(precision) else None
