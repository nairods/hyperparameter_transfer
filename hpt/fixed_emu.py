"""Vectorised bit-accurate emulation of an hls4ml (Vivado, io_parallel, Latency) Dense/ReLU chain.

Pipeline position: hpt.hls_export.convert(..., compile=False) -> emulate(hls_model, X) -> hpt.hls_eval
metrics. Entry points: emulate (outputs + optional overflow statistics), truncating_products (cost of
the slow path, used to size event subsamples), and the building blocks FixedType, requant,
from_float, weight_values, dense_round.

Why: hls4ml's own emulation (compile + predict) runs ap_fixed arithmetic at ~5e7 MAC/s: 20k test
events take 200 s at width 512 and 800 s at 1024 per precision policy. This reproduces the same
arithmetic with integer NumPy, reading every type from the converted (not compiled) hls4ml ModelGraph:

  input       x_t = input_t(float x)                              (Q and O modes of input_t)
  Dense       mult = accum_t(x * w)  per product                  (nnet_dense_latency.h)
              acc  = accum_t(b) + sum(mult)                       (accum_t is WRAP: modular)
              z    = result_t(acc)
  Activation  linear: result_t(z);  relu: result_t(z > 0 ? z : 0)
  weights     the writer prints them with `fractional` decimals and C++ parses that text into
              weight_t (exact for values on the type's grid)

Representation: a fixed-point tensor is an int64 array k together with its number of fractional bits
f (value = k * 2^-f). Casting to a type t = changing units to 2^-t.f with t's quantisation (Q, rounding)
mode, then applying t's overflow (O) mode to the integer range of t.

Quantisation modes (ap_fixed names; all act on the bits dropped below the new LSB):
  TRN floor (the default), TRN_ZERO toward zero, RND half toward +inf, RND_ZERO half toward zero,
  RND_MIN_INF half toward -inf, RND_INF half away from zero, RND_CONV half to even.
Overflow modes: WRAP (default) keeps the low W bits (two's complement: mask, then sign extension),
SAT / SAT_SYM clip to the range (SAT_SYM: symmetric for signed types), SAT_ZERO sets overflows to 0.

hls_eval checks it against hls4ml's compiled predict on a subsample of every model (must be equal).
Before any event is computed, _plan checks statically (from the input and weight types and the fan-in)
that no product or sum can leave int64 (about W_x + W_w + log2 fan_in bits must stay below 62), and
raises OverflowError otherwise; this project's models and policies need at most 57 bits up to width 1024.

Usage::

    stats = {}
    logits = emulate(hls_model, X, stats)   # float64 (n_events, n_out); stats: out-of-range fractions
"""
import ctypes
import hashlib
import math
import os
import subprocess
import tempfile

import numpy as np

# Quantisation modes in the order of the C kernel's `mode` switch (index = mode number).
_MODES = ("TRN", "RND", "RND_CONV", "TRN_ZERO", "RND_ZERO", "RND_MIN_INF", "RND_INF")
# C++ source of the per-product rounding kernel (the slow path of _dense). The compiled library is
# cached under a hash of this text, so editing it (even comments) triggers one recompilation.
_C_SRC = r"""
#include <stdint.h>
#include <string.h>
/* k / 2^s rounded by quantisation mode `mode` (index into fixed_emu._MODES); s > 0.
   fl = floor(k / 2^s) (arithmetic shift), rem = k - fl * 2^s in [0, 2^s). */
static inline int64_t rs(int64_t k, int s, int mode) {
    int64_t fl = k >> s, rem = k - (fl << s), half = ((int64_t)1) << (s - 1);
    switch (mode) {
    case 0: return fl;
    case 1: return fl + (rem >= half);
    case 2: return fl + (rem > half || (rem == half && (fl & 1)));
    case 3: return fl + (k < 0 && rem != 0);
    case 4: return fl + (rem > half || (rem == half && k < 0));
    case 5: return fl + (rem > half);
    default: return fl + (rem > half || (rem == half && k >= 0));
    }
}
/* out[r, j] = sum_i round_shift(x[r, i] * w[i, j], s, mode) */
extern "C" void dense_round(const int64_t *x, const int64_t *w, int64_t *out, int64_t n, int64_t nin,
                 int64_t nout, int s, int mode) {
    for (int64_t r = 0; r < n; r++) {
        int64_t *o = out + r * nout;
        memset(o, 0, sizeof(int64_t) * nout);
        for (int64_t i = 0; i < nin; i++) {
            const int64_t xi = x[r * nin + i];
            const int64_t *wr = w + i * nout;
            if (xi == 0) continue;
            if (mode == 0) { for (int64_t j = 0; j < nout; j++) o[j] += (xi * wr[j]) >> s; }
            else { for (int64_t j = 0; j < nout; j++) o[j] += rs(xi * wr[j], s, mode); }
        }
    }
}
"""
_LIB = None


def _kernel():
    """the C per-product rounding kernel, compiled once per node (g++ is needed for hls4ml anyway)"""
    global _LIB
    if _LIB is None:
        tag = hashlib.sha1(_C_SRC.encode()).hexdigest()[:10]
        cache_dir = os.environ.get("TMPDIR", tempfile.gettempdir())
        so_path = os.path.join(cache_dir, f"hpt_fixed_emu_{tag}_{os.getuid()}.so")
        if not os.path.exists(so_path):
            # compile to process-unique names, then rename atomically: concurrent jobs on one node
            # never load a half-written library
            src_path = so_path[:-3] + f".{os.getpid()}.c"
            with open(src_path, "w") as f:
                f.write(_C_SRC)
            tmp_path = so_path + f".{os.getpid()}"
            subprocess.run(["g++", "-O3", "-march=native", "-shared", "-fPIC", "-x", "c++", src_path,
                            "-o", tmp_path], check=True, capture_output=True)
            os.replace(tmp_path, so_path)
            os.remove(src_path)
        lib = ctypes.CDLL(so_path)
        int64_ptr = ctypes.POINTER(ctypes.c_int64)
        lib.dense_round.argtypes = [int64_ptr, int64_ptr, int64_ptr, ctypes.c_int64, ctypes.c_int64,
                                    ctypes.c_int64, ctypes.c_int, ctypes.c_int]
        _LIB = lib
    return _LIB


def _max_abs(k):
    """largest |k| of an integer array as a Python int (no int64 overflow at -2^63)"""
    return max(-int(k.min()), int(k.max()), 0) if k.size else 0


def _check_int64(max_x, max_w, n_in, shift, name):
    """OverflowError unless the integer arithmetic of one dense layer stays inside int64.

    max_x, max_w: largest |x| and |w| (Python ints: the bounds themselves never overflow); n_in: number
    of products per sum; shift > 0: every product is rounded right by `shift` bits before the sum (slow
    path, C kernel); shift <= 0: exact products, the sum is shifted left by -shift bits (fast path).
    Needs every product < 2^63 and every (shifted) sum < 2^62, so that adding the bias (an accumulator
    value, |b| <= 2^61 because accumulators have at most 62 bits) cannot overflow either.
    A rounded product has |round(p / 2^shift)| <= ceil(max_x * max_w / 2^shift).
    """
    max_prod = max_x * max_w
    max_sum = n_in * (-(-max_prod >> shift) if shift > 0 else max_prod << -shift)
    if max_prod >= 1 << 63 or max_sum >= 1 << 62:
        raise OverflowError(
            f"{name}: int64 emulation could overflow: |x| <= {max_x}, |w| <= {max_w}, {n_in} inputs, "
            f"shift {shift}: products up to 2^{max_prod.bit_length()} (limit 2^63), sums up to "
            f"2^{max_sum.bit_length()} (limit 2^62); use narrower input / weight / accumulator types")


def dense_round(xk, wk, s, mode):
    """sum_i round_shift(x[r, i] * w[i, j], s, mode) for every event r (exact int64).

    Args:
        xk: integer inputs, shape (n_events, n_in); wk: integer weights, shape (n_in, n_out).
        s: number of bits (> 0) dropped from every product; mode: quantisation mode name (_MODES).

    Returns:
        int64 array (n_events, n_out).

    Raises OverflowError if a product or a sum of rounded products could leave int64 (C signed
    overflow is undefined; a wrapped product would be rounded wrongly). The check uses the largest
    |x| and |w| present (cheap); _plan checks the same statically from the types before any event.
    """
    x = np.ascontiguousarray(xk, np.int64)
    w = np.ascontiguousarray(wk, np.int64)
    _check_int64(_max_abs(x), _max_abs(w), x.shape[1], int(s), "dense_round")
    out = np.empty((x.shape[0], w.shape[1]), np.int64)
    int64_ptr = ctypes.POINTER(ctypes.c_int64)
    _kernel().dense_round(x.ctypes.data_as(int64_ptr), w.ctypes.data_as(int64_ptr),
                          out.ctypes.data_as(int64_ptr),
                          x.shape[0], x.shape[1], w.shape[1], int(s), _MODES.index(mode))
    return out


class FixedType:
    """An hls4ml fixed-point precision (ap_fixed<W,I,Q,O> / ap_ufixed) as plain Python attributes.

    Built from an hls4ml FixedPrecisionType (`layer.types[...].precision`). Attributes:
        w: total bits W; i: integer bits I (incl. the sign bit if signed); f = W - I fractional bits;
        signed: bool; q: quantisation mode name ("TRN", "RND_CONV", ...); o: overflow mode name
        ("WRAP", "SAT", "SAT_SYM", "SAT_ZERO").
    Values are stored as integers k (value = k * 2^-f) in [lo, hi].
    """

    def __init__(self, prec):
        self.w = int(prec.width)
        self.i = int(prec.integer)
        self.signed = bool(prec.signed)
        self.f = self.w - self.i
        # hls4ml stores the modes as enums (e.g. RoundingMode.RND_CONV) or None: keep the bare name
        self.q = str(getattr(prec, "rounding_mode", "TRN")).split(".")[-1].upper()
        self.o = str(getattr(prec, "saturation_mode", "WRAP")).split(".")[-1].upper()
        if self.q in ("NONE", ""):
            self.q = "TRN"
        if self.o in ("NONE", ""):
            self.o = "WRAP"
        if self.w > 62:
            raise ValueError(f"type too wide for int64 emulation: {prec}")

    def __repr__(self):
        return f"{'' if self.signed else 'u'}fixed<{self.w},{self.i},{self.q},{self.o}>"

    # integer range of the stored value
    @property
    def lo(self):
        return -(1 << (self.w - 1)) if self.signed else 0

    @property
    def hi(self):
        return (1 << (self.w - 1)) - 1 if self.signed else (1 << self.w) - 1

    @property
    def max_abs(self):
        """largest |k| of a stored value (every cast ends with the O mode, so values stay in [lo, hi])"""
        return max(-self.lo, self.hi)

    def overflow(self, k):
        """Apply the O mode to integers k already in units 2^-f (returns k unchanged if in range)."""
        if k.size == 0 or (k.min() >= self.lo and k.max() <= self.hi):
            return k                             # nothing out of range (the usual case)
        if self.o.startswith("SAT"):
            lo = self.lo + 1 if (self.o == "SAT_SYM" and self.signed) else self.lo
            if self.o == "SAT_ZERO":
                return np.where((k < self.lo) | (k > self.hi), 0, k)
            return np.clip(k, lo, self.hi)
        mask = (1 << self.w) - 1                 # WRAP: two's complement, via a bit mask
        if not self.signed:
            return k & mask
        # signed: shift by half the range so the mask keeps the low W bits, then shift back
        # (equivalent to sign-extending bit W-1)
        half_range = 1 << (self.w - 1)
        return ((k + half_range) & mask) - half_range


def _round_shift(k, s, mode):
    """k / 2^s rounded by an ap quantisation mode (k int64, s > 0). NumPy twin of the C kernel's rs()."""
    if mode == "TRN":
        return k >> s                            # floor
    divisor = 1 << s
    floored = k >> s
    rem = k & (divisor - 1)                      # in [0, divisor)
    half = divisor >> 1
    if mode == "TRN_ZERO":
        return np.where((k < 0) & (rem != 0), floored + 1, floored)
    up = rem > half
    tie = rem == half
    if mode == "RND":                            # half toward +inf
        return floored + (up | tie)
    if mode == "RND_ZERO":
        return floored + (up | (tie & (k < 0)))
    if mode == "RND_MIN_INF":
        return floored + up
    if mode == "RND_INF":                        # half away from zero
        return floored + (up | (tie & (k >= 0)))
    if mode == "RND_CONV":                       # half to even
        return floored + (up | (tie & ((floored & 1) == 1)))
    raise ValueError(mode)


def requant(k, f_from, t, stats=None, name=None):
    """integer k in units 2^-f_from -> integer in units 2^-t.f (Q mode, then O mode of t).
    stats: dict collecting the fraction of values outside t's range (wrapped or saturated)."""
    k = np.asarray(k, np.int64)
    if t.f >= f_from:
        k = k << (t.f - f_from)                  # finer grid: exact
    else:
        k = _round_shift(k, f_from - t.f, t.q)
    if stats is not None:
        stats[name] = float(np.mean((k < t.lo) | (k > t.hi))) if k.size else 0.0
    return t.overflow(k)


def from_float(x, t, extra=24):
    """float array -> integer of type t (via a 2^-(f+extra) grid, then t's Q / O modes)."""
    x = np.asarray(x, np.float64)
    f_fine = t.f + extra
    k = np.floor(x * 2.0 ** f_fine)              # exact for |x| * 2^f_fine < 2^53
    exact = (x * 2.0 ** f_fine == k)
    k = k.astype(np.int64)
    if t.q == "TRN":
        return t.overflow(k >> extra)
    # one sticky bit below the fine grid, so a value strictly between grid points is never a tie
    return requant((k << 1) | (~exact).astype(np.int64), f_fine + 1, t)


def weight_values(var, t):
    """the weight / bias values as the generated C++ holds them (printed text, parsed into t)

    hls4ml's WriteWeightsTxt prints every value with as many decimals as t has fractional bits (or the
    variable's precision_fmt); since 2^-f has exactly f decimals, values on t's grid survive exactly,
    and others are rounded once by the printing and again by t's Q mode when C++ parses the literal.
    """
    data = np.asarray(var.data, np.float64)
    fmt = getattr(var, "precision_fmt", None) or "{:.%df}" % max(0, t.f)
    printed = np.array([float(fmt.format(v)) for v in data.ravel()]).reshape(data.shape)
    return from_float(printed, t)


def _dense(xk, fx, wk, fw, bk, fb, acc_t, res_t, stats=None, name=None):
    """One hls4ml dense_latency layer on integers: inputs xk (units 2^-fx), weights wk (2^-fw), bias
    bk (2^-fb). Returns (result integers, res_t.f)."""
    f_prod = fx + fw                             # fractional bits of an exact product x * w
    if acc_t.f >= f_prod:                        # every product exact on the accumulator grid
        # Fast path: sum the exact products with a BLAS matmul in float64. Every partial sum is an
        # integer bounded by max|x| * max_j sum_i |w_ij|, so it is exact while that bound fits the
        # 53-bit mantissa (checked against 2^52 for margin; else int64 matmul, which _plan has checked
        # cannot overflow). WRAP accumulation is modular, so summing first and wrapping once is identical.
        bound = np.abs(xk).max(initial=0) * np.abs(wk).sum(axis=0).max(initial=0)
        if bound < 2 ** 52:
            acc_sum = (xk.astype(np.float64) @ wk.astype(np.float64)).astype(np.int64)
        else:
            acc_sum = xk @ wk
        acc_sum = acc_sum << (acc_t.f - f_prod)
    else:
        # Slow path: dense_latency casts every product to accum_t before summing, so each product is
        # rounded to the accumulator LSB with accum_t's Q mode (C kernel)
        acc_sum = dense_round(xk, wk, f_prod - acc_t.f, acc_t.q)
    if acc_t.o.startswith("SAT"):
        raise NotImplementedError("saturating accumulators are order dependent")
    acc = requant(bk, fb, acc_t)[None, :] + acc_sum
    if stats is not None:
        stats[name + ".accum"] = float(np.mean((acc < acc_t.lo) | (acc > acc_t.hi)))
    acc = acc_t.overflow(acc)
    return requant(acc, acc_t.f, res_t, stats, name + ".result"), res_t.f


def _layer_types(layer):
    """(weight, bias, accumulator) FixedTypes of an hls4ml Dense layer."""
    return (FixedType(layer.weights["weight"].type.precision), FixedType(layer.weights["bias"].type.precision),
            FixedType(layer.types["accum_t"].precision))


def _check_input_first(layers):
    """ValueError unless the graph starts with its Input layer (the emulator follows one chain from it)."""
    if not layers or layers[0].class_name not in ("Input", "InputLayer"):
        first = f"{layers[0].class_name} '{layers[0].name}'" if layers else "no layers"
        raise ValueError(f"fixed_emu needs an hls4ml graph whose first layer is its Input layer, got {first}")


def truncating_products(hm):
    """products per event that need per-product rounding (the slow path of the emulator)

    hm: converted hls4ml ModelGraph. A Dense layer is on the slow path when its accumulator has fewer
    fractional bits than input + weight (typically FP32 models under narrow policies).
    Raises ValueError if the first layer is not the Input layer (no input type to start from).
    """
    layers = list(hm.get_layers())
    _check_input_first(layers)
    n_slow, f_in = 0, None
    for layer in layers:
        out_t = FixedType(layer.get_output_variable().type.precision)
        if layer.class_name == "Dense":
            weight_t, _, accum_t = _layer_types(layer)
            if accum_t.f < f_in + weight_t.f:
                n_slow += int(np.prod(layer.weights["weight"].data.shape))
        f_in = out_t.f                           # fractional bits of the next layer's input
    return n_slow


def _plan(hm):
    """per-layer operations with the weights already converted to integers

    Returns a list of tuples (kind, layer name, output FixedType, ...):
        ("input", name, out_t), ("dense", name, out_t, wk, fw, bk, fb, accum_t), ("act", name, out_t, act).

    Checks, before any event is computed: the graph starts with its Input layer (ValueError), and no
    Dense layer can overflow int64 (OverflowError, _check_int64 with the largest |x| of the input type
    and |w| of the weight type, i.e. about 2^(W_x + W_w + log2 fan_in) on the fast path).
    """
    layers = list(hm.get_layers())
    _check_input_first(layers)
    ops, in_t = [], None                         # in_t: type of the tensor entering the next layer
    for layer in layers:
        cls = layer.class_name
        out_t = FixedType(layer.get_output_variable().type.precision)
        if cls in ("Input", "InputLayer"):
            ops.append(("input", layer.name, out_t))
        elif cls == "Dense":
            weight_t, bias_t, accum_t = _layer_types(layer)
            wk = weight_values(layer.weights["weight"], weight_t)
            bk = weight_values(layer.weights["bias"], bias_t).ravel()
            # same path choice as _dense: shift > 0 rounds every product (C kernel), else exact products
            _check_int64(in_t.max_abs, weight_t.max_abs, wk.size // bk.size, in_t.f + weight_t.f - accum_t.f,
                         layer.name)
            ops.append(("dense", layer.name, out_t, wk.reshape(-1, bk.size), weight_t.f, bk, bias_t.f,
                        accum_t))
        elif cls in ("Activation", "ReLU"):
            act = layer.get_attr("activation", "linear").lower()
            if act not in ("relu", "linear"):
                raise NotImplementedError(act)
            ops.append(("act", layer.name, out_t, act))
        else:
            raise NotImplementedError(f"layer class {cls}")
        in_t = out_t
    return ops


def _run(ops, X, stats):
    """Execute a _plan on float inputs X; returns float64 outputs."""
    x, f = None, 0                               # current integer tensor and its fractional bits
    for op in ops:
        kind, name, out_t = op[:3]
        if kind == "input":
            x = from_float(X, out_t)
            if stats is not None:
                floored = np.floor(np.asarray(X, np.float64) * 2.0 ** out_t.f)
                stats["input"] = float(np.mean((floored < out_t.lo) | (floored > out_t.hi)))
            f = out_t.f
        elif kind == "dense":
            _, _, _, wk, fw, bk, fb, accum_t = op
            x, f = _dense(x, f, wk, fw, bk, fb, accum_t, out_t, stats=stats, name=name)
        else:
            if op[3] == "relu":
                x = np.maximum(x, 0)
            x, f = requant(x, f, out_t, stats, name), out_t.f
    return x.astype(np.float64) * 2.0 ** -f


def emulate(hm, X, stats=None, chunk=16384):
    """Outputs of the converted hls4ml model `hm` (Dense / Activation chain) on X, as float64.
    stats: optional dict, filled with the out-of-range fraction of every accumulator / result.
    Events are processed in chunks (memory)."""
    ops = _plan(hm)
    chunk_outputs, weighted_stats = [], {}
    for start in range(0, len(X), chunk):
        chunk_stats = {} if stats is not None else None
        X_chunk = X[start:start + chunk]
        chunk_outputs.append(_run(ops, X_chunk, chunk_stats))
        if chunk_stats is not None:
            for key, value in chunk_stats.items():
                weighted_stats[key] = weighted_stats.get(key, 0.0) + value * len(X_chunk)
    if stats is not None:
        stats.update({key: value / max(len(X), 1) for key, value in weighted_stats.items()})
    return np.concatenate(chunk_outputs) if chunk_outputs else np.zeros((0, 1))
