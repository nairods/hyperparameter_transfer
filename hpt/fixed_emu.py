"""Vectorised bit-accurate emulation of an hls4ml (Vivado, io_parallel, Latency) Dense/ReLU chain.

hls4ml's own emulation (compile + predict) runs ap_fixed arithmetic at ~5e7 MAC/s: 20k test events
take 200 s at width 512 and 800 s at 1024 per precision policy. This reproduces the same arithmetic
with integer NumPy, reading every type from the converted (not compiled) hls4ml ModelGraph:

  input       x_t = input_t(float x)                              (Q and O modes of input_t)
  Dense       mult = accum_t(x * w)  per product                  (nnet_dense_latency.h)
              acc  = accum_t(b) + sum(mult)                       (accum_t is WRAP: modular)
              z    = result_t(acc)
  Activation  linear: result_t(z);  relu: result_t(z > 0 ? z : 0)
  weights     the writer prints them with `fractional` decimals and C++ parses that text into
              weight_t (exact for values on the type's grid)

hls_eval checks it against hls4ml's compiled predict on a subsample of every model (must be equal).
"""
import ctypes
import hashlib
import math
import os
import subprocess
import tempfile

import numpy as np

_MODES = ("TRN", "RND", "RND_CONV", "TRN_ZERO", "RND_ZERO", "RND_MIN_INF", "RND_INF")
_C_SRC = r"""
#include <stdint.h>
#include <string.h>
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
        d = os.environ.get("TMPDIR", tempfile.gettempdir())
        so = os.path.join(d, f"hpt_fixed_emu_{tag}_{os.getuid()}.so")
        if not os.path.exists(so):
            src = so[:-3] + f".{os.getpid()}.c"
            with open(src, "w") as f:
                f.write(_C_SRC)
            tmp = so + f".{os.getpid()}"
            subprocess.run(["g++", "-O3", "-march=native", "-shared", "-fPIC", "-x", "c++", src, "-o", tmp],
                           check=True, capture_output=True)
            os.replace(tmp, so)
            os.remove(src)
        lib = ctypes.CDLL(so)
        p = ctypes.POINTER(ctypes.c_int64)
        lib.dense_round.argtypes = [p, p, p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                                    ctypes.c_int, ctypes.c_int]
        _LIB = lib
    return _LIB


def dense_round(xk, wk, s, mode):
    """sum_i round_shift(x[r, i] * w[i, j], s, mode) for every event r (exact int64)."""
    x = np.ascontiguousarray(xk, np.int64)
    w = np.ascontiguousarray(wk, np.int64)
    out = np.empty((x.shape[0], w.shape[1]), np.int64)
    p = ctypes.POINTER(ctypes.c_int64)
    _kernel().dense_round(x.ctypes.data_as(p), w.ctypes.data_as(p), out.ctypes.data_as(p),
                          x.shape[0], x.shape[1], w.shape[1], int(s), _MODES.index(mode))
    return out


class FixedType:
    def __init__(self, prec):
        self.w = int(prec.width)
        self.i = int(prec.integer)
        self.signed = bool(prec.signed)
        self.f = self.w - self.i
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

    def overflow(self, k):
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
        h = 1 << (self.w - 1)
        return ((k + h) & mask) - h


def _round_shift(k, s, mode):
    """k / 2^s rounded by an ap quantisation mode (k int64, s > 0)."""
    if mode == "TRN":
        return k >> s                            # floor
    d = 1 << s
    fl = k >> s
    rem = k & (d - 1)                            # in [0, d)
    half = d >> 1
    if mode == "TRN_ZERO":
        return np.where((k < 0) & (rem != 0), fl + 1, fl)
    up = rem > half
    tie = rem == half
    if mode == "RND":                            # half toward +inf
        return fl + (up | tie)
    if mode == "RND_ZERO":
        return fl + (up | (tie & (k < 0)))
    if mode == "RND_MIN_INF":
        return fl + up
    if mode == "RND_INF":                        # half away from zero
        return fl + (up | (tie & (k >= 0)))
    if mode == "RND_CONV":                       # half to even
        return fl + (up | (tie & ((fl & 1) == 1)))
    raise ValueError(mode)


def requant(k, f_from, t, stats=None, name=None):
    """integer k in units 2^-f_from -> integer in units 2^-t.f (Q mode, then O mode of t).
    stats: dict collecting the fraction of values outside t's range (wrapped or saturated)."""
    k = np.asarray(k, np.int64)
    if t.f >= f_from:
        k = k << (t.f - f_from)
    else:
        k = _round_shift(k, f_from - t.f, t.q)
    if stats is not None:
        stats[name] = float(np.mean((k < t.lo) | (k > t.hi))) if k.size else 0.0
    return t.overflow(k)


def from_float(x, t, extra=24):
    """float array -> integer of type t (via a 2^-(f+extra) grid, then t's Q / O modes)."""
    x = np.asarray(x, np.float64)
    f0 = t.f + extra
    k = np.floor(x * 2.0 ** f0)                 # exact for |x| * 2^f0 < 2^53
    exact = (x * 2.0 ** f0 == k)
    k = k.astype(np.int64)
    if t.q == "TRN":
        return t.overflow(k >> extra)
    # one sticky bit below the fine grid, so a value strictly between grid points is never a tie
    return requant((k << 1) | (~exact).astype(np.int64), f0 + 1, t)


def weight_values(var, t):
    """the weight / bias values as the generated C++ holds them (printed text, parsed into t)"""
    data = np.asarray(var.data, np.float64)
    fmt = getattr(var, "precision_fmt", None) or "{:.%df}" % max(0, t.f)
    flat = np.array([float(fmt.format(v)) for v in data.ravel()]).reshape(data.shape)
    return from_float(flat, t)


def _dense(xk, fx, wk, fw, bk, fb, acc_t, res_t, stats=None, name=None):
    fp = fx + fw
    if acc_t.f >= fp:                            # every product exact on the accumulator grid
        # exact in float64 while |sum| < 2^53 (in units 2^-fp)
        bound = np.abs(xk).max(initial=0) * np.abs(wk).sum(axis=0).max(initial=0)
        if bound < 2 ** 52:
            s = (xk.astype(np.float64) @ wk.astype(np.float64)).astype(np.int64)
        else:
            s = xk @ wk
        s = s << (acc_t.f - fp)
    else:                                        # per-product rounding to the accumulator LSB (C kernel)
        s = dense_round(xk, wk, fp - acc_t.f, acc_t.q)
    if acc_t.o.startswith("SAT"):
        raise NotImplementedError("saturating accumulators are order dependent")
    acc = requant(bk, fb, acc_t)[None, :] + s
    if stats is not None:
        stats[name + ".accum"] = float(np.mean((acc < acc_t.lo) | (acc > acc_t.hi)))
    acc = acc_t.overflow(acc)
    return requant(acc, acc_t.f, res_t, stats, name + ".result"), res_t.f


def _layer_types(layer):
    return (FixedType(layer.weights["weight"].type.precision), FixedType(layer.weights["bias"].type.precision),
            FixedType(layer.types["accum_t"].precision))


def truncating_products(hm):
    """products per event that need per-product rounding (the slow path of the emulator)"""
    n, f = 0, None
    for layer in hm.get_layers():
        out_t = FixedType(layer.get_output_variable().type.precision)
        if layer.class_name == "Dense":
            wt, _, at = _layer_types(layer)
            if at.f < f + wt.f:
                n += int(np.prod(layer.weights["weight"].data.shape))
        f = out_t.f
    return n


def _plan(hm):
    """per-layer operations with the weights already converted to integers"""
    ops = []
    for layer in hm.get_layers():
        cls = layer.class_name
        out_t = FixedType(layer.get_output_variable().type.precision)
        if cls in ("Input", "InputLayer"):
            ops.append(("input", layer.name, out_t))
        elif cls == "Dense":
            wt, bt, at = _layer_types(layer)
            wk = weight_values(layer.weights["weight"], wt)
            bk = weight_values(layer.weights["bias"], bt).ravel()
            ops.append(("dense", layer.name, out_t, wk.reshape(-1, bk.size), wt.f, bk, bt.f, at))
        elif cls in ("Activation", "ReLU"):
            act = layer.get_attr("activation", "linear").lower()
            if act not in ("relu", "linear"):
                raise NotImplementedError(act)
            ops.append(("act", layer.name, out_t, act))
        else:
            raise NotImplementedError(f"layer class {cls}")
    return ops


def _run(ops, X, stats):
    x, f = None, 0
    for op in ops:
        kind, name, out_t = op[:3]
        if kind == "input":
            x = from_float(X, out_t)
            if stats is not None:
                fl = np.floor(np.asarray(X, np.float64) * 2.0 ** out_t.f)
                stats["input"] = float(np.mean((fl < out_t.lo) | (fl > out_t.hi)))
            f = out_t.f
        elif kind == "dense":
            _, _, _, wk, fw, bk, fb, at = op
            x, f = _dense(x, f, wk, fw, bk, fb, at, out_t, stats=stats, name=name)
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
    outs, acc = [], {}
    for a in range(0, len(X), chunk):
        st = {} if stats is not None else None
        xs = X[a:a + chunk]
        outs.append(_run(ops, xs, st))
        if st is not None:
            for k, v in st.items():
                acc[k] = acc.get(k, 0.0) + v * len(xs)
    if stats is not None:
        stats.update({k: v / max(len(X), 1) for k, v in acc.items()})
    return np.concatenate(outs) if outs else np.zeros((0, 1))
