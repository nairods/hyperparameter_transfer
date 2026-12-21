"""Export a trained hpt model to hls4ml and emulate it (study 6: Python vs HLS degradation).

The trained model is rebuilt from its run config (hpt.train.build_model) and its saved weights
(--save-model). For the QKeras-style precisions it is exported as a plain Keras model:
Dense(W_eff = m * Q(W), Q(b)) -> Activation(relu) per hidden layer, with every hls4ml type set
explicitly: weight / bias types represent the quantised values exactly where they lie on a
power-of-two grid; the quantised ReLU becomes ufixed<b, log2 s_a, RND_CONV, SAT> (QKeras rounds
half-to-even and saturates). The precision *policy* then sets the data-path types:

  exact     all other types fixed<64,32>: validates the export (must reproduce Python)
  auto      hls4ml 1.2 default workflow: input fixed<16,6>, accumulators / results "auto"
            (inferred), model default fixed<16,6> for untyped tensors (FP32 weights / activations)
  standard  the benchmark's QKeras workflow: as auto with model default fixed<24,12>
  default16 the naive workflow: input, accumulators and results fixed<16,6> (TRN, WRAP)
  scan<W>   accumulators / results fixed<W, I_l>, I_l from the profiled max |z| of layer l

Non-power-of-two weight grids (u-muP multipliers 1/sqrt(fan_in) for fan_in != 4^k, auto_float)
are exported in two modes: "fixed" (rounded to the layer's weight bits + the integer bits needed,
RND_CONV) and "float" (32-bit weights, the upper bound).

HGQ models are exported through HGQ's proxy model (types defined by the learned bit-widths), with
power-of-two multipliers folded into the kernels (kernel *= m, kq.fbw -= log2 m).
BitNet follows the fastml benchmark's HLS path (scripts/synthesize_bitnet_hls4ml_patched.py): the
per-sample absmax input quantiser is dropped and the folded weights beta * m * {-1, 0, +1} run on
fixed-point inputs (standard policy: input ap_fixed<19,9,AP_RND,AP_SAT>, accumulators / results with
18 fractional bits and integer bits from the profile). Stock Dense layers compute the same values as
the benchmark's patched BitDense (which only saves resources).
"""
import json
import math
import os
from dataclasses import replace

import numpy as np

HLS_PART, HLS_CLOCK = "xcvu13p-flga2577-2-e", 5.0   # as the fastml benchmark
POLICIES = ("exact", "auto", "standard", "default16")


# ------------------------------------------------------------------ rebuild the trained model

def load_trained(result_json, weights=None):
    """(args, model, result) of a finished run with saved weights."""
    from .train import build_model, parse_args
    r = json.load(open(result_json))
    c = r["config"]
    a = parse_args(["--arm", c["arm"], "--width", str(c["width"]), "--eta0", str(c["eta0"])])
    for k, v in c.items():
        if hasattr(a, k):
            setattr(a, k, v)
    if a.range_mode != "init":
        raise ValueError("export needs range_mode init (calibrated ranges are not stored)")
    n_out = 1 if a.task != "multiclass" else 5
    model, _ = build_model(a, n_out)
    path = weights or r.get("model_saved")
    (model.inner if a.precision == "hgq" else model).load_weights(path)
    return a, model, r


# ------------------------------------------------------------------ exact fixed-point types

def exact_grid(values, max_bits=40, signed=True, tol=1e-3):
    """(type, snapped values): the smallest fixed<W,I> holding every value exactly, and the values
    snapped onto its grid (removes the ~1e-8 float noise of the STE expression w + (q - w)).
    (None, values) if they are not on a power-of-two grid within max_bits."""
    v = np.asarray(values, np.float64)
    nz = v[v != 0]
    if nz.size == 0:
        return ("fixed<2,1>" if signed else "ufixed<1,1>"), v
    e0 = -int(math.floor(math.log2(np.abs(nz).min())))      # smallest value -> code >= 1
    for e in range(e0, e0 + max_bits):                      # LSB 2^-e
        k = nz * 2.0 ** e
        if np.all(np.abs(k - np.round(k)) < tol):
            int_bits = int(math.ceil(math.log2(np.abs(np.round(k)).max() + 1)))
            w = int_bits + (1 if signed else 0)
            if w > max_bits:
                break
            return f"{'fixed' if signed else 'ufixed'}<{w},{w - e}>", np.round(v * 2.0 ** e) / 2.0 ** e
    return None, v


def exact_type(values, max_bits=40, signed=True):
    return exact_grid(values, max_bits, signed)[0]


def rounded_type(values, bits):
    """fixed<W,I,RND_CONV,SAT> with `bits` significant bits below the largest magnitude."""
    m = float(np.abs(values).max()) or 1.0
    i = int(math.floor(math.log2(m))) + 2           # integer bits incl. sign
    return f"fixed<{bits + 1},{i},RND_CONV,SAT>"


# ------------------------------------------------------------------ QKeras-style MLP export

def effective_layers(model):
    """[{W, b, act: (bits, s) or None, w_bits}, ...] of a non-HGQ MLP (what the forward pass uses)."""
    out = []
    for i, l in enumerate(model.dense_layers):
        bitnet = getattr(l, "input_quantizer", None) is not None    # dropped in HLS (as the benchmark)
        W = (l.rule.multiplier * l.quantized_kernel()).numpy()
        b = l.quantized_bias().numpy() if l.use_bias else np.zeros(W.shape[1], np.float32)
        kq = l.kernel_quantizer
        aq = model.act_qs[i] if i < len(model.act_qs) else None
        # snap STE float noise away so the twin sits exactly on the quantiser grid
        if kq is not None:
            W = exact_grid(W, max_bits=40)[1].astype(np.float32)
        if l.bias_quantizer is not None and l.use_bias:
            b = exact_grid(b, max_bits=40)[1].astype(np.float32)
        kind = getattr(kq, "kind", None)
        w_bits = (8 if bitnet else                       # beta is Q1.7
                  getattr(kq, "bits", None) or (2 if kind in ("ternary", "binary") else None))
        out.append({"W": W, "b": b, "act": (aq.bits, aq.s) if aq is not None else None,
                    "w_bits": w_bits, "bitnet": bitnet, "multiplier": l.rule.multiplier, "role": l.role})
    return out


def keras_twin(layers, n_in=16):
    """Plain Keras model with the effective weights (float); its output equals ours up to float error."""
    import tensorflow as tf
    x = inp = tf.keras.layers.Input((n_in,), name="x_in")
    for i, L in enumerate(layers):
        d = tf.keras.layers.Dense(L["W"].shape[1], name=f"dense_{i}")
        x = d(x)
        d.set_weights([L["W"], L["b"]])
        if i < len(layers) - 1:
            x = tf.keras.layers.Activation("relu", name=f"relu_{i}")(x)
    return tf.keras.Model(inp, x, name="hpt_mlp")


def _act_type(act):
    bits, s = act
    return f"ufixed<{bits},{int(round(math.log2(s)))},RND_CONV,SAT>"


def _int_bits(r):
    """integer bits (incl. sign) holding |z| <= r with one bit of headroom"""
    return int(math.ceil(math.log2(max(r, 1e-3)))) + 2


def hls_config(km, layers, policy, weight_mode="fixed", ranges=None):
    """hls4ml config for keras_twin(layers) under a precision policy. ranges: max |z| per layer
    (needed by scan<W> and by BitNet's standard policy)."""
    import hls4ml
    cfg = hls4ml.utils.config_from_keras_model(km, granularity="name", backend="Vivado")
    cfg["Model"].update({"Strategy": "Latency", "ReuseFactor": 1})
    default = {"exact": "fixed<64,32>", "auto": "fixed<16,6>", "standard": "fixed<24,12>",
               "default16": "fixed<16,6>"}.get(policy, "fixed<16,6>")
    cfg["Model"]["Precision"] = default
    names = cfg["LayerName"]
    bitnet_std = policy == "standard" and layers[0]["bitnet"]
    names["x_in"]["Precision"]["result"] = ("fixed<64,32>" if policy == "exact" else
                                            "fixed<19,9,RND,SAT>" if bitnet_std else "fixed<16,6>")
    notes = {"nonexact_weights": []}
    for i, L in enumerate(layers):
        p = names[f"dense_{i}"]["Precision"]
        fp32 = L["act"] is None and L["w_bits"] is None
        for key, vals, bits in (("weight", L["W"], L["w_bits"]), ("bias", L["b"], None)):
            if fp32 and policy != "exact":
                p[key] = default                         # FP32 model: post-training quantisation
                continue
            t = exact_type(vals, max_bits=(bits or 8) + 8 if key == "weight" else 24)   # snapped in effective_layers
            if t is None:
                if not fp32:
                    notes["nonexact_weights"].append(f"dense_{i}.{key}")
                t = (rounded_type(vals, 31) if (policy == "exact" or weight_mode == "float")
                     else rounded_type(vals, (bits or 16) + 1))
            p[key] = t
        if policy == "exact":
            p["accum"] = p["result"] = "fixed<64,32>"
        elif policy == "default16":
            p["accum"] = p["result"] = "fixed<16,6>"
        elif policy.startswith("scan"):
            w = int(policy[4:])
            p["accum"] = p["result"] = f"fixed<{w},{_int_bits(ranges[i])}>"
        elif bitnet_std:
            ib = _int_bits(ranges[i])
            p["accum"] = f"fixed<{ib + 18},{ib}>"
            p["result"] = f"fixed<{ib + 18},{ib},RND,SAT>"
        lin = names.get(f"dense_{i}_linear")
        if lin is not None:
            lin["Precision"]["result"] = p["result"] if p["result"] != "auto" else (
                "fixed<64,32>" if policy == "exact" else "auto")
        if i < len(layers) - 1:
            if L["act"] is not None:
                r = _act_type(L["act"])
            elif policy == "exact":
                r = "fixed<64,32>"
            elif policy == "default16":
                r = "fixed<16,6>"
            elif policy.startswith("scan") or bitnet_std:
                r = p["result"].replace("fixed<", "ufixed<", 1)
            else:
                r = "auto"
            names[f"relu_{i}"]["Precision"]["result"] = r
    return cfg, notes


def convert(km, cfg, out_dir, compile=True):
    import hls4ml
    hm = hls4ml.converters.convert_from_keras_model(
        km, hls_config=cfg, output_dir=str(out_dir), project_name="hpt_mlp", backend="Vivado",
        part=HLS_PART, clock_period=HLS_CLOCK, io_type="io_parallel")
    if compile:
        hm.compile()
    return hm


def layer_preacts(km, X):
    """Pre-activations of every dense layer of the Keras twin on X."""
    import tensorflow as tf
    n = sum(1 for l in km.layers if l.name.startswith("dense_"))
    sub = tf.keras.Model(km.input, [km.get_layer(f"dense_{i}").output for i in range(n)])
    zs = sub.predict(X, batch_size=4096, verbose=0)
    return zs if isinstance(zs, list) else [zs]


def profile_ranges(km, X):
    """max |pre-activation| per dense layer on X (for the scan policy and overflow statistics)."""
    return [float(np.abs(z).max()) for z in layer_preacts(km, X)]


# ------------------------------------------------------------------ HGQ export

def hgq_proxy(model, X_calib):
    """HGQ proxy model of an hpt HGQMLP, with power-of-two multipliers folded into the kernels.
    Returns (proxy, notes)."""
    from HGQ import to_proxy_model, trace_minmax
    notes = {"folded": [], "nonpo2_multiplier": []}
    for l in model.dense_layers:
        m = float(l.rule.multiplier)
        if m == 1.0:
            continue
        k = math.log2(m)
        if abs(k - round(k)) > 1e-9:
            notes["nonpo2_multiplier"].append(l.name)
        l.kernel.assign(l.kernel * m)
        l.kq.fbw.assign(l.kq.fbw - round(k))      # fractional bits of the folded kernel
        l.rule = replace(l.rule, multiplier=1.0)
        notes["folded"].append(l.name)
    # with m = 1 a ScaledHDense computes exactly HDense's forward pass; HGQ's proxy converter
    # dispatches on the class, so present the layers as HDense
    from HGQ.layers import HDense
    for l in model.dense_layers:
        if l.rule.multiplier == 1.0:
            l.__class__ = HDense
    trace_minmax(model.inner, X_calib, bsz=1024, verbose=False)
    return to_proxy_model(model.inner), notes
