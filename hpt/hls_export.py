"""Export a trained hpt model to hls4ml and emulate it (study 6: Python vs HLS degradation).

Pipeline position (see docs/hls_pipeline.md for the full picture)::

    hpt.train --save-model  ->  load_trained  ->  effective_layers  ->  keras_twin
        ->  hls_config(policy)  ->  convert  ->  hpt.fixed_emu.emulate / hls4ml predict  (hpt.hls_eval)

Entry points: load_trained, effective_layers, keras_twin, hls_config, convert, profile_ranges /
layer_preacts (non-HGQ models) and hgq_proxy (HGQ models). hpt.hls_eval drives them; typical use::

    args, model, result = load_trained("results/hls_width/<run>.json")
    layers = effective_layers(model)
    keras_model = keras_twin(layers)
    cfg, notes = hls_config(keras_model, layers, "scan16", "fixed", profile_ranges(keras_model, X))
    hls_model = convert(keras_model, cfg, "/tmp/prj", compile=False)

Type strings follow hls4ml's config syntax: "fixed<W,I>" / "ufixed<W,I>" is ap_fixed / ap_ufixed with
W total bits and I integer bits (the sign bit counts as an integer bit for "fixed"; I may be negative
or larger than W), optionally followed by the quantisation (rounding) mode and the overflow mode,
e.g. "fixed<19,9,RND,SAT>". Omitted modes are ap_fixed's defaults TRN (floor) and WRAP.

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
power-of-two multipliers folded into the kernels (kernel *= m, kq.fbw -= log2 m); non-power-of-two
multipliers are folded approximately (fbw -= round(log2 m)), recorded and warned about.
BitNet follows the fastml benchmark's HLS path (scripts/synthesize_bitnet_hls4ml_patched.py): the
per-sample absmax input quantiser is dropped and the folded weights beta * m * {-1, 0, +1} run on
fixed-point inputs (standard policy: input ap_fixed<19,9,AP_RND,AP_SAT>, accumulators / results with
18 fractional bits and integer bits from the profile). Stock Dense layers compute the same values as
the benchmark's patched BitDense (which only saves resources).
"""
import json
import math
import os
import warnings
from dataclasses import replace

import numpy as np

HLS_PART, HLS_CLOCK = "xcvu13p-flga2577-2-e", 5.0   # as the fastml benchmark
POLICIES = ("exact", "auto", "standard", "default16")


# ------------------------------------------------------------------ rebuild the trained model

def load_trained(result_json, weights=None):
    """Rebuild a finished run's model and load its saved weights.

    Args:
        result_json: path of the run's result JSON (written by hpt.train; holds "config" and, when the
            run used --save-model, "model_saved").
        weights: optional weight file overriding result["model_saved"].

    Returns:
        (args, model, result): the run's argparse namespace (hpt.train.parse_args filled from the
        stored config), the Keras model with the trained weights, and the parsed result dict.
    """
    from .train import build_model, parse_args
    with open(result_json) as f:
        result = json.load(f)
    config = result["config"]
    # parse_args needs the required flags; every other stored config value is then copied over
    args = parse_args(["--arm", config["arm"], "--width", str(config["width"]),
                       "--eta0", str(config["eta0"])])
    for key, value in config.items():
        if hasattr(args, key):
            setattr(args, key, value)
    if args.range_mode != "init":
        raise ValueError("export needs range_mode init (calibrated ranges are not stored)")
    n_out = 1 if args.task != "multiclass" else 5
    model, _ = build_model(args, n_out)
    path = weights or result.get("model_saved")
    if not weights and path and not os.path.exists(path):
        # result folders may have moved since training: use models/<file> next to the result JSON
        moved = os.path.join(os.path.dirname(os.path.abspath(result_json)), "models", os.path.basename(path))
        if os.path.exists(moved):
            path = moved
    # HGQ models wrap the Keras model whose weights were saved
    (model.inner if args.precision == "hgq" else model).load_weights(path)
    return args, model, result


# ------------------------------------------------------------------ exact fixed-point types

def exact_grid(values, max_bits=40, signed=True, tol=1e-3):
    """Smallest fixed-point type holding every value exactly, and the values snapped onto its grid.

    Snapping removes the ~1e-8 float noise of the straight-through-estimator expression w + (q - w),
    so the exported weights sit exactly on the quantiser grid.

    Args:
        values: array-like of floats.
        max_bits: largest total width W accepted.
        signed: search "fixed" (True) or "ufixed" (False) types.
        tol: tolerance, in units of the candidate LSB, for a value to count as on the grid.

    Returns:
        (type_string, snapped float64 array), e.g. ("fixed<8,-4>", ...); (None, values as float64) if
        the values are not on a power-of-two grid representable within max_bits.
    """
    values = np.asarray(values, np.float64)
    nonzero = values[values != 0]
    if nonzero.size == 0:
        return ("fixed<2,1>" if signed else "ufixed<1,1>"), values
    # Start at the coarsest LSB on which the smallest |value| still has an integer code >= 1: any
    # coarser grid cannot hold it exactly (regression: fixed<1,17> rounded a small readout to 0).
    first_exponent = -int(math.floor(math.log2(np.abs(nonzero).min())))
    for exponent in range(first_exponent, first_exponent + max_bits):     # LSB = 2^-exponent
        codes = nonzero * 2.0 ** exponent
        if np.all(np.abs(codes - np.round(codes)) < tol):
            int_bits = int(math.ceil(math.log2(np.abs(np.round(codes)).max() + 1)))
            width = int_bits + (1 if signed else 0)
            if width > max_bits:
                break                                   # finer grids only need more bits
            snapped = np.round(values * 2.0 ** exponent) / 2.0 ** exponent
            return f"{'fixed' if signed else 'ufixed'}<{width},{width - exponent}>", snapped
    return None, values


def exact_type(values, max_bits=40, signed=True):
    """Type string of exact_grid (None if the values are not on a power-of-two grid)."""
    return exact_grid(values, max_bits, signed)[0]


def rounded_type(values, bits):
    """fixed<bits+1, I, RND_CONV, SAT> with `bits` significant bits below the largest magnitude.

    Used for weights not on a power-of-two grid: I (integer bits incl. sign) covers max |values|;
    values are rounded half-to-even and saturate if rounding up crosses the top of the range.
    """
    max_abs = float(np.abs(values).max()) or 1.0
    int_bits = int(math.floor(math.log2(max_abs))) + 2           # integer bits incl. sign
    return f"fixed<{bits + 1},{int_bits},RND_CONV,SAT>"


# ------------------------------------------------------------------ QKeras-style MLP export

def effective_layers(model):
    """What the forward pass of a non-HGQ hpt MLP actually uses, one dict per dense layer.

    Keys:
        W, b: float32 effective kernel m * Q(W) (multiplier folded in) and quantised bias, snapped
            onto their quantiser grids (exact_grid) where a quantiser exists.
        act: (bits, s) of the quantised ReLU after the layer (s: its range), None if float / last layer.
        w_bits: weight bits of the layer's quantiser (2 for ternary / binary, 8 for BitNet whose
            beta is Q1.7), None for FP32.
        bitnet: True for BitNet layers (their per-sample input quantiser is dropped in HLS).
        multiplier, role: the parametrisation's multiplier and the layer role (input/hidden/output).
    """
    layers = []
    for i, dense in enumerate(model.dense_layers):
        bitnet = getattr(dense, "input_quantizer", None) is not None    # dropped in HLS (as the benchmark)
        W = (dense.rule.multiplier * dense.quantized_kernel()).numpy()
        b = dense.quantized_bias().numpy() if dense.use_bias else np.zeros(W.shape[1], np.float32)
        kernel_q = dense.kernel_quantizer
        act_q = model.act_qs[i] if i < len(model.act_qs) else None
        # snap STE float noise away so the twin sits exactly on the quantiser grid
        if kernel_q is not None:
            W = exact_grid(W, max_bits=40)[1].astype(np.float32)
        if dense.bias_quantizer is not None and dense.use_bias:
            b = exact_grid(b, max_bits=40)[1].astype(np.float32)
        kind = getattr(kernel_q, "kind", None)
        w_bits = (8 if bitnet else                       # beta is Q1.7
                  getattr(kernel_q, "bits", None) or (2 if kind in ("ternary", "binary") else None))
        layers.append({"W": W, "b": b, "act": (act_q.bits, act_q.s) if act_q is not None else None,
                       "w_bits": w_bits, "bitnet": bitnet, "multiplier": dense.rule.multiplier,
                       "role": dense.role})
    return layers


def keras_twin(layers, n_in=16):
    """Plain Keras model with the effective weights (float); its output equals ours up to float error.

    Layer names are fixed because hls_config addresses them: "x_in" (hls4ml reserves the name "input"),
    "dense_<i>" and "relu_<i>" (no ReLU after the last layer, which outputs logits).
    """
    import tensorflow as tf
    x = inp = tf.keras.layers.Input((n_in,), name="x_in")
    for i, layer in enumerate(layers):
        dense = tf.keras.layers.Dense(layer["W"].shape[1], name=f"dense_{i}")
        x = dense(x)
        dense.set_weights([layer["W"], layer["b"]])
        if i < len(layers) - 1:
            x = tf.keras.layers.Activation("relu", name=f"relu_{i}")(x)
    return tf.keras.Model(inp, x, name="hpt_mlp")


def _act_type(act):
    """hls4ml type of a QKeras quantized_relu with `bits` bits and range s (a power of two):
    ufixed<bits, log2 s>, rounded half-to-even and saturating like QKeras.

    Raises ValueError if s is not a positive power of two: no ufixed type has that range, and rounding
    log2 s would silently give a ReLU of the wrong range (hpt's activation scales are always powers of
    two: 1.0 or optimal_po2_scale).
    """
    bits, s = act
    s = float(s)
    if not (s > 0 and math.isfinite(s) and math.frexp(s)[0] == 0.5):     # mantissa 1/2 <=> s = 2^k
        raise ValueError(f"quantised ReLU range s = {s!r} is not a power of two: no exact hls4ml type "
                         f"ufixed<{bits}, log2 s> exists")
    return f"ufixed<{bits},{math.frexp(s)[1] - 1},RND_CONV,SAT>"


def _int_bits(max_abs):
    """integer bits (incl. sign) holding |z| <= max_abs with one bit of headroom"""
    return int(math.ceil(math.log2(max(max_abs, 1e-3)))) + 2


def hls_config(km, layers, policy, weight_mode="fixed", ranges=None):
    """hls4ml config (granularity "name") for keras_twin(layers) under a precision policy.

    Args:
        km: the Keras twin (keras_twin(layers)).
        layers: effective_layers(model).
        policy: "exact", "auto", "standard", "default16" or "scan<W>" (module docstring).
        weight_mode: "fixed" (non-grid weights rounded to the layer's bits + 1) or "float" (31 bits).
        ranges: max |z| per dense layer (profile_ranges); needed by scan<W> and BitNet's standard policy.

    Returns:
        (cfg, notes): the config dict for hls4ml.converters.convert_from_keras_model and
        {"nonexact_weights": ["dense_<i>.weight", ...]}, the quantised tensors not on a power-of-two grid.
    """
    import hls4ml
    cfg = hls4ml.utils.config_from_keras_model(km, granularity="name", backend="Vivado")
    cfg["Model"].update({"Strategy": "Latency", "ReuseFactor": 1})
    # model default: the type of every tensor not set below ("auto" leaves FP32 tensors on it)
    default = {"exact": "fixed<64,32>", "auto": "fixed<16,6>", "standard": "fixed<24,12>",
               "default16": "fixed<16,6>"}.get(policy, "fixed<16,6>")
    cfg["Model"]["Precision"] = default
    names = cfg["LayerName"]
    bitnet_std = policy == "standard" and layers[0]["bitnet"]
    names["x_in"]["Precision"]["result"] = ("fixed<64,32>" if policy == "exact" else
                                            "fixed<19,9,RND,SAT>" if bitnet_std else "fixed<16,6>")
    notes = {"nonexact_weights": []}
    for i, layer in enumerate(layers):
        precision = names[f"dense_{i}"]["Precision"]
        fp32 = layer["act"] is None and layer["w_bits"] is None
        for key, vals, bits in (("weight", layer["W"], layer["w_bits"]), ("bias", layer["b"], None)):
            if fp32 and policy != "exact":
                precision[key] = default                 # FP32 model: post-training quantisation
                continue
            # already snapped in effective_layers, so an exact type exists if the grid is dyadic
            t = exact_type(vals, max_bits=(bits or 8) + 8 if key == "weight" else 24)
            if t is None:
                if not fp32:
                    notes["nonexact_weights"].append(f"dense_{i}.{key}")
                t = (rounded_type(vals, 31) if (policy == "exact" or weight_mode == "float")
                     else rounded_type(vals, (bits or 16) + 1))
            precision[key] = t
        if policy == "exact":
            precision["accum"] = precision["result"] = "fixed<64,32>"
        elif policy == "default16":
            precision["accum"] = precision["result"] = "fixed<16,6>"
        elif policy.startswith("scan"):
            accum_width = int(policy[4:])
            precision["accum"] = precision["result"] = f"fixed<{accum_width},{_int_bits(ranges[i])}>"
        elif bitnet_std:
            # benchmark BitNet path: 18 fractional bits, integer bits from the profiled range
            int_bits = _int_bits(ranges[i])
            precision["accum"] = f"fixed<{int_bits + 18},{int_bits}>"
            precision["result"] = f"fixed<{int_bits + 18},{int_bits},RND,SAT>"
        # else ("auto" / "standard"): accum / result stay "auto" (inferred by hls4ml)
        # hls4ml inserts a linear activation "dense_<i>_linear" after each Dense; keep it transparent
        linear = names.get(f"dense_{i}_linear")
        if linear is not None:
            linear["Precision"]["result"] = precision["result"] if precision["result"] != "auto" else (
                "fixed<64,32>" if policy == "exact" else "auto")
        if i < len(layers) - 1:
            if layer["act"] is not None:
                relu_type = _act_type(layer["act"])      # quantised ReLU: its own grid, every policy
            elif policy == "exact":
                relu_type = "fixed<64,32>"
            elif policy == "default16":
                relu_type = "fixed<16,6>"
            elif policy.startswith("scan") or bitnet_std:
                # ReLU output is >= 0: the unsigned type of the same W, I gains one bit of range
                relu_type = precision["result"].replace("fixed<", "ufixed<", 1)
            else:
                relu_type = "auto"
            names[f"relu_{i}"]["Precision"]["result"] = relu_type
    return cfg, notes


def convert(km, cfg, out_dir, compile=True):
    """Convert the Keras twin `km` with config `cfg` into an hls4ml ModelGraph (Vivado backend,
    io_parallel, the benchmark's part and clock) written to out_dir; compile its C++ emulation library
    if `compile` (needed for hls4ml's predict, not for hpt.fixed_emu)."""
    import hls4ml
    hls_model = hls4ml.converters.convert_from_keras_model(
        km, hls_config=cfg, output_dir=str(out_dir), project_name="hpt_mlp", backend="Vivado",
        part=HLS_PART, clock_period=HLS_CLOCK, io_type="io_parallel")
    if compile:
        hls_model.compile()
    return hls_model


def layer_preacts(km, X):
    """Pre-activations (float, list of arrays) of every dense layer of the Keras twin on X."""
    import tensorflow as tf
    n_dense = sum(1 for layer in km.layers if layer.name.startswith("dense_"))
    submodel = tf.keras.Model(km.input, [km.get_layer(f"dense_{i}").output for i in range(n_dense)])
    preacts = submodel.predict(X, batch_size=4096, verbose=0)
    return preacts if isinstance(preacts, list) else [preacts]


def profile_ranges(km, X):
    """max |pre-activation| per dense layer on X (for the scan policy and overflow statistics)."""
    return [float(np.abs(z).max()) for z in layer_preacts(km, X)]


# ------------------------------------------------------------------ HGQ export

def hgq_proxy(model, X_calib):
    """HGQ proxy model of an hpt HGQMLP, with power-of-two multipliers folded into the kernels.

    HGQ's proxy converter only knows HDense (y = x @ Q(W) + b), while hpt's ScaledHDense computes
    m * (x @ Q(W)) + b. For m = 2^k, m * Q(W) is Q'(m * W) where Q' has k fewer fractional bits (the
    quantisation grid scales with the kernel), so the multiplier is folded exactly.

    Non-power-of-two multipliers (e.g. u-muP's hidden sqrt(2 / fan_in) at fan_in = 4^k) are folded
    the same way, kernel *= m and fractional bits -= round(log2 m), and are then only APPROXIMATE: the folded
    kernel is re-quantised on the grid 2^round(log2 m) * LSB instead of m * LSB, so the proxy (and
    the HLS model) differs from the trained model by that weight rounding. This is deliberate (the
    study-6 results were produced this way and depend on it); each such layer is listed in
    notes["nonpo2_multiplier"] and announced with a UserWarning naming the layer and multiplier.

    NOTE: modifies `model` in place (kernels, bit-widths, rule and layer class); run the Python
    predictions before calling this.

    Args:
        model: hpt HGQMLP (load_trained of an hgq run).
        X_calib: inputs for HGQ's trace_minmax (sets the activation ranges of the proxy).

    Returns:
        (proxy, notes): the Keras proxy model for hls4ml and {"folded": [...], "nonpo2_multiplier": [...]}
        with layer names.
    """
    from HGQ import to_proxy_model, trace_minmax
    notes = {"folded": [], "nonpo2_multiplier": []}
    for dense in model.dense_layers:
        multiplier = float(dense.rule.multiplier)
        if multiplier == 1.0:
            continue
        log2_m = math.log2(multiplier)
        if abs(log2_m - round(log2_m)) > 1e-9:
            notes["nonpo2_multiplier"].append(dense.name)
            warnings.warn(f"hgq_proxy: layer {dense.name}: non-power-of-two multiplier {multiplier:.6g} "
                          f"folded approximately (kernel *= m, fractional bits {-round(log2_m):+d}): the "
                          f"proxy's weights are re-quantised, not exactly m * Q(W)", stacklevel=2)
        dense.kernel.assign(dense.kernel * multiplier)
        dense.kq.fbw.assign(dense.kq.fbw - round(log2_m))      # fractional bits of the folded kernel
        dense.rule = replace(dense.rule, multiplier=1.0)
        notes["folded"].append(dense.name)
    # with m = 1 a ScaledHDense computes exactly HDense's forward pass; HGQ's proxy converter
    # dispatches on the class, so present the layers as HDense
    from HGQ.layers import HDense
    for dense in model.dense_layers:
        if dense.rule.multiplier == 1.0:
            dense.__class__ = HDense
    trace_minmax(model.inner, X_calib, bsz=1024, verbose=False)
    return to_proxy_model(model.inner), notes
