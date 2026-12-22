"""Python vs hls4ml predictions of one trained run (study 6).

python -m hpt.hls_eval --result results/<sweep>/<run>.json [--weights W.h5]
                       [--policies exact,auto,standard,default16,scan12,...] [--weight-modes fixed,float]

Pipeline position: run by condor jobs written by sweeps/make_hls_eval.py, one per trained model with a
saved model (hpt.train --save-model); writes results/hls_eval/<sweep>/<run id>.json (or --out-dir),
read by analysis/hls_degradation.py. See docs/hls_pipeline.md.

For every precision policy (hpt.hls_export) and, where some weights are not on a power-of-two grid,
both weight modes: convert to hls4ml, then
  * bit-accurate integer emulation (hpt.fixed_emu) of the whole test set (166k events), checked
    against hls4ml's compiled C++ (compile + predict) on a subsample: emu_vs_hls4ml_rel must be 0
    up to the float32 output rounding of hls4ml (< 1e-6 relative);
  * "exact" (64-bit types; validates the export) and HGQ proxy models run through hls4ml itself on a
    time-budgeted subsample (hls4ml emulates ~5e7 multiply-accumulates per second).
FP32 models under narrow policies need per-product rounding in the emulator (slow path): those use
an event subsample sized by --emu-budget. Every subsample is the head of one fixed permutation of the
test set, so Python and HLS are always compared on the same events.

Metrics follow the fastml benchmark (hardware_benchmark/metrics.py): macro AUC, class agreement,
loss / accuracy; binary task: signal efficiency at 10 kHz (benchmark.py operating_point, MinBias
rate 11245.6 kHz * 2760 bunches). Per layer: out-of-range fractions of every accumulator / result /
activation type, from the emulator (i.e. what the hardware would wrap or saturate).
The physics gate (compare()["gate_pass"]) is |delta AUC| <= 0.005 and class agreement >= 0.99.

Output JSON: run_id, config, n_test, python_val_loss, per-layer profile (layer_max_abs_z, layer_rms_z,
macs), twin checks (twin_vs_python_max_abs, twin_vs_python for BitNet) and "evals", one dict per
(policy, weight mode) with the compare() metrics, notes, hls4ml types, overflow statistics and timing.
"""
import argparse
import json
import os
import shutil
import tempfile
import time

import numpy as np

from .hls_export import (convert, effective_layers, hgq_proxy, hls_config, keras_twin, layer_preacts,
                         load_trained)

MINBIAS_RATE_KHZ = 11245.6 * 2760 / 1e3
HLS4ML_MAC_PER_S = 1.5e7   # hls4ml predict on lxbatch (measured; ~5e7 on lxplus)


def softmax(z):
    """Row-wise softmax of logits z (n_events, n_classes), numerically stabilised."""
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def eff_at_rate(scores, y, rate_khz=10.0):
    """Signal efficiency at the score threshold letting rate_khz of the MinBias rate through.

    scores: per-event signal scores; y: 1 for signal, 0 for background. The background fraction allowed
    is rate_khz / MINBIAS_RATE_KHZ; the threshold sits just above the first rejected background score.
    """
    scores = np.asarray(scores, np.float64)
    background = np.sort(scores[y == 0])[::-1]
    allowed = int(np.floor(rate_khz / MINBIAS_RATE_KHZ * len(background)))
    threshold = np.nextafter(background[allowed], np.inf) if allowed < len(background) else -np.inf
    return float(np.mean(scores[y == 1] >= threshold))


def metrics(logits, y, binary):
    """Benchmark metrics of logits: loss, acc, auc (macro one-vs-rest for multiclass), eff_10khz
    (binary only) and "cls", the predicted classes (used for class agreement)."""
    from sklearn.metrics import roc_auc_score
    logits = np.asarray(logits, np.float64)
    if binary:
        z = logits.reshape(-1)
        p_signal = 1 / (1 + np.exp(-z))
        loss = float(np.mean(np.logaddexp(0, z) - y * z))       # binary cross-entropy from logits
        return {"loss": loss, "acc": float(np.mean((z > 0) == (y == 1))),
                "auc": float(roc_auc_score(y, z)), "eff_10khz": eff_at_rate(p_signal, y),
                "cls": (z > 0).astype(int)}
    probs = softmax(logits)
    loss = float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1))))
    onehot = np.eye(probs.shape[1])[y]
    return {"loss": loss, "acc": float(np.mean(probs.argmax(1) == y)),
            "auc": float(roc_auc_score(onehot, probs, average="macro")), "cls": probs.argmax(1)}


def compare(sw, hw, y, binary):
    """Python ("software") logits sw vs HLS ("hardware") logits hw on the same events.

    Returns a flat dict: py_<metric>, hls_<metric>, delta_<metric> = hls - py, class_agreement,
    logit_rmse, logit_max_abs, gate_pass (|delta_auc| <= 0.005 and class_agreement >= 0.99), n_events.
    """
    hw = np.asarray(hw, np.float64).reshape(sw.shape)
    py_metrics, hls_metrics = metrics(sw, y, binary), metrics(hw, y, binary)
    out = {f"py_{k}": v for k, v in py_metrics.items() if k != "cls"}
    out.update({f"hls_{k}": v for k, v in hls_metrics.items() if k != "cls"})
    for k in py_metrics:
        if k != "cls":
            out[f"delta_{k}"] = hls_metrics[k] - py_metrics[k]
    out["class_agreement"] = float(np.mean(py_metrics["cls"] == hls_metrics["cls"]))
    out["logit_rmse"] = float(np.sqrt(np.mean((hw - sw) ** 2)))
    out["logit_max_abs"] = float(np.abs(hw - sw).max())
    out["gate_pass"] = bool(abs(out["delta_auc"]) <= 0.005 and out["class_agreement"] >= 0.99)
    out["n_events"] = int(len(y))
    return out


def _brief(ev):
    """The fields of one evaluation printed to the job log (one JSON line per evaluation)."""
    return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in ev.items()
            if k in ("policy", "weight_mode", "n_events", "delta_auc", "delta_acc", "delta_loss",
                     "class_agreement", "logit_rmse", "gate_pass", "emu_vs_hls4ml_rel", "seconds",
                     "same_as", "nonexact_weights")}


def main(argv=None):
    """CLI entry point; returns the path of the written JSON."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required=True)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--data", default=None, help="dataset path (default: the run's)")
    ap.add_argument("--policies", default="exact,auto,standard,default16,scan12,scan14,scan16,scan18,scan20,scan24")
    ap.add_argument("--weight-modes", default="fixed,float")
    ap.add_argument("--n-test", type=int, default=0, help="0: whole test set")
    ap.add_argument("--n-profile", type=int, default=20000, help="training events profiled for ranges")
    ap.add_argument("--hgq-seconds", type=float, default=1200, help="hls4ml predict budget per HGQ model")
    ap.add_argument("--exact-seconds", type=float, default=60, help="hls4ml predict budget of the exact check")
    ap.add_argument("--check-policies", default="default16,scan12",
                    help="policies whose emulation is cross-checked against hls4ml ('all' for every one)")
    ap.add_argument("--check-seconds", type=float, default=20,
                    help="hls4ml predict budget per policy for the emulator cross-check")
    ap.add_argument("--emu-budget", type=float, default=1e11, help="slow-path products per policy")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--keep-projects", action="store_true")
    cli = ap.parse_args(argv)
    t_start = time.time()
    from .data import load
    from .fixed_emu import emulate, truncating_products
    # run_args: the trained run's configuration; cli: this script's options
    run_args, model, result = load_trained(cli.result, cli.weights)
    data = load(cli.data or run_args.data)
    # one fixed permutation: every subsample below is its head, so all comparisons share events
    perm = np.random.default_rng(12345).permutation(len(data["X_test"]))
    X, y = data["X_test"][perm].astype(np.float32), data["y_test"][perm]
    binary = run_args.task != "multiclass"
    if binary:
        classes = [str(c) for c in data["classes"]]
        y = np.isin(y, [classes.index(c) for c in ("w", "z", "t")]).astype(np.int64)
    if cli.n_test:
        X, y = X[:cli.n_test], y[:cli.n_test]
    X = np.ascontiguousarray(X)
    X_profile = data["X_train"][:cli.n_profile].astype(np.float32)
    hgq = run_args.precision == "hgq"
    # Python logits; computed before hgq_proxy, which modifies the HGQ model in place
    py_logits = np.asarray(model(X, training=False) if hgq
                           else model.predict(X, batch_size=8192, verbose=0), np.float64)
    out = {"run_id": result["run_id"], "config": result["config"], "n_test": int(len(X)),
           "python_val_loss": result.get("final_val_loss"), "evals": []}
    work = tempfile.mkdtemp(prefix="hpt_hls_", dir=os.environ.get("TMPDIR", "/tmp"))

    def emit(ev):
        out["evals"].append(ev)
        print(json.dumps(_brief(ev)), flush=True)

    try:
        if hgq:
            # HGQ: the proxy model carries the learned types; hls4ml's own predict on a subsample
            import hls4ml
            from .hls_export import HLS_CLOCK, HLS_PART
            macs_per_event = sum(int(np.prod(dense.kernel.shape)) for dense in model.dense_layers)
            n_hgq = int(np.clip(HLS4ML_MAC_PER_S * cli.hgq_seconds / macs_per_event, 2000, len(X)))
            proxy, notes = hgq_proxy(model, X_profile)
            cfg = hls4ml.utils.config_from_keras_model(proxy, granularity="name", backend="Vivado")
            cfg["Model"].update({"Strategy": "Latency", "ReuseFactor": 1})
            proxy_logits = np.asarray(proxy.predict(X[:n_hgq], batch_size=8192, verbose=0),
                                      np.float64).reshape(py_logits[:n_hgq].shape)
            t_eval = time.time()
            hls_model = hls4ml.converters.convert_from_keras_model(
                proxy, hls_config=cfg, output_dir=os.path.join(work, "hgq"), project_name="hpt_mlp",
                backend="Vivado", part=HLS_PART, clock_period=HLS_CLOCK, io_type="io_parallel")
            hls_model.compile()
            hls_logits = np.asarray(hls_model.predict(X[:n_hgq]), np.float64).reshape(proxy_logits.shape)
            ev = {"policy": "hgq_proxy", "weight_mode": "-", **notes,
                  **compare(py_logits[:n_hgq], hls_logits, y[:n_hgq], binary),
                  "proxy": compare(py_logits[:n_hgq], proxy_logits, y[:n_hgq], binary),
                  "hls_vs_proxy_max_abs": float(np.abs(hls_logits - proxy_logits).max()),
                  "seconds": time.time() - t_eval}
            emit(ev)
        else:
            layers = effective_layers(model)
            keras_model = keras_twin(layers, X.shape[1])
            twin_is_float_model = all(layer["act"] is None for layer in layers)
            if twin_is_float_model:      # FP32 / BitNet: the twin is the model without quantisers
                twin = np.asarray(keras_model.predict(X, batch_size=8192, verbose=0), np.float64)
                out["twin_vs_python_max_abs"] = float(np.abs(twin - py_logits).max())
                if layers[0]["bitnet"]:  # BitNet without its input quantiser (benchmark HLS path)
                    out["twin_vs_python"] = compare(py_logits, twin, y, binary)
            preacts = layer_preacts(keras_model, X_profile)
            ranges = [float(np.abs(z).max()) for z in preacts]
            out["layer_max_abs_z"] = ranges
            out["layer_rms_z"] = [float(np.sqrt(np.mean(z ** 2))) for z in preacts]
            out["macs"] = int(sum(layer["W"].size for layer in layers))
            # event counts for hls4ml's (slow) predict, from its time budgets
            n_hls = int(np.clip(HLS4ML_MAC_PER_S * cli.exact_seconds / out["macs"], 500, min(50000, len(X))))
            n_check = int(np.clip(HLS4ML_MAC_PER_S * cli.check_seconds / out["macs"], 200, min(20000, len(X))))
            seen = {}                    # config JSON -> "policy/weight_mode" first evaluated with it
            for policy in cli.policies.split(","):
                for weight_mode in cli.weight_modes.split(","):
                    cfg, notes = hls_config(keras_model, layers, policy, weight_mode, ranges)
                    if weight_mode != "fixed" and not notes["nonexact_weights"]:
                        continue                      # identical to "fixed" when every weight is exact
                    key = json.dumps(cfg, sort_keys=True, default=str)
                    if key in seen:                   # e.g. auto == standard when every tensor is typed
                        emit({"policy": policy, "weight_mode": weight_mode, "same_as": seen[key]})
                        continue
                    seen[key] = f"{policy}/{weight_mode}"
                    t_eval = time.time()
                    project_dir = os.path.join(work, f"{policy}_{weight_mode}")
                    hls_model = convert(keras_model, cfg, project_dir, compile=False)
                    if policy == "exact":             # 64-bit types: hls4ml itself, on a subsample
                        hls_model.compile()
                        hls_logits = np.asarray(hls_model.predict(X[:n_hls]), np.float64)
                        ev = {"policy": policy, "weight_mode": weight_mode, **notes,
                              **compare(py_logits[:n_hls], hls_logits, y[:n_hls], binary)}
                    else:
                        n_slow = truncating_products(hls_model)
                        n_emu = len(X) if n_slow == 0 else int(np.clip(cli.emu_budget / n_slow, 2000, len(X)))
                        stats = {}
                        hls_logits = emulate(hls_model, X[:n_emu], stats)
                        ev = {"policy": policy, "weight_mode": weight_mode, **notes,
                              **compare(py_logits[:n_emu], hls_logits, y[:n_emu], binary),
                              "overflow": stats}
                        if cli.check_policies == "all" or policy in cli.check_policies.split(","):
                            # cross-check the emulator against hls4ml's compiled C++ on the same events
                            hls_model.compile()
                            hls4ml_logits = np.asarray(hls_model.predict(X[:n_check]),
                                                       np.float64).reshape(hls_logits[:n_check].shape)
                            diff = float(np.abs(hls_logits[:n_check] - hls4ml_logits).max())
                            ev.update({"emu_vs_hls4ml_max_abs": diff, "n_check": n_check,
                                       "emu_vs_hls4ml_rel": diff / max(float(np.abs(hls4ml_logits).max()), 1e-9)})
                        if twin_is_float_model:
                            ev["twin_rmse"] = float(np.sqrt(np.mean(
                                (hls_logits - twin[:n_emu].reshape(hls_logits.shape)) ** 2)))
                    ev["types"] = {k: v["Precision"] for k, v in cfg["LayerName"].items()}
                    ev["seconds"] = time.time() - t_eval
                    emit(ev)
                    if not cli.keep_projects:
                        shutil.rmtree(project_dir, ignore_errors=True)
    finally:
        if not cli.keep_projects:
            shutil.rmtree(work, ignore_errors=True)
    out["wall_time_s"] = time.time() - t_start
    # default output: <results root>/hls_eval/ next to the run's sweep directory
    out_dir = cli.out_dir or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(cli.result))),
                                          "hls_eval")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, result["run_id"] + ".json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1, default=float)
    print("wrote", path)
    return path


if __name__ == "__main__":
    main()
