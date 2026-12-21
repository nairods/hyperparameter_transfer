"""Python vs hls4ml predictions of one trained run (study 6).

python -m hpt.hls_eval --result results/<sweep>/<run>.json [--weights W.h5]
                       [--policies exact,auto,standard,default16,scan12,...] [--weight-modes fixed,float]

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
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def eff_at_rate(scores, y, rate_khz=10.0):
    scores = np.asarray(scores, np.float64)
    bg = np.sort(scores[y == 0])[::-1]
    allowed = int(np.floor(rate_khz / MINBIAS_RATE_KHZ * len(bg)))
    thr = np.nextafter(bg[allowed], np.inf) if allowed < len(bg) else -np.inf
    return float(np.mean(scores[y == 1] >= thr))


def metrics(logits, y, binary):
    from sklearn.metrics import roc_auc_score
    logits = np.asarray(logits, np.float64)
    if binary:
        z = logits.reshape(-1)
        p1 = 1 / (1 + np.exp(-z))
        loss = float(np.mean(np.logaddexp(0, z) - y * z))
        return {"loss": loss, "acc": float(np.mean((z > 0) == (y == 1))),
                "auc": float(roc_auc_score(y, z)), "eff_10khz": eff_at_rate(p1, y), "cls": (z > 0).astype(int)}
    p = softmax(logits)
    loss = float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))))
    onehot = np.eye(p.shape[1])[y]
    return {"loss": loss, "acc": float(np.mean(p.argmax(1) == y)),
            "auc": float(roc_auc_score(onehot, p, average="macro")), "cls": p.argmax(1)}


def compare(sw, hw, y, binary):
    """Python logits sw vs HLS logits hw on the same events."""
    hw = np.asarray(hw, np.float64).reshape(sw.shape)
    a, b = metrics(sw, y, binary), metrics(hw, y, binary)
    out = {f"py_{k}": v for k, v in a.items() if k != "cls"}
    out.update({f"hls_{k}": v for k, v in b.items() if k != "cls"})
    for k in a:
        if k != "cls":
            out[f"delta_{k}"] = b[k] - a[k]
    out["class_agreement"] = float(np.mean(a["cls"] == b["cls"]))
    out["logit_rmse"] = float(np.sqrt(np.mean((hw - sw) ** 2)))
    out["logit_max_abs"] = float(np.abs(hw - sw).max())
    out["gate_pass"] = bool(abs(out["delta_auc"]) <= 0.005 and out["class_agreement"] >= 0.99)
    out["n_events"] = int(len(y))
    return out


def _brief(ev):
    return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in ev.items()
            if k in ("policy", "weight_mode", "n_events", "delta_auc", "delta_acc", "delta_loss",
                     "class_agreement", "logit_rmse", "gate_pass", "emu_vs_hls4ml_rel", "seconds",
                     "same_as", "nonexact_weights")}


def main(argv=None):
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
    a = ap.parse_args(argv)
    t0 = time.time()
    from .data import load
    from .fixed_emu import emulate, truncating_products
    args, model, r = load_trained(a.result, a.weights)
    d = load(a.data or args.data)
    perm = np.random.default_rng(12345).permutation(len(d["X_test"]))
    X, y = d["X_test"][perm].astype(np.float32), d["y_test"][perm]
    binary = args.task != "multiclass"
    if binary:
        classes = [str(c) for c in d["classes"]]
        y = np.isin(y, [classes.index(c) for c in ("w", "z", "t")]).astype(np.int64)
    if a.n_test:
        X, y = X[:a.n_test], y[:a.n_test]
    X = np.ascontiguousarray(X)
    Xprof = d["X_train"][:a.n_profile].astype(np.float32)
    hgq = args.precision == "hgq"
    sw = np.asarray(model(X, training=False) if hgq else model.predict(X, batch_size=8192, verbose=0),
                    np.float64)
    out = {"run_id": r["run_id"], "config": r["config"], "n_test": int(len(X)),
           "python_val_loss": r.get("final_val_loss"), "evals": []}
    work = tempfile.mkdtemp(prefix="hpt_hls_", dir=os.environ.get("TMPDIR", "/tmp"))

    def emit(ev):
        out["evals"].append(ev)
        print(json.dumps(_brief(ev)), flush=True)

    try:
        if hgq:
            import hls4ml
            from .hls_export import HLS_CLOCK, HLS_PART
            mac = sum(int(np.prod(l.kernel.shape)) for l in model.dense_layers)
            n = int(np.clip(HLS4ML_MAC_PER_S * a.hgq_seconds / mac, 2000, len(X)))
            proxy, notes = hgq_proxy(model, Xprof)
            cfg = hls4ml.utils.config_from_keras_model(proxy, granularity="name", backend="Vivado")
            cfg["Model"].update({"Strategy": "Latency", "ReuseFactor": 1})
            pr = np.asarray(proxy.predict(X[:n], batch_size=8192, verbose=0), np.float64).reshape(sw[:n].shape)
            t1 = time.time()
            hm = hls4ml.converters.convert_from_keras_model(
                proxy, hls_config=cfg, output_dir=os.path.join(work, "hgq"), project_name="hpt_mlp",
                backend="Vivado", part=HLS_PART, clock_period=HLS_CLOCK, io_type="io_parallel")
            hm.compile()
            hw = np.asarray(hm.predict(X[:n]), np.float64).reshape(pr.shape)
            ev = {"policy": "hgq_proxy", "weight_mode": "-", **notes, **compare(sw[:n], hw, y[:n], binary),
                  "proxy": compare(sw[:n], pr, y[:n], binary),
                  "hls_vs_proxy_max_abs": float(np.abs(hw - pr).max()), "seconds": time.time() - t1}
            emit(ev)
        else:
            layers = effective_layers(model)
            km = keras_twin(layers, X.shape[1])
            twin_is_float_model = all(L["act"] is None for L in layers)
            if twin_is_float_model:      # FP32 / BitNet: the twin is the model without quantisers
                twin = np.asarray(km.predict(X, batch_size=8192, verbose=0), np.float64)
                out["twin_vs_python_max_abs"] = float(np.abs(twin - sw).max())
                if layers[0]["bitnet"]:  # BitNet without its input quantiser (benchmark HLS path)
                    out["twin_vs_python"] = compare(sw, twin, y, binary)
            zs = layer_preacts(km, Xprof)
            ranges = [float(np.abs(z).max()) for z in zs]
            out["layer_max_abs_z"] = ranges
            out["layer_rms_z"] = [float(np.sqrt(np.mean(z ** 2))) for z in zs]
            out["macs"] = int(sum(L["W"].size for L in layers))
            n_hls = int(np.clip(HLS4ML_MAC_PER_S * a.exact_seconds / out["macs"], 500, min(50000, len(X))))
            n_chk = int(np.clip(HLS4ML_MAC_PER_S * a.check_seconds / out["macs"], 200, min(20000, len(X))))
            seen = {}
            for policy in a.policies.split(","):
                for wm in a.weight_modes.split(","):
                    cfg, notes = hls_config(km, layers, policy, wm, ranges)
                    if wm != "fixed" and not notes["nonexact_weights"]:
                        continue                      # identical to "fixed" when every weight is exact
                    key = json.dumps(cfg, sort_keys=True, default=str)
                    if key in seen:                   # e.g. auto == standard when every tensor is typed
                        emit({"policy": policy, "weight_mode": wm, "same_as": seen[key]})
                        continue
                    seen[key] = f"{policy}/{wm}"
                    t1 = time.time()
                    pdir = os.path.join(work, f"{policy}_{wm}")
                    hm = convert(km, cfg, pdir, compile=False)
                    if policy == "exact":             # 64-bit types: hls4ml itself, on a subsample
                        hm.compile()
                        hw = np.asarray(hm.predict(X[:n_hls]), np.float64)
                        ev = {"policy": policy, "weight_mode": wm, **notes,
                              **compare(sw[:n_hls], hw, y[:n_hls], binary)}
                    else:
                        slow = truncating_products(hm)
                        n = len(X) if slow == 0 else int(np.clip(a.emu_budget / slow, 2000, len(X)))
                        stats = {}
                        hw = emulate(hm, X[:n], stats)
                        ev = {"policy": policy, "weight_mode": wm, **notes, **compare(sw[:n], hw, y[:n], binary),
                              "overflow": stats}
                        if a.check_policies == "all" or policy in a.check_policies.split(","):
                            hm.compile()
                            hc = np.asarray(hm.predict(X[:n_chk]), np.float64).reshape(hw[:n_chk].shape)
                            diff = float(np.abs(hw[:n_chk] - hc).max())
                            ev.update({"emu_vs_hls4ml_max_abs": diff, "n_check": n_chk,
                                       "emu_vs_hls4ml_rel": diff / max(float(np.abs(hc).max()), 1e-9)})
                        if twin_is_float_model:
                            ev["twin_rmse"] = float(np.sqrt(np.mean((hw - twin[:n].reshape(hw.shape)) ** 2)))
                    ev["types"] = {k: v["Precision"] for k, v in cfg["LayerName"].items()}
                    ev["seconds"] = time.time() - t1
                    emit(ev)
                    if not a.keep_projects:
                        shutil.rmtree(pdir, ignore_errors=True)
    finally:
        if not a.keep_projects:
            shutil.rmtree(work, ignore_errors=True)
    out["wall_time_s"] = time.time() - t0
    od = a.out_dir or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(a.result))), "hls_eval")
    os.makedirs(od, exist_ok=True)
    path = os.path.join(od, r["run_id"] + ".json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1, default=float)
    print("wrote", path)
    return path


if __name__ == "__main__":
    main()
