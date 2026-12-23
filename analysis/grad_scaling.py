"""Study 3: sizes of gradients, updates, activations and quantiser scales vs width (--diag runs).

Reads results/<sweep>/*.json (default sweep grad_scaling: runs trained with --diag, which log per-step
diagnostics in history["diag"]), cached as results/_cache/diag_<sweep>.pkl. Without results/<sweep>/
the cache is used if it exists (the summary CSV results/<sweep>.csv has no per-step diagnostics).
Question: do the measured per-layer quantities scale with width as the parametrisation predicts,
also under quantisation (e.g. does the fraction of quantised weights that change per step shrink
with width)?

python -m analysis.grad_scaling [--sweep grad_scaling] [--snaps early,epoch5]

Snapshots: "early" = mean over training steps 1-9, "epoch1" / "epoch5" = the first step after
epoch 1 / 5, "last" = the final step. For each (precision setting, arm) one set of log-log plots
vs width (curves = arms, columns = layers) and a table of fitted slopes d log(quantity) / d log D.
Reference slopes (Adam, muP hidden layer at fixed eta0): relative update ~ D^-1/2 for muP
(entries ~ D^-1/2, update ~ D^-1), ~ D^0 for SP and u-muP-style 1/sqrt(fan_in) LR.

Writes plots/grad_scaling/ (for a non-default --sweep, the folders and files below get the suffix _<sweep>,
e.g. <setting>_<sweep>/ and slopes_<sweep>.csv):
  <setting>/weights_vs_biases_<snap>.png   kernel / bias gradient and update RMS vs width
  <setting>/activations_<snap>.png         RMS of layer inputs h, dL/dh and dL/dz vs width
  <setting>/quantiser_<snap>.png           quantiser scale, code changes, HGQ bit-width variables
  slopes.csv                               slope per (setting, arm, snapshot, quantity, layer)
  summary.json                             the same slopes as {"setting|arm|snap|what|layer": slope}
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from . import style

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(PROJECT_DIR, "plots", "grad_scaling")
ARM_COLOR = dict(zip(["sp", "sp_sqrtD", "mup", "umup", "std_lecun", "std_glorot", "std_torch"],
                     style.CATEGORICAL))
LAYER_NAMES = ["input", "hidden 1", "hidden 2", "output"]
# per-variable quantities (kernel, bias, HGQ bit-width variables), logged as "<kind>.<quantity>"
VAR_Q = ["grad_rms", "upd_rms", "rel_upd", "val_rms"]
# per-layer quantities (activations, quantiser state), logged as "layer.<quantity>"
LAYER_Q = ["act_rms", "grad_act_rms", "grad_pre_rms", "scale_mean", "scale_rel_change",
           "code_change_frac", "bits_mean"]
CACHE_V = 1   # bump when the cached long-format table changes


def setting_label(c):
    """Precision setting of a run config: fp32 / hgq / bitnet_*, else "<precision>_<scale_mode>",
    with suffix _g<gamma> for a non-default muP hidden-LR exponent."""
    p = c["precision"]
    if p in ("fp32", "hgq") or p.startswith("bitnet"):
        return p
    return f"{p}_{c['scale_mode']}" + (f"_g{c['hidden_lr_exp']:g}" if c.get("hidden_lr_exp", 1.0) != 1.0 else "")


def snapshot_of(rec, spe, total):
    """Snapshot name of a diag record (spe = steps per epoch, total = total steps), or None to skip."""
    s = rec["step"]
    if 1 <= s <= 9:
        return "early"
    return {spe: "epoch1", 5 * spe: "epoch5", total - 1: "last"}.get(s)


def load(sweep):
    """Long-format table of the diag records: one row per (run, step, quantity, layer).

    Columns: setting, arm, width, seed, snap, step, what ("kernel.grad_rms", "layer.act_rms", ...),
    layer (index), value. Only steps that belong to a snapshot are kept. Raises FileNotFoundError if
    neither results/<sweep>/ nor a current cache exists.
    """
    res_dir = os.path.join(PROJECT_DIR, "results", sweep)
    cache = os.path.join(PROJECT_DIR, "results", "_cache", f"diag_{sweep}.pkl")
    have_raw = os.path.isdir(res_dir)
    if os.path.exists(cache) and (not have_raw or os.path.getmtime(cache) > os.path.getmtime(res_dir)):
        df = pd.read_pickle(cache)
        if df.attrs.get("v") == CACHE_V:
            return df
    if not have_raw:
        raise FileNotFoundError(
            f"{res_dir} not found and no cache {cache} (version {CACHE_V}): grad_scaling needs the raw run "
            f"JSONs (per-step diagnostics), which are not in git")
    rows = []
    for fname in os.listdir(res_dir):
        if not fname.endswith(".json"):
            continue
        with open(os.path.join(res_dir, fname)) as fh:
            run = json.load(fh)
        cfg = run["config"]
        base = {"setting": setting_label(cfg), "arm": cfg["arm"], "width": cfg["width"], "seed": cfg["seed"]}
        for rec in run["history"].get("diag", []):
            snap = snapshot_of(rec, run["steps_per_epoch"], run["total_steps"])
            if snap is None:
                continue
            for var in rec["vars"]:
                for quantity in VAR_Q:
                    rows.append({**base, "snap": snap, "step": rec["step"],
                                 "what": f"{var['kind']}.{quantity}", "layer": var["layer"],
                                 "value": var[quantity]})
            for layer in rec["layers"]:
                for quantity in LAYER_Q:
                    if layer.get(quantity) is not None:
                        rows.append({**base, "snap": snap, "step": rec["step"], "what": f"layer.{quantity}",
                                     "layer": layer["layer"], "value": layer[quantity]})
    df = pd.DataFrame(rows)
    df.attrs["v"] = CACHE_V
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    df.to_pickle(cache)
    return df


def aggregate(df):
    """Mean over steps within a snapshot, then over seeds (arithmetic: some quantities are exactly 0,
    e.g. the relative change of a power-of-two scale in most steps)."""
    df = df[np.isfinite(df.value)]
    per_seed = (df.groupby(["setting", "arm", "width", "seed", "snap", "what", "layer"]).value.mean()
                .reset_index())
    return per_seed.groupby(["setting", "arm", "width", "snap", "what", "layer"]).value.mean().reset_index()


def slopes(a):
    """Least-squares slope of log2(value) vs log2(width) for every curve of the aggregate() table `a`.

    Zero values are dropped (log undefined); curves with fewer than 3 positive widths are skipped.
    Returns columns setting, arm, snap, what, layer, slope.
    """
    rows = []
    for key, curve in a.groupby(["setting", "arm", "snap", "what", "layer"]):
        curve = curve[curve.value > 0]
        if len(curve) < 3:
            continue
        slope = np.polyfit(np.log2(curve.width), np.log2(curve.value), 1)[0]
        rows.append(dict(zip(["setting", "arm", "snap", "what", "layer"], key), slope=slope))
    return pd.DataFrame(rows)


def plot_grid(a, setting, snap, quantities, title, out):
    """Log-log grid (rows = quantities, columns = layers) of value vs width, one line per arm."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sel = a[(a.setting == setting) & (a.snap == snap)]
    quantities = [q for q in quantities if (sel.what == q).any()]
    if not quantities:
        return
    layers = sorted(layer for layer in sel.layer.unique() if layer >= 0)
    fig, axes = plt.subplots(len(quantities), len(layers), figsize=(2.8 * len(layers), 2.1 * len(quantities)),
                             squeeze=False, sharex=True)
    for row, quantity in enumerate(quantities):
        for col, layer in enumerate(layers):
            ax = axes[row, col]
            for arm in ARM_COLOR:
                line = (sel[(sel.what == quantity) & (sel.layer == layer) & (sel.arm == arm)]
                        .sort_values("width").dropna(subset=["value"]))
                if len(line):
                    ax.plot(line.width, line.value, marker="o", ms=3, color=ARM_COLOR[arm],
                            label=style.ARM_LABEL.get(arm, arm))
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            if row == 0:
                ax.set_title(LAYER_NAMES[layer] if layer < len(LAYER_NAMES) else f"layer {layer}")
            if col == 0:
                ax.set_ylabel(quantity.replace("layer.", ""), fontsize=7)
            if row == len(quantities) - 1:
                ax.set_xlabel("width D")
    axes[0, -1].legend(fontsize=6)
    fig.suptitle(f"{title} - {setting}, {snap}", fontsize=9)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="grad_scaling")
    ap.add_argument("--snaps", default="early,epoch5")
    args = ap.parse_args()
    style.apply()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    df = load(args.sweep)
    aggregated = aggregate(df)
    slope_table = slopes(aggregated)
    os.makedirs(OUT, exist_ok=True)
    out_tag = "" if args.sweep == "grad_scaling" else f"_{args.sweep}"
    slope_table.to_csv(os.path.join(OUT, f"slopes{out_tag}.csv"), index=False)
    # figure name -> (quantities, one row each; figure title)
    groups = {
        "weights_vs_biases": (["kernel.grad_rms", "bias.grad_rms", "kernel.rel_upd", "bias.upd_rms"],   # biases start at 0
                              "Gradient and relative update RMS, kernels vs biases"),
        "activations": (["layer.act_rms", "layer.grad_act_rms", "layer.grad_pre_rms"],
                        "Layer input h, dL/dh and dL/dz (RMS)"),
        "quantiser": (["layer.scale_mean", "layer.scale_rel_change", "layer.code_change_frac", "layer.bits_mean",
                       "kernel_bw.grad_rms", "kernel_bw.rel_upd", "activation_bw.grad_rms"],
                      "Quantiser scale / code changes / HGQ bit-width variables"),
    }
    for setting in sorted(aggregated.setting.unique()):
        setting_dir = os.path.join(OUT, setting + out_tag)
        os.makedirs(setting_dir, exist_ok=True)
        for snap in args.snaps.split(","):
            for name, (quantities, title) in groups.items():
                plot_grid(aggregated, setting, snap, quantities, title,
                          os.path.join(setting_dir, f"{name}_{snap}.png"))
        print("plots in", setting_dir)
    if slope_table.empty:
        print("too few widths for slopes yet")
        return
    # headline: hidden-layer slopes
    hidden_slopes = slope_table[(slope_table.layer == 1) & slope_table.what.isin(
        ["kernel.grad_rms", "kernel.rel_upd", "bias.rel_upd", "layer.code_change_frac", "layer.act_rms",
         "layer.scale_rel_change"])]
    for snap in args.snaps.split(","):
        pivot = hidden_slopes[hidden_slopes.snap == snap].pivot_table(index=["setting", "what"],
                                                                      columns="arm", values="slope")
        print(f"\nslope vs log2 D, hidden layer 1, {snap}:\n{pivot.round(2)}")
    summary = {f"{r.setting}|{r.arm}|{r.snap}|{r.what}|{r.layer}": round(r.slope, 3)
               for r in slope_table.itertuples()}
    with open(os.path.join(OUT, f"summary{out_tag}.json"), "w") as f:
        json.dump(summary, f, indent=0)


if __name__ == "__main__":
    main()
