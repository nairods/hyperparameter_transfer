"""Study 3: sizes of gradients, updates, activations and quantiser scales vs width (--diag runs).

python -m analysis.grad_scaling [--sweep grad_scaling]

Snapshots: "early" = mean over training steps 1-9, "epoch1" / "epoch5" = the first step after
epoch 1 / 5, "last" = the final step. For each (precision setting, arm) one set of log-log plots
vs width (curves = arms, columns = layers) and a table of fitted slopes d log(quantity) / d log D.
Reference slopes (Adam, muP hidden layer at fixed eta0): relative update ~ D^-1/2 for muP
(entries ~ D^-1/2, update ~ D^-1), ~ D^0 for SP and u-muP-style 1/sqrt(fan_in) LR.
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
VAR_Q = ["grad_rms", "upd_rms", "rel_upd", "val_rms"]
LAYER_Q = ["act_rms", "grad_act_rms", "grad_pre_rms", "scale_mean", "scale_rel_change",
           "code_change_frac", "bits_mean"]
CACHE_V = 1


def setting_label(c):
    p = c["precision"]
    if p in ("fp32", "hgq") or p.startswith("bitnet"):
        return p
    return f"{p}_{c['scale_mode']}" + (f"_g{c['hidden_lr_exp']:g}" if c.get("hidden_lr_exp", 1.0) != 1.0 else "")


def snapshot_of(rec, spe, total):
    s = rec["step"]
    if 1 <= s <= 9:
        return "early"
    return {spe: "epoch1", 5 * spe: "epoch5", total - 1: "last"}.get(s)


def load(sweep):
    d = os.path.join(PROJECT_DIR, "results", sweep)
    cache = os.path.join(PROJECT_DIR, "results", "_cache", f"diag_{sweep}.pkl")
    if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(d):
        df = pd.read_pickle(cache)
        if df.attrs.get("v") == CACHE_V:
            return df
    rows = []
    for f in os.listdir(d):
        if not f.endswith(".json"):
            continue
        r = json.load(open(os.path.join(d, f)))
        c = r["config"]
        base = {"setting": setting_label(c), "arm": c["arm"], "width": c["width"], "seed": c["seed"]}
        for rec in r["history"].get("diag", []):
            snap = snapshot_of(rec, r["steps_per_epoch"], r["total_steps"])
            if snap is None:
                continue
            for v in rec["vars"]:
                for q in VAR_Q:
                    rows.append({**base, "snap": snap, "step": rec["step"], "what": f"{v['kind']}.{q}",
                                 "layer": v["layer"], "value": v[q]})
            for l in rec["layers"]:
                for q in LAYER_Q:
                    if l.get(q) is not None:
                        rows.append({**base, "snap": snap, "step": rec["step"], "what": f"layer.{q}",
                                     "layer": l["layer"], "value": l[q]})
    df = pd.DataFrame(rows)
    df.attrs["v"] = CACHE_V
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    df.to_pickle(cache)
    return df


def aggregate(df):
    """Mean over steps within a snapshot, then over seeds (arithmetic: some quantities are exactly 0,
    e.g. the relative change of a power-of-two scale in most steps)."""
    df = df[np.isfinite(df.value)]
    g = df.groupby(["setting", "arm", "width", "seed", "snap", "what", "layer"]).value.mean().reset_index()
    return g.groupby(["setting", "arm", "width", "snap", "what", "layer"]).value.mean().reset_index()


def slopes(a):
    rows = []
    for key, g in a.groupby(["setting", "arm", "snap", "what", "layer"]):
        g = g[g.value > 0]
        if len(g) < 3:
            continue
        k = np.polyfit(np.log2(g.width), np.log2(g.value), 1)[0]
        rows.append(dict(zip(["setting", "arm", "snap", "what", "layer"], key), slope=k))
    return pd.DataFrame(rows)


def plot_grid(a, setting, snap, quantities, title, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = a[(a.setting == setting) & (a.snap == snap)]
    quantities = [q for q in quantities if (g.what == q).any()]
    if not quantities:
        return
    layers = sorted(l for l in g.layer.unique() if l >= 0)
    fig, axes = plt.subplots(len(quantities), len(layers), figsize=(2.8 * len(layers), 2.1 * len(quantities)),
                             squeeze=False, sharex=True)
    for r, q in enumerate(quantities):
        for c, li in enumerate(layers):
            ax = axes[r, c]
            for arm in ARM_COLOR:
                d = g[(g.what == q) & (g.layer == li) & (g.arm == arm)].sort_values("width").dropna(subset=["value"])
                if len(d):
                    ax.plot(d.width, d.value, marker="o", ms=3, color=ARM_COLOR[arm],
                            label=style.ARM_LABEL.get(arm, arm))
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            if r == 0:
                ax.set_title(LAYER_NAMES[li] if li < len(LAYER_NAMES) else f"layer {li}")
            if c == 0:
                ax.set_ylabel(q.replace("layer.", ""), fontsize=7)
            if r == len(quantities) - 1:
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
    a = aggregate(df)
    sl = slopes(a)
    os.makedirs(OUT, exist_ok=True)
    out_tag = "" if args.sweep == "grad_scaling" else f"_{args.sweep}"
    sl.to_csv(os.path.join(OUT, f"slopes{out_tag}.csv"), index=False)
    groups = {
        "weights_vs_biases": (["kernel.grad_rms", "bias.grad_rms", "kernel.rel_upd", "bias.upd_rms"],   # biases start at 0
                              "Gradient and relative update RMS, kernels vs biases"),
        "activations": (["layer.act_rms", "layer.grad_act_rms", "layer.grad_pre_rms"],
                        "Layer input h, dL/dh and dL/dz (RMS)"),
        "quantiser": (["layer.scale_mean", "layer.scale_rel_change", "layer.code_change_frac", "layer.bits_mean",
                       "kernel_bw.grad_rms", "kernel_bw.rel_upd", "activation_bw.grad_rms"],
                      "Quantiser scale / code changes / HGQ bit-width variables"),
    }
    for setting in sorted(a.setting.unique()):
        d = os.path.join(OUT, setting + out_tag)
        os.makedirs(d, exist_ok=True)
        for snap in args.snaps.split(","):
            for name, (qs, title) in groups.items():
                plot_grid(a, setting, snap, qs, title, os.path.join(d, f"{name}_{snap}.png"))
        print("plots in", d)
    if sl.empty:
        print("too few widths for slopes yet")
        return
    # headline: hidden-layer slopes
    key = sl[(sl.layer == 1) & sl.what.isin(["kernel.grad_rms", "kernel.rel_upd", "bias.rel_upd",
                                              "layer.code_change_frac", "layer.act_rms", "layer.scale_rel_change"])]
    for snap in args.snaps.split(","):
        p = key[key.snap == snap].pivot_table(index=["setting", "what"], columns="arm", values="slope")
        print(f"\nslope vs log2 D, hidden layer 1, {snap}:\n{p.round(2)}")
    summary = {f"{r.setting}|{r.arm}|{r.snap}|{r.what}|{r.layer}": round(r.slope, 3) for r in sl.itertuples()}
    with open(os.path.join(OUT, f"summary{out_tag}.json"), "w") as f:
        json.dump(summary, f, indent=0)


if __name__ == "__main__":
    main()
