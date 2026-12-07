"""u-muP with the paper's input-layer LR rule (eta / sqrt(fan_out), arm label "umup_fo") vs our default
u-muP (width-independent input LR, "umup") and muP.

Figures (plots/umup_fanout/):
  best_loss_vs_width.png        best val loss over the LR grid vs width, per precision setting
  quant_penalty_vs_width.png    best loss (quantised) - best loss (FP32) vs width
  scale_stats_vs_width.png      end-of-training hidden pre-activation RMS, max |bias| and activation
                                clipping fraction at each width's optimal LR (does u-muP stay at unit scale?)

Eta* transfer / breakdown widths for umup_fo are in analysis/finite_width.py (arm "umup_fo").

python -m analysis.umup_fanout
"""
import os

import numpy as np
import pandas as pd

from .analyze import PROJECT_DIR, collect, optimum_table

ARMS = ["mup", "umup", "umup_fo"]
SETTINGS = [("fp32", "latent"), ("fixed8", "latent"), ("fixed8", "auto"), ("fixed4", "latent"),
            ("fixed4", "auto")]
LR_SWEEPS = "phase1_fp32,phase2_fixed,phase5_small_width,phase6_umup_fanout"


def best_loss_table(df):
    m = df.groupby(["arm", "precision", "scale_mode", "width", "eta0"])["final_val_loss"].mean().reset_index()
    return m.groupby(["arm", "precision", "scale_mode", "width"])["final_val_loss"].min().reset_index()


def stats_at_optimum(df, opt):
    """Rows of runs (with final_stats) at the grid eta nearest to the fitted eta* of their group."""
    rows = []
    for _, o in opt.iterrows():
        g = df[(df.arm == o.arm) & (df.precision == o.precision) & (df.scale_mode == o.scale_mode) &
               (df.width == o.width)]
        if g.empty or not np.isfinite(o.eta_star):
            continue
        etas = np.sort(g.eta0.unique())
        e = etas[np.argmin(np.abs(np.log2(etas) - np.log2(o.eta_star)))]
        rows.append(g[g.eta0 == e])
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1", choices=["v1", "v2"])
    a = ap.parse_args()
    if a.version == "v2":
        lr_sweeps, stats_sweeps, name = ("v2_phase1_fp32,v2_phase2_fixed,v2_phase6_umup_fanout",
                                         "v2_phase6_umup_fanout,v2_scale_stats", "v2_umup_fanout")
    else:
        lr_sweeps, stats_sweeps, name = LR_SWEEPS, "phase6_umup_fanout,scale_stats", "umup_fanout"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import style
    style.apply()
    out_dir = os.path.join(PROJECT_DIR, "plots", name)
    os.makedirs(out_dir, exist_ok=True)
    df = collect(lr_sweeps)
    df = df[(df["tag"].fillna("") == "") & df.arm.isin(ARMS)]
    keep = pd.Series(False, index=df.index)
    for prec, mode in SETTINGS:
        keep |= (df.precision == prec) & ((df.scale_mode == mode) | (prec == "fp32"))
    df = df[keep]
    best = best_loss_table(df)
    best.to_csv(os.path.join(out_dir, "best_loss.csv"), index=False)
    col = {a: style.CATEGORICAL[style.ARM_ORDER.index(a)] for a in ARMS}

    # 1. best loss and 2. quantisation penalty vs width
    fp = best[best.precision == "fp32"].set_index(["arm", "width"])["final_val_loss"]
    for kind in ("best", "penalty"):
        sets = SETTINGS if kind == "best" else SETTINGS[1:]
        fig, axes = plt.subplots(1, len(sets), figsize=(3.9 * len(sets), 3.5), squeeze=False, sharey=True)
        for ax, (prec, mode) in zip(axes[0], sets):
            for a in ARMS:
                b = best[(best.arm == a) & (best.precision == prec) & (best.scale_mode == mode)].sort_values("width")
                if b.empty:
                    continue
                y = b.final_val_loss.values
                if kind == "penalty":
                    y = y - np.array([fp.get((a, w), np.nan) for w in b.width])
                ax.plot(b.width, y, marker="o", ms=4, color=col[a], label=style.ARM_LABEL[a])
            ax.set_xscale("log", base=2)
            ax.set_title("FP32" if prec == "fp32" else f"{prec}, scale '{mode}'")
            ax.set_xlabel("width D")
        if kind == "best":
            axes[0, 0].set_ylim(best.final_val_loss.min() - 0.003, 0.70)
        axes[0, 0].set_ylabel("best val loss over LR grid" if kind == "best"
                              else "best loss (quantised) − best loss (FP32)")
        axes[0, -1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        fig.suptitle("u-μP input-LR rule: best val loss vs width" if kind == "best" else
                     "Quantisation penalty vs width (lower is better)", fontsize=10)
        fig.tight_layout()
        path = os.path.join(out_dir, "best_loss_vs_width.png" if kind == "best" else "quant_penalty_vs_width.png")
        fig.savefig(path)
        plt.close(fig)
        print("saved", path)

    # 3. scale statistics at the optimum: umup_fo from its LR sweep, mup/umup from the scale_stats runs
    st = collect(stats_sweeps)
    st = st[st.arm.isin(ARMS) & st.precision.isin(["fp32", "fixed4"]) & (st.scale_mode == "latent")]
    if "pre_rms_1" not in st.columns:
        print("no final_stats yet")
        return
    opt = optimum_table(df[df.arm == "umup_fo"], ["arm", "width", "precision", "scale_mode"])
    at_opt = pd.concat([stats_at_optimum(st[st.tag == ""], opt), st[st.tag == "scale_stats"]],
                       ignore_index=True)
    at_opt["hidden_pre_rms"] = at_opt[["pre_rms_1", "pre_rms_2"]].mean(axis=1)
    at_opt["max_bias"] = at_opt[[c for c in at_opt.columns if c.startswith("b_absmax_")]].max(axis=1)
    clip_cols = [c for c in ("act_clip_0", "act_clip_1", "act_clip_2") if c in at_opt.columns]
    at_opt["act_clip"] = at_opt[clip_cols].mean(axis=1) if clip_cols else np.nan
    at_opt.to_csv(os.path.join(out_dir, "scale_stats_at_optimum.csv"), index=False)
    metrics = [("hidden_pre_rms", "hidden pre-activation RMS"), ("max_bias", "max |bias|"),
               ("act_clip", "fraction of activations clipped")]
    precs = ["fp32", "fixed4"]
    fig, axes = plt.subplots(len(precs), len(metrics), figsize=(4.3 * len(metrics), 3.2 * len(precs)),
                             squeeze=False, sharex=True)
    for r, prec in enumerate(precs):
        for c, (m, lab) in enumerate(metrics):
            ax = axes[r, c]
            for a in ARMS:
                g = at_opt[(at_opt.arm == a) & (at_opt.precision == prec)].groupby("width")[m].mean()
                if g.notna().any():
                    ax.plot(g.index, g.values, marker="o", ms=4, color=col[a], label=style.ARM_LABEL[a])
            ax.set_xscale("log", base=2)
            if m != "act_clip":
                ax.set_yscale("log")
            ax.set_title(f"{lab} ({prec})", fontsize=9)
            if r == len(precs) - 1:
                ax.set_xlabel("width D")
    axes[0, -1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("End-of-training scale at each width's optimal LR (unit scale = 1; clipping only when quantised)",
                 fontsize=10)
    fig.tight_layout()
    path = os.path.join(out_dir, "scale_stats_vs_width.png")
    fig.savefig(path)
    plt.close(fig)
    print("saved", path)
    with pd.option_context("display.width", 200):
        print(at_opt.groupby(["precision", "arm", "width"])[["hidden_pre_rms", "max_bias", "act_clip"]]
              .mean().round(3).to_string())


if __name__ == "__main__":
    main()
