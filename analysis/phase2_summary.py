"""Phase 2 summary figures: width transfer of eta* at fixed precision, and weight transition rates.

Question (Q2): when the network is quantised, does eta* still stay flat in width for muP / u-muP, and
how often do the quantised hidden weights flip at each width's optimal LR?

1. eta* vs width, one panel per (precision, scale_mode), FP32 (phase1) as dashed reference.
2. Hidden-layer transition rate (fraction of quantised weights changing per step) vs width,
   measured at each width's own optimal LR (nearest grid point).

Sweeps: --sweep (default phase2_fixed; comma-separated sweeps are merged) and --fp32 (default phase1_fp32;
only its precision "fp32" runs are used).
Outputs (plots/<name>/, default plots/<sweep>/):
  optimum_all.csv, summary_eta_star_vs_width.png, summary_transition_rate_vs_width.png
The table of eta* slopes (log2 eta* vs log2 D) per setting and arm is printed.

Run: python -m analysis.phase2_summary
     python -m analysis.phase2_summary --sweep phase3_precision,phase4_extreme,phase5_small_width \\
         --precisions ternary,binary --fp32 phase1_fp32,phase5_small_width --name phase4_extreme
"""
import argparse
import os

import numpy as np
import pandas as pd

from .analyze import PROJECT_DIR, collect, optimum_table


def nearest_eta_rows(df, opt, keys):
    """Rows of df at the grid eta closest to the fitted eta* of their (keys) group."""
    out = []
    for _, optimum in opt.iterrows():
        group = df
        for key in keys:
            group = group[group[key] == optimum[key]]
        if group.empty or not np.isfinite(optimum["eta_star"]):
            continue
        etas = np.sort(group["eta0"].unique())
        nearest_eta = etas[np.argmin(np.abs(np.log2(etas) - np.log2(optimum["eta_star"])))]
        out.append(group[group["eta0"] == nearest_eta])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", default="phase2_fixed")
    parser.add_argument("--fp32", default="phase1_fp32")
    parser.add_argument("--precisions", default=None, help="comma-separated filter, e.g. ternary,binary")
    parser.add_argument("--arms", default="sp,mup,umup")
    parser.add_argument("--name", default=None, help="output folder under plots/ (default: --sweep)")
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import style
    style.apply()
    out_dir = os.path.join(PROJECT_DIR, "plots", args.name or args.sweep)
    os.makedirs(out_dir, exist_ok=True)

    df = collect(args.sweep)
    # plain LR grid only: no tagged runs (extra seeds etc.) and no residual / tapered architectures
    df = df[(df["tag"].fillna("") == "") & (df["arch"].fillna("mlp") == "mlp")
            & df.arm.isin(args.arms.split(","))]
    if args.precisions:
        df = df[df.precision.isin(args.precisions.split(","))]
    fp32_runs = collect(args.fp32)
    fp32_runs = fp32_runs[fp32_runs.precision == "fp32"]   # e.g. phase5_small_width also has quantised runs
    arms = [x for x in style.ARM_ORDER if x in set(df.arm)]
    keys = ["arm", "width", "precision", "scale_mode"]
    opt = optimum_table(df, keys)
    opt_fp32 = optimum_table(fp32_runs[fp32_runs.arm.isin(arms)], ["arm", "width"])
    opt.to_csv(os.path.join(out_dir, "optimum_all.csv"), index=False)

    # ---- 1. eta* vs width ----
    precs = [x for x in style.PRECISION_ORDER if x in set(df.precision)]
    modes = sorted(df.scale_mode.unique())
    fig, axes = plt.subplots(len(precs), len(modes), figsize=(5.2 * len(modes), 3.6 * len(precs)),
                             sharex=True, squeeze=False)
    slopes = []
    for row_idx, prec in enumerate(precs):
        for col_idx, mode in enumerate(modes):
            ax = axes[row_idx, col_idx]
            for arm in arms:
                color = style.arm_color(arm)
                fp32_optima = opt_fp32[opt_fp32.arm == arm].sort_values("width")
                ax.plot(fp32_optima.width, fp32_optima.eta_star, ls="--", lw=1.2, color=color, alpha=0.6)
                optima = opt[(opt.arm == arm) & (opt.precision == prec) & (opt.scale_mode == mode)]
                optima = optima.sort_values("width")
                finite = np.isfinite(optima.eta_star.values)
                # width-transfer slope: exponent b in eta* ~ D^b (0 = perfect transfer)
                slope = (np.polyfit(np.log2(optima.width.values[finite]),
                                    np.log2(optima.eta_star.values[finite]), 1)[0]
                         if finite.sum() >= 2 else np.nan)
                slopes.append({"arm": arm, "precision": prec, "scale_mode": mode, "slope": slope})
                log2_std = optima.log2_eta_star_std.fillna(0).values   # bootstrap std of log2 eta*
                y = optima.eta_star.values
                ax.errorbar(optima.width, y, yerr=[y - y * 2 ** -log2_std, y * 2 ** log2_std - y], marker="o",
                            capsize=2, color=color, label=f"{style.ARM_LABEL[arm]} (slope {slope:+.2f})")
            ax.set_xscale("log", base=2)
            ax.set_yscale("log", base=2)
            ax.set_title(f"{prec}, scale mode '{mode}'")
            if col_idx == 0:
                ax.set_ylabel(r"optimal $\eta_0^*$")
            if row_idx == len(precs) - 1:
                ax.set_xlabel("width D")
            ax.legend(fontsize=7, loc="lower left")
    fig.suptitle("Optimal LR vs width at fixed precision (solid); FP32 reference (dashed)", fontsize=10)
    fig.tight_layout()
    path = os.path.join(out_dir, "summary_eta_star_vs_width.png")
    fig.savefig(path)
    plt.close(fig)
    print("saved", path)
    slope_table = pd.DataFrame(slopes)
    print(slope_table.pivot_table(index=["precision", "scale_mode"], columns="arm", values="slope")
          .to_string(float_format=lambda v: f"{v:+.2f}"))

    # ---- 2. transition rate at eta* vs width ----
    at_opt = nearest_eta_rows(df, opt, keys)
    # columns "tr@<start step>:<layer>" (see analyze.collect): mean transition rate in a window from <start>
    tr_cols = [c for c in at_opt.columns if c.startswith("tr@") and "hidden" in c]
    if not tr_cols:
        print("no transition-rate columns")
        return
    window_starts = sorted({int(c.split("@")[1].split(":")[0]) for c in tr_cols})
    mid = window_starts[len(window_starts) // 2]   # use the middle window of training
    cols_mid = [c for c in tr_cols if c.startswith(f"tr@{mid}:")]
    at_opt["tr_hidden_mid"] = at_opt[cols_mid].mean(axis=1)
    fig, axes = plt.subplots(len(precs), len(modes), figsize=(5.2 * len(modes), 3.4 * len(precs)),
                             sharex=True, squeeze=False)
    for row_idx, prec in enumerate(precs):
        for col_idx, mode in enumerate(modes):
            ax = axes[row_idx, col_idx]
            for arm in arms:
                runs = at_opt[(at_opt.arm == arm) & (at_opt.precision == prec) & (at_opt.scale_mode == mode)]
                per_width = runs.groupby("width")["tr_hidden_mid"].mean()
                ax.plot(per_width.index, per_width.values, marker="o",
                        color=style.arm_color(arm), label=style.ARM_LABEL[arm])
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_title(f"{prec}, scale mode '{mode}'")
            if col_idx == 0:
                ax.set_ylabel("hidden-layer transition rate\n(fraction of weights changing / step)")
            if row_idx == len(precs) - 1:
                ax.set_xlabel("width D")
            ax.legend(fontsize=7)
    fig.suptitle(f"Weight transition rate at each width's optimal LR (window at step {mid})", fontsize=10)
    fig.tight_layout()
    path = os.path.join(out_dir, "summary_transition_rate_vs_width.png")
    fig.savefig(path)
    plt.close(fig)
    print("saved", path)


if __name__ == "__main__":
    main()
