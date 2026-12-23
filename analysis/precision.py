"""Q1: transfer of the learning rate from FP32 to quantised (QAT) networks at fixed width.

Question: if eta* is tuned on the FP32 network, how far is it from the optimum of the same network
trained with QKeras QAT (fixed8/6/4/2, ternary, binary), and how much loss does reusing it cost?

Combines several sweeps (default phase1_fp32, phase2_fixed, phase3_precision; widths 64 and 512). The FP32
rows are reused as the baseline for every quantiser scale_mode.

Outputs (plots/<tag>/, default plots/q1/):
  precision_transfer.csv        per (arm, width, scale_mode, precision): eta*, eta*/eta*(FP32), best loss,
                                loss at the FP32 eta*, degradation (see fp32_transfer)
  curves_D<width>_<mode>.png    val loss vs eta0, one curve per precision, one panel per arm
  eta_ratio_vs_precision.png    eta*(precision) / eta*(FP32) per arm and width

Run: python -m analysis.precision --sweeps phase1_fp32,phase2_fixed,phase3_precision --widths 64,512
"""
import argparse
import math
import os

import numpy as np
import pandas as pd

from .analyze import PROJECT_DIR, collect, optimum_table


def load(sweeps, widths, arms):
    """Runs of `sweeps` restricted to `widths` and `arms`; FP32 rows copied once per quantised scale_mode."""
    df = pd.concat([collect(s) for s in sweeps], ignore_index=True)
    df = df[df["width"].isin(widths) & df["arm"].isin(arms)]
    fp32_runs = df[df["precision"] == "fp32"]
    quant_runs = df[df["precision"] != "fp32"]
    parts = [quant_runs]
    # the FP32 baseline has no scale mode: copy it into every scale_mode group so groupbys find it
    for mode in sorted(quant_runs["scale_mode"].unique()):
        parts.append(fp32_runs.assign(scale_mode=mode))
    return pd.concat(parts, ignore_index=True)


def fp32_transfer(df, opt):
    """Loss when using the FP32 eta* (nearest grid point) in each precision, minus that precision's best.

    Returns one row per (arm, width, scale_mode, precision) with columns eta_star, eta_ratio_vs_fp32,
    loss_best (best seed-mean grid loss), loss_at_fp32_eta and degradation = loss_at_fp32_eta - loss_best.
    If the FP32 eta* is NaN (no finite FP32 loss on the grid), eta_ratio_vs_fp32, loss_at_fp32_eta and
    degradation are NaN.
    """
    rows = []
    for (arm, width, mode), group in df.groupby(["arm", "width", "scale_mode"]):
        fp32_optimum = opt[(opt.arm == arm) & (opt.width == width) & (opt.scale_mode == mode) &
                           (opt.precision == "fp32")]
        if fp32_optimum.empty:
            continue
        eta_fp32 = fp32_optimum["eta_star"].iloc[0]
        for prec, prec_runs in group.groupby("precision"):
            mean_loss = prec_runs.groupby("eta0")["final_val_loss"].mean()   # indexed by eta0
            # (a NaN eta_fp32 would make argmin pick the smallest LR: no penalty then)
            loss_at_fp32_eta = np.nan
            if np.isfinite(eta_fp32):
                nearest = np.argmin(np.abs(np.log2(mean_loss.index.values) - math.log2(eta_fp32)))
                loss_at_fp32_eta = mean_loss.values[nearest]
            optimum = opt[(opt.arm == arm) & (opt.width == width) & (opt.scale_mode == mode) &
                          (opt.precision == prec)]
            rows.append({"arm": arm, "width": width, "scale_mode": mode, "precision": prec,
                         "eta_star": optimum["eta_star"].iloc[0] if len(optimum) else np.nan,
                         "eta_ratio_vs_fp32": ((optimum["eta_star"].iloc[0] / eta_fp32) if len(optimum)
                                               else np.nan),
                         "loss_best": np.nanmin(mean_loss.values),
                         "loss_at_fp32_eta": loss_at_fp32_eta,
                         "degradation": loss_at_fp32_eta - np.nanmin(mean_loss.values)})
    return pd.DataFrame(rows)


def plot(df, opt, width, mode, out):
    """LR curves at one width and scale mode: one panel per arm, one curve per precision; saved to `out`."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import style
    style.apply()
    sub = df[(df.width == width) & (df.scale_mode == mode)]
    arms = [a for a in style.ARM_ORDER if a in set(sub.arm)]
    precs = [p for p in style.PRECISION_ORDER if p in set(sub.precision)]
    colors = style.precision_colors(precs)
    fig, axes = plt.subplots(1, len(arms), figsize=(3.8 * len(arms), 3.5), squeeze=False)
    for ax, arm in zip(axes[0], arms):
        arm_runs = sub[sub.arm == arm]
        lowest_loss = arm_runs["final_val_loss"].min()
        for prec in precs:
            stats = (arm_runs[arm_runs.precision == prec].groupby("eta0")["final_val_loss"]
                     .agg(["mean", "min", "max"]))
            if stats.empty:
                continue
            ax.plot(stats.index, stats["mean"], marker="o", ms=3.5, color=colors[prec], label=prec)
            ax.fill_between(stats.index, stats["min"], stats["max"], color=colors[prec], alpha=0.12, lw=0)
            optimum = opt[(opt.arm == arm) & (opt.width == width) & (opt.scale_mode == mode)
                          & (opt.precision == prec)]
            if len(optimum) and np.isfinite(optimum.eta_star.iloc[0]):
                ax.axvline(optimum.eta_star.iloc[0], color=colors[prec], lw=0.8, ls=":")
        ax.set_xscale("log", base=2)
        ax.set_ylim(lowest_loss - 0.005, lowest_loss + 0.2)
        ax.set_title(style.ARM_LABEL[arm])
        ax.set_xlabel(r"base learning rate $\eta_0$")
    axes[0, 0].set_ylabel("final val loss")
    axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    fig.suptitle(f"Precision transfer at D={width}, weight scale mode '{mode}'", fontsize=10)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print("saved", out)


def plot_ratio(tab, out):
    """eta*(precision) / eta*(FP32) vs precision (one panel per scale mode) from fp32_transfer's table."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import style
    style.apply()
    precs = [p for p in style.PRECISION_ORDER if p in set(tab.precision)]
    modes = sorted(tab.scale_mode.unique())
    fig, axes = plt.subplots(1, len(modes), figsize=(5 * len(modes), 3.6), sharey=True, squeeze=False)
    for ax, mode in zip(axes[0], modes):
        for arm in style.ARM_ORDER:
            # line style distinguishes the widths (up to three)
            for width, ls in zip(sorted(tab.width.unique()), ["-", "--", ":"]):
                rows = tab[(tab.arm == arm) & (tab.width == width) & (tab.scale_mode == mode)]
                if rows.empty:
                    continue
                rows = rows.set_index("precision").reindex(precs)
                ax.plot(range(len(precs)), rows["eta_ratio_vs_fp32"], marker="o", ls=ls,
                        color=style.arm_color(arm),
                        label=f"{style.ARM_LABEL[arm]}, D={width}")
        ax.axhline(1.0, color="#52514e", lw=0.8)
        ax.set_yscale("log", base=2)
        ax.set_xticks(range(len(precs)), precs, rotation=30)
        ax.set_title(f"scale mode '{mode}'")
    axes[0, 0].set_ylabel(r"$\eta_0^*(\mathrm{precision}) / \eta_0^*(\mathrm{fp32})$")
    axes[0, -1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print("saved", out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweeps", default="phase1_fp32,phase2_fixed,phase3_precision")
    parser.add_argument("--widths", default="64,512")
    parser.add_argument("--arms", default="sp,mup,umup")
    parser.add_argument("--tag", default="q1")
    args = parser.parse_args()
    widths = [int(w) for w in args.widths.split(",")]
    df = load(args.sweeps.split(","), widths, args.arms.split(","))
    opt = optimum_table(df, ["arm", "width", "scale_mode", "precision"])
    tab = fp32_transfer(df, opt)
    out_dir = os.path.join(PROJECT_DIR, "plots", args.tag)
    os.makedirs(out_dir, exist_ok=True)
    tab.to_csv(os.path.join(out_dir, "precision_transfer.csv"), index=False)
    with pd.option_context("display.width", 200):
        print(tab.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    for width in widths:
        for mode in sorted(df.scale_mode.unique()):
            plot(df, opt, width, mode, os.path.join(out_dir, f"curves_D{width}_{mode}.png"))
    plot_ratio(tab, os.path.join(out_dir, "eta_ratio_vs_precision.png"))


if __name__ == "__main__":
    main()
