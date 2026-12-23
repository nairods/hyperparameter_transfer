"""Depth transfer (phase7_depth): does the optimal LR carry over across 1..32 residual blocks (width 128)?

Question: muP fixes width transfer; does the LR also transfer across depth, and is the depth-muP rule
needed for that?

Variants: SP and muP without depth scaling (residual branches added with multiplier 1), and muP / u-muP
with the depth-muP rule (branch multiplier and block LR x sqrt(L_base/L), L_base = 2). FP32 and fixed4.
Sweep: phase7_depth by default (e.g. v2 settings: --sweep v2_phase7_depth --name v2_depth).

Figures (plots/<name>/, default plots/depth/):
  curves_<precision>.png         val loss vs eta0, one curve per depth, one panel per variant
  eta_star_vs_depth.png          fitted eta* vs depth (log-log, slope in legend), per precision
  transfer_penalty_vs_depth.png  val-loss penalty when using the eta* tuned at L=2 at depth L
  best_loss_vs_depth.png         best val loss vs depth (does depth help?)
Tables: optimum.csv (eta* per variant, depth, precision), penalty.csv (see penalty_table).

Run: python -m analysis.depth [--sweep phase7_depth] [--name depth]
"""
import os

import numpy as np
import pandas as pd

from .analyze import PROJECT_DIR, collect, optimum_table

# (arm, depth_scaling) pairs; depth_scaling "sqrt" = depth-muP
VARIANTS = [("sp", "none"), ("mup", "none"), ("mup", "sqrt"), ("umup", "sqrt")]
VLABEL = {("sp", "none"): "SP (no depth scaling)", ("mup", "none"): r"$\mu$P (no depth scaling)",
          ("mup", "sqrt"): r"$\mu$P + depth-$\mu$P ($1/\sqrt{L}$)",
          ("umup", "sqrt"): r"u-$\mu$P + depth-$\mu$P ($1/\sqrt{L}$)"}
SOURCE_DEPTH = 2   # depth at which the LR is "tuned" before transferring it to other depths


def load(sweep="phase7_depth"):
    """analyze.collect(sweep) plus variant = (arm, depth_scaling) and variant_name = "<arm>_<depth_scaling>"."""
    df = collect(sweep)
    df["variant"] = list(zip(df.arm, df.depth_scaling.fillna("none")))
    df["variant_name"] = df["variant"].map(lambda v: f"{v[0]}_{v[1]}")
    return df


def penalty_table(df, opt):
    """Cost of reusing the eta* tuned at SOURCE_DEPTH at every other depth.

    Returns one row per (variant_name, precision, depth) with columns penalty (seed-mean loss at the grid
    LR nearest to eta*(L=SOURCE_DEPTH) minus the best grid loss at that depth; NaN if eta*(L=SOURCE_DEPTH)
    is NaN) and best_loss.
    """
    rows = []
    for (variant_name, prec), group in df.groupby(["variant_name", "precision"]):
        optima = opt[(opt.variant_name == variant_name) & (opt.precision == prec)].set_index("depth")
        if SOURCE_DEPTH not in optima.index:
            continue
        eta_src = optima.loc[SOURCE_DEPTH, "eta_star"]
        means = group.groupby(["depth", "eta0"])["final_val_loss"].mean().reset_index()
        for depth, depth_means in means.groupby("depth"):
            etas = depth_means.eta0.values
            penalty = np.nan   # a NaN eta_src would make argmin pick the smallest LR
            if np.isfinite(eta_src):
                nearest_eta = etas[np.argmin(np.abs(np.log2(etas) - np.log2(eta_src)))]
                penalty = (depth_means[depth_means.eta0 == nearest_eta]["final_val_loss"].iloc[0]
                           - depth_means["final_val_loss"].min())
            rows.append({"variant_name": variant_name, "precision": prec, "depth": depth,
                         "penalty": penalty,
                         "best_loss": depth_means["final_val_loss"].min()})
    return pd.DataFrame(rows)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", default="phase7_depth")
    parser.add_argument("--name", default="depth", help="output folder under plots/")
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import style
    style.apply()
    out_dir = os.path.join(PROJECT_DIR, "plots", args.name)
    os.makedirs(out_dir, exist_ok=True)
    df = load(args.sweep)
    opt = optimum_table(df, ["variant_name", "depth", "precision"])
    opt.to_csv(os.path.join(out_dir, "optimum.csv"), index=False)
    penalties = penalty_table(df, opt)
    penalties.to_csv(os.path.join(out_dir, "penalty.csv"), index=False)
    precs = [p for p in style.PRECISION_ORDER if p in set(df.precision)]
    depths = sorted(df.depth.unique())
    depth_color = style.width_colors(depths)
    variant_color = {f"{arm}_{scaling}": style.CATEGORICAL[i] for i, (arm, scaling) in enumerate(VARIANTS)}
    variant_label = {f"{arm}_{scaling}": VLABEL[(arm, scaling)] for arm, scaling in VARIANTS}

    # 1. transfer curves
    for prec in precs:
        sub = df[df.precision == prec]
        lowest_loss = sub["final_val_loss"].dropna().min()
        fig, axes = plt.subplots(1, len(VARIANTS), figsize=(3.9 * len(VARIANTS), 3.5), squeeze=False,
                                 sharey=True)
        for ax, (arm, scaling) in zip(axes[0], VARIANTS):
            variant_name = f"{arm}_{scaling}"
            for depth in depths:
                stats = (sub[(sub.variant_name == variant_name) & (sub.depth == depth)]
                         .groupby("eta0")["final_val_loss"].agg(["mean", "min", "max"]))
                if stats.empty:
                    continue
                ax.plot(stats.index, stats["mean"], marker="o", ms=3.5, color=depth_color[depth],
                        label=f"L={depth}")
                ax.fill_between(stats.index, stats["min"], stats["max"], color=depth_color[depth], alpha=0.12,
                                lw=0)
                optimum = opt[(opt.variant_name == variant_name) & (opt.depth == depth)
                              & (opt.precision == prec)]
                if len(optimum) and np.isfinite(optimum.eta_star.iloc[0]):
                    ax.axvline(optimum.eta_star.iloc[0], color=depth_color[depth], lw=0.8, ls=":")
            ax.set_xscale("log", base=2)
            ax.set_ylim(lowest_loss - 0.003, lowest_loss + 0.08)
            ax.set_title(VLABEL[(arm, scaling)], fontsize=9)
            ax.set_xlabel(r"base learning rate $\eta_0$")
        axes[0, 0].set_ylabel("final val loss")
        axes[0, -1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        fig.suptitle(f"Depth transfer: residual MLP, width 128, L residual blocks ({prec})", fontsize=10)
        fig.tight_layout()
        path = os.path.join(out_dir, f"curves_{prec}.png")
        fig.savefig(path)
        plt.close(fig)
        print("saved", path)

    # 2. eta* vs depth, 3. penalty vs depth, 4. best loss vs depth
    for kind in ("eta_star", "penalty", "best_loss"):
        fig, axes = plt.subplots(1, len(precs), figsize=(5.2 * len(precs), 3.7), squeeze=False)
        for ax, prec in zip(axes[0], precs):
            has_finite = False   # a panel without finite penalties cannot take the log x axis + axhline
            for arm, scaling in VARIANTS:
                variant_name = f"{arm}_{scaling}"
                if kind == "eta_star":
                    optima = (opt[(opt.variant_name == variant_name) & (opt.precision == prec)]
                              .sort_values("depth"))
                    finite = np.isfinite(optima.eta_star.values)
                    # depth-transfer slope: exponent b in eta* ~ L^b (0 = perfect transfer)
                    slope = (np.polyfit(np.log2(optima.depth.values[finite]),
                                        np.log2(optima.eta_star.values[finite]), 1)[0]
                             if finite.sum() >= 2 else np.nan)
                    log2_std = optima.log2_eta_star_std.fillna(0).values   # bootstrap std of log2 eta*
                    y = optima.eta_star.values
                    ax.errorbar(optima.depth, y, yerr=[y - y * 2 ** -log2_std, y * 2 ** log2_std - y],
                                marker="o", capsize=2, color=variant_color[variant_name],
                                label=f"{variant_label[variant_name]} (slope {slope:+.2f})")
                    ax.set_yscale("log", base=2)
                    ax.set_ylabel(r"optimal $\eta_0^*$")
                else:
                    variant_penalties = penalties[(penalties.variant_name == variant_name)
                                                  & (penalties.precision == prec)].sort_values("depth")
                    if len(variant_penalties) and variant_penalties[kind].isna().all():
                        continue   # e.g. eta*(L=2) is NaN: an all-NaN line breaks the log axis
                    has_finite = has_finite or bool(variant_penalties[kind].notna().any())
                    ax.plot(variant_penalties.depth, variant_penalties[kind], marker="o",
                            color=variant_color[variant_name], label=variant_label[variant_name])
                    ax.set_ylabel("val-loss penalty using $\\eta^*(L=2)$" if kind == "penalty"
                                  else "best val loss over the LR grid")
            if kind == "penalty" and has_finite:
                ax.axhline(0.002, color="#52514e", lw=0.8, ls=":")
            ax.set_xscale("log", base=2)
            ax.set_xlabel("number of residual blocks L")
            ax.set_title(prec)
            ax.legend(fontsize=7)
        title = {"eta_star": "Optimal LR vs depth (width 128)",
                 "penalty": f"Cost of reusing the LR tuned at L={SOURCE_DEPTH} (dotted: 0.002)",
                 "best_loss": "Best achievable val loss vs depth"}[kind]
        fig.suptitle(title, fontsize=10)
        fig.tight_layout()
        path = os.path.join(out_dir, f"{kind}_vs_depth.png" if kind != "penalty" else "transfer_penalty_vs_depth.png")
        fig.savefig(path)
        plt.close(fig)
        print("saved", path)
    with pd.option_context("display.width", 200):
        print(opt.pivot_table(index=["precision", "depth"], columns="variant_name", values="eta_star")
              .to_string(float_format=lambda v: f"{v:.3g}"))
        print(penalties.pivot_table(index=["precision", "depth"], columns="variant_name", values="penalty")
              .to_string(float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
