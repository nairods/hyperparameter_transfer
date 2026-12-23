"""v1 vs v2 settings (muP readout std 1/sqrt(d_base), Adam eps 1e-14), plus the FP32 muP ablation.

Question: after correcting the muP readout initialisation and Adam's epsilon (v2), do the v1 conclusions
on width transfer (eta* slopes, finite-width breakdown) still hold, and which of the two corrections
changes what?

Sweeps: v1 = phase1_fp32, phase2_fixed, phase5_small_width; v2 = v2_phase1_fp32, v2_phase2_fixed;
ablation = v2_ablation_fp32 (one correction at a time, muP FP32 only).

Figures and tables (plots/v2_comparison/):
  eta_star_v1_vs_v2.png    eta*(D) per setting, v2 solid / v1 dashed, colour = arm
  slopes.csv               slope of log2 eta* vs log2 D (D=32..2048 and D=4..2048), v1 and v2
  breakdown.csv            finite-width breakdown widths D_c / D_eta, v1 and v2
  ablation_mup_fp32.png    FP32 muP: eta*(D)/eta*(inf), penalty of using eta*(D=32), best loss vs D for
                           v1 (legacy readout, eps 1e-8), readout fix only, eps fix only, v2 (both)
  ablation_mup_fp32.csv

Run: python -m analysis.compare_versions
"""
import os

import numpy as np
import pandas as pd

from .analyze import PROJECT_DIR, collect, optimum_table
from .finite_width import analyse_setting

SETTINGS = [("fp32", "latent"), ("fixed8", "latent"), ("fixed8", "auto"), ("fixed4", "latent"),
            ("fixed4", "auto")]
VERSIONS = {
    "v1": {"fp32": "phase1_fp32,phase5_small_width", "quant": "phase2_fixed,phase5_small_width"},
    "v2": {"fp32": "v2_phase1_fp32", "quant": "v2_phase2_fixed"},
}
# (label, mup_readout, adam_eps) of the four ablation variants
ABLATION = [("v1 (legacy readout, ε 1e-8)", "legacy", 1e-8),
            ("readout fix only (ε 1e-8)", "base", 1e-8),
            ("ε fix only (legacy readout)", "legacy", 1e-14),
            ("v2 (readout fix, ε 1e-14)", "base", 1e-14)]
LARGE = (512, 1024, 2048)   # widths whose geometric-mean eta* stands in for eta*(D -> infinity)


def _clean(df):
    """Untagged plain-MLP runs, with the v1 defaults (eps 1e-8, legacy readout) filled in for old runs."""
    df = df[(df["tag"].fillna("") == "") & (df["arch"].fillna("mlp") == "mlp")].copy()
    df["adam_eps"] = df["adam_eps"].fillna(1e-8).astype(float)
    df["mup_readout"] = df["mup_readout"].fillna("legacy")
    return df


def load_version(v):
    """All runs of version `v` ("v1" or "v2"): FP32 rows from its FP32 sweeps, quantised from the others."""
    fp32_runs = _clean(collect(VERSIONS[v]["fp32"]))
    quant_runs = _clean(collect(VERSIONS[v]["quant"]))
    return pd.concat([fp32_runs[fp32_runs.precision == "fp32"], quant_runs[quant_runs.precision != "fp32"]],
                     ignore_index=True)


def slope(o, wmin):
    """Slope of log2 eta* vs log2 D over the widths >= wmin of optimum table `o` (NaN if < 3 points)."""
    o = o[(o.width >= wmin) & np.isfinite(o.eta_star)].sort_values("width")
    return np.polyfit(np.log2(o.width), np.log2(o.eta_star), 1)[0] if len(o) >= 3 else np.nan


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import style
    style.apply()
    out_dir = os.path.join(PROJECT_DIR, "plots", "v2_comparison")
    os.makedirs(out_dir, exist_ok=True)

    data = {version: load_version(version) for version in VERSIONS}
    opts = {version: optimum_table(runs, ["arm", "width", "precision", "scale_mode"])
            for version, runs in data.items()}

    # ---- slopes and breakdown widths ----
    slope_rows, breakdown_rows = [], []
    for version, opt in opts.items():
        for (arm, prec, mode), optima in opt.groupby(["arm", "precision", "scale_mode"]):
            if (prec, mode) not in SETTINGS:
                continue
            slope_rows.append({"version": version, "arm": arm, "precision": prec, "scale_mode": mode,
                               "slope_32_2048": slope(optima, 32), "slope_4_2048": slope(optima, 4)})
        for prec, mode in SETTINGS:
            setting_runs = data[version][(data[version].precision == prec) & (data[version].scale_mode == mode)]
            if setting_runs.empty:
                continue
            # finite_width.analyse_setting gives the breakdown widths D_c / D_eta per arm
            breakdown, _ = analyse_setting(setting_runs, optimum_table(setting_runs, ["arm", "width"]))
            for arm, arm_breakdown in breakdown.groupby("arm"):
                breakdown_rows.append({"version": version, "arm": arm, "precision": prec, "scale_mode": mode,
                                       "D_c": arm_breakdown["D_c"].iloc[0],
                                       "D_eta": arm_breakdown["D_eta"].iloc[0]})
    slope_table = pd.DataFrame(slope_rows)
    slope_table.to_csv(os.path.join(out_dir, "slopes.csv"), index=False)
    breakdown_table = pd.DataFrame(breakdown_rows)
    breakdown_table.to_csv(os.path.join(out_dir, "breakdown.csv"), index=False)
    with pd.option_context("display.width", 200):
        print(slope_table.pivot_table(index=["precision", "scale_mode", "arm"], columns="version",
                                      values=["slope_32_2048", "slope_4_2048"]).round(2).to_string())
        print(breakdown_table.pivot_table(index=["precision", "scale_mode", "arm"], columns="version",
                                          values=["D_c", "D_eta"]).to_string())

    # ---- eta* v1 vs v2 ----
    fig, axes = plt.subplots(1, len(SETTINGS), figsize=(3.9 * len(SETTINGS), 3.7), squeeze=False)
    for ax, (prec, mode) in zip(axes[0], SETTINGS):
        for arm in style.ARM_ORDER:
            color = style.arm_color(arm)
            for version, ls in (("v2", "-"), ("v1", "--")):
                optima = opts[version]
                optima = optima[(optima.arm == arm) & (optima.precision == prec)
                                & (optima.scale_mode == mode)].sort_values("width")
                if optima.empty:
                    continue
                ax.plot(optima.width, optima.eta_star, ls=ls, marker="o" if version == "v2" else None, ms=3.5,
                        color=color, alpha=1 if version == "v2" else 0.55,
                        label=style.ARM_LABEL[arm] if version == "v2" else None)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=2)
        ax.set_title("FP32" if prec == "fp32" else f"{prec}, scale '{mode}'")
        ax.set_xlabel("width D")
    axes[0, 0].set_ylabel(r"optimal $\eta_0^*$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    handles += [Line2D([], [], color="#52514e", ls="-"), Line2D([], [], color="#52514e", ls="--")]
    labels += ["v2 (corrected)", "v1"]
    axes[0, -1].legend(handles, labels, fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("Optimal LR vs width: v2 (μP readout std 1/√64, Adam ε 1e-14) vs v1", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "eta_star_v1_vs_v2.png"))
    plt.close(fig)

    # ---- FP32 muP ablation ----
    # the four variants come from v1 (legacy, 1e-8), v2 (base, 1e-14) and the ablation sweep (the mixed two)
    ablation_runs = _clean(collect("v2_ablation_fp32"))
    mup_all = pd.concat([data["v1"], data["v2"], ablation_runs], ignore_index=True)
    mup_all = mup_all[(mup_all.arm == "mup") & (mup_all.precision == "fp32")]
    rows = []
    for name, readout, eps in ABLATION:
        variant_runs = mup_all[(mup_all.mup_readout == readout)
                               & np.isclose(mup_all.adam_eps, eps, rtol=1e-3, atol=0.0)]
        if variant_runs.empty:
            continue
        optima = optimum_table(variant_runs, ["width"]).set_index("width").sort_index()
        # eta*(infinity) := geometric mean of eta* over the LARGE widths
        large_widths = [w for w in LARGE if w in optima.index]
        eta_inf = float(np.exp(np.mean(np.log(optima.loc[large_widths, "eta_star"]))))
        means = variant_runs.groupby(["width", "eta0"])["final_val_loss"].mean().reset_index()
        # eta*(D=32); NaN if missing or not fitted (then no penalty: argmin would pick the smallest LR)
        eta_32 = optima.loc[32, "eta_star"] if 32 in optima.index else np.nan
        for width, width_means in means.groupby("width"):
            etas = width_means.eta0.values
            # grid LR nearest to eta*(D=32), and the loss penalty of using it at this width
            eta_from_32 = (etas[np.argmin(np.abs(np.log2(etas) - np.log2(eta_32)))]
                           if np.isfinite(eta_32) else np.nan)
            penalty = (width_means[width_means.eta0 == eta_from_32]["final_val_loss"].iloc[0]
                       - width_means.final_val_loss.min() if np.isfinite(eta_from_32) else np.nan)
            rows.append({"variant": name, "width": width, "eta_star": optima.loc[width, "eta_star"],
                         "log2_ratio": np.log2(optima.loc[width, "eta_star"] / eta_inf),
                         "log2_std": optima.loc[width, "log2_eta_star_std"],
                         "penalty_eta32": penalty, "best_loss": width_means.final_val_loss.min()})
    ablation_table = pd.DataFrame(rows)
    ablation_table.to_csv(os.path.join(out_dir, "ablation_mup_fp32.csv"), index=False)
    if len(ablation_table):
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), squeeze=False)
        for i, (name, _, _) in enumerate(ABLATION):
            variant_table = ablation_table[ablation_table.variant == name].sort_values("width")
            if variant_table.empty:
                continue
            color = style.CATEGORICAL[i]
            axes[0, 0].errorbar(variant_table.width * (1 + 0.03 * (i - 1.5)), variant_table.log2_ratio,
                                yerr=variant_table.log2_std.fillna(0),
                                marker="o", ms=4, capsize=2, color=color, label=name)
            axes[0, 1].plot(variant_table.width, variant_table.penalty_eta32, marker="o", ms=4, color=color,
                            label=name)
            axes[0, 2].plot(variant_table.width, variant_table.best_loss, marker="o", ms=4, color=color,
                            label=name)
        axes[0, 0].axhspan(-0.5, 0.5, color="#e4e3df", alpha=0.7, lw=0)   # +-half an octave band
        axes[0, 0].set_ylabel(r"$\log_2(\eta^*(D)/\eta^*(\infty))$")
        axes[0, 1].axhline(0.002, color="#52514e", lw=0.8, ls=":")
        axes[0, 1].set_ylabel(r"val-loss penalty using $\eta^*(D{=}32)$")
        axes[0, 2].set_ylabel("best val loss")
        axes[0, 2].set_ylim(ablation_table.best_loss.min() - 0.002, 0.70)
        for ax in axes[0]:
            ax.set_xscale("log", base=2)
            ax.set_xlabel("width D")
        axes[0, 0].legend(fontsize=7)
        fig.suptitle("FP32 μP ablation: which correction changes transfer?", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "ablation_mup_fp32.png"))
        plt.close(fig)
        with pd.option_context("display.width", 200):
            print(ablation_table.pivot_table(index="width", columns="variant", values="log2_ratio")
                  .round(2).to_string())
            print(ablation_table.pivot_table(index="width", columns="variant", values="penalty_eta32")
                  .round(4).to_string())
    print("saved to", out_dir)


if __name__ == "__main__":
    main()
