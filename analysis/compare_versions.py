"""v1 (uncorrected) vs v2 (muP readout std 1/sqrt(d_base), Adam eps 1e-14), plus the FP32 muP ablation.

Figures and tables (plots/v2_comparison/):
  eta_star_v1_vs_v2.png    eta*(D) per setting, v2 solid / v1 dashed, colour = arm
  slopes.csv               slope of log2 eta* vs log2 D (D=32..2048 and D=4..2048), v1 and v2
  breakdown.csv            finite-width breakdown widths D_c / D_eta, v1 and v2
  ablation_mup_fp32.png    FP32 muP: eta*(D)/eta*(inf), penalty of using eta*(D=32), best loss vs D for
                           v1 (legacy readout, eps 1e-8), readout fix only, eps fix only, v2 (both)
  ablation_mup_fp32.csv

python -m analysis.compare_versions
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
ABLATION = [("v1 (legacy readout, ε 1e-8)", "legacy", 1e-8),
            ("readout fix only (ε 1e-8)", "base", 1e-8),
            ("ε fix only (legacy readout)", "legacy", 1e-14),
            ("v2 (readout fix, ε 1e-14)", "base", 1e-14)]
LARGE = (512, 1024, 2048)


def _clean(df):
    df = df[(df["tag"].fillna("") == "") & (df["arch"].fillna("mlp") == "mlp")].copy()
    df["adam_eps"] = df["adam_eps"].fillna(1e-8).astype(float)
    df["mup_readout"] = df["mup_readout"].fillna("legacy")
    return df


def load_version(v):
    fp = _clean(collect(VERSIONS[v]["fp32"]))
    q = _clean(collect(VERSIONS[v]["quant"]))
    return pd.concat([fp[fp.precision == "fp32"], q[q.precision != "fp32"]], ignore_index=True)


def slope(o, wmin):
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

    data = {v: load_version(v) for v in VERSIONS}
    opts = {v: optimum_table(d, ["arm", "width", "precision", "scale_mode"]) for v, d in data.items()}

    # ---- slopes and breakdown widths ----
    srows, brows = [], []
    for v, opt in opts.items():
        for (arm, prec, mode), o in opt.groupby(["arm", "precision", "scale_mode"]):
            if (prec, mode) not in SETTINGS:
                continue
            srows.append({"version": v, "arm": arm, "precision": prec, "scale_mode": mode,
                          "slope_32_2048": slope(o, 32), "slope_4_2048": slope(o, 4)})
        for prec, mode in SETTINGS:
            g = data[v][(data[v].precision == prec) & (data[v].scale_mode == mode)]
            if g.empty:
                continue
            tab, _ = analyse_setting(g, optimum_table(g, ["arm", "width"]))
            for arm, t in tab.groupby("arm"):
                brows.append({"version": v, "arm": arm, "precision": prec, "scale_mode": mode,
                              "D_c": t["D_c"].iloc[0], "D_eta": t["D_eta"].iloc[0]})
    sl = pd.DataFrame(srows)
    sl.to_csv(os.path.join(out_dir, "slopes.csv"), index=False)
    br = pd.DataFrame(brows)
    br.to_csv(os.path.join(out_dir, "breakdown.csv"), index=False)
    with pd.option_context("display.width", 200):
        print(sl.pivot_table(index=["precision", "scale_mode", "arm"], columns="version",
                             values=["slope_32_2048", "slope_4_2048"]).round(2).to_string())
        print(br.pivot_table(index=["precision", "scale_mode", "arm"], columns="version",
                             values=["D_c", "D_eta"]).to_string())

    # ---- eta* v1 vs v2 ----
    fig, axes = plt.subplots(1, len(SETTINGS), figsize=(3.9 * len(SETTINGS), 3.7), squeeze=False)
    for ax, (prec, mode) in zip(axes[0], SETTINGS):
        for arm in style.ARM_ORDER:
            c = style.CATEGORICAL[style.ARM_ORDER.index(arm)]
            for v, ls in (("v2", "-"), ("v1", "--")):
                o = opts[v]
                o = o[(o.arm == arm) & (o.precision == prec) & (o.scale_mode == mode)].sort_values("width")
                if o.empty:
                    continue
                ax.plot(o.width, o.eta_star, ls=ls, marker="o" if v == "v2" else None, ms=3.5, color=c,
                        alpha=1 if v == "v2" else 0.55, label=style.ARM_LABEL[arm] if v == "v2" else None)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=2)
        ax.set_title("FP32" if prec == "fp32" else f"{prec}, scale '{mode}'")
        ax.set_xlabel("width D")
    axes[0, 0].set_ylabel(r"optimal $\eta_0^*$")
    h, l = axes[0, 0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h += [Line2D([], [], color="#52514e", ls="-"), Line2D([], [], color="#52514e", ls="--")]
    l += ["v2 (corrected)", "v1"]
    axes[0, -1].legend(h, l, fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("Optimal LR vs width: v2 (μP readout std 1/√64, Adam ε 1e-14) vs v1", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "eta_star_v1_vs_v2.png"))
    plt.close(fig)

    # ---- FP32 muP ablation ----
    ab = _clean(collect("v2_ablation_fp32"))
    mup_all = pd.concat([data["v1"], data["v2"], ab], ignore_index=True)
    mup_all = mup_all[(mup_all.arm == "mup") & (mup_all.precision == "fp32")]
    rows, curves = [], {}
    for name, ro, eps in ABLATION:
        g = mup_all[(mup_all.mup_readout == ro) & np.isclose(mup_all.adam_eps, eps, rtol=1e-3, atol=0.0)]
        if g.empty:
            continue
        o = optimum_table(g, ["width"]).set_index("width").sort_index()
        eta_inf = float(np.exp(np.mean(np.log(o.loc[[w for w in LARGE if w in o.index], "eta_star"]))))
        means = g.groupby(["width", "eta0"])["final_val_loss"].mean().reset_index()
        for w, m in means.groupby("width"):
            etas = m.eta0.values
            e32 = etas[np.argmin(np.abs(np.log2(etas) - np.log2(o.loc[32, "eta_star"])))] if 32 in o.index else np.nan
            pen = m[m.eta0 == e32]["final_val_loss"].iloc[0] - m.final_val_loss.min() if np.isfinite(e32) else np.nan
            rows.append({"variant": name, "width": w, "eta_star": o.loc[w, "eta_star"],
                         "log2_ratio": np.log2(o.loc[w, "eta_star"] / eta_inf), "log2_std": o.loc[w, "log2_eta_star_std"],
                         "penalty_eta32": pen, "best_loss": m.final_val_loss.min()})
    abt = pd.DataFrame(rows)
    abt.to_csv(os.path.join(out_dir, "ablation_mup_fp32.csv"), index=False)
    if len(abt):
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), squeeze=False)
        for i, (name, _, _) in enumerate(ABLATION):
            t = abt[abt.variant == name].sort_values("width")
            if t.empty:
                continue
            c = style.CATEGORICAL[i]
            axes[0, 0].errorbar(t.width * (1 + 0.03 * (i - 1.5)), t.log2_ratio, yerr=t.log2_std.fillna(0),
                                marker="o", ms=4, capsize=2, color=c, label=name)
            axes[0, 1].plot(t.width, t.penalty_eta32, marker="o", ms=4, color=c, label=name)
            axes[0, 2].plot(t.width, t.best_loss, marker="o", ms=4, color=c, label=name)
        axes[0, 0].axhspan(-0.5, 0.5, color="#e4e3df", alpha=0.7, lw=0)
        axes[0, 0].set_ylabel(r"$\log_2(\eta^*(D)/\eta^*(\infty))$")
        axes[0, 1].axhline(0.002, color="#52514e", lw=0.8, ls=":")
        axes[0, 1].set_ylabel(r"val-loss penalty using $\eta^*(D{=}32)$")
        axes[0, 2].set_ylabel("best val loss")
        axes[0, 2].set_ylim(abt.best_loss.min() - 0.002, 0.70)
        for ax in axes[0]:
            ax.set_xscale("log", base=2)
            ax.set_xlabel("width D")
        axes[0, 0].legend(fontsize=7)
        fig.suptitle("FP32 μP ablation: which correction changes transfer?", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "ablation_mup_fp32.png"))
        plt.close(fig)
        with pd.option_context("display.width", 200):
            print(abt.pivot_table(index="width", columns="variant", values="log2_ratio").round(2).to_string())
            print(abt.pivot_table(index="width", columns="variant", values="penalty_eta32").round(4).to_string())
    print("saved to", out_dir)


if __name__ == "__main__":
    main()
