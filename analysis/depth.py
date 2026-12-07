"""Depth transfer (phase7_depth): residual MLP at width 128 with L = 1..32 residual blocks.

Variants: SP and muP without depth scaling (residual branches added with multiplier 1), and muP / u-muP
with the depth-muP rule (branch multiplier and block LR x sqrt(L_base/L), L_base = 2).

Figures (plots/depth/):
  curves_<precision>.png         val loss vs eta0, one curve per depth, one panel per variant
  eta_star_vs_depth.png          fitted eta* vs depth (log-log, slope in legend), per precision
  transfer_penalty_vs_depth.png  val-loss penalty when using the eta* tuned at L=2 at depth L
  best_loss_vs_depth.png         best val loss vs depth (does depth help?)

python -m analysis.depth
"""
import os

import numpy as np
import pandas as pd

from .analyze import PROJECT_DIR, collect, optimum_table

VARIANTS = [("sp", "none"), ("mup", "none"), ("mup", "sqrt"), ("umup", "sqrt")]
VLABEL = {("sp", "none"): "SP (no depth scaling)", ("mup", "none"): r"$\mu$P (no depth scaling)",
          ("mup", "sqrt"): r"$\mu$P + depth-$\mu$P ($1/\sqrt{L}$)",
          ("umup", "sqrt"): r"u-$\mu$P + depth-$\mu$P ($1/\sqrt{L}$)"}
SOURCE_DEPTH = 2


def load(sweep="phase7_depth"):
    df = collect(sweep)
    df["variant"] = list(zip(df.arm, df.depth_scaling.fillna("none")))
    df["variant_name"] = df["variant"].map(lambda v: f"{v[0]}_{v[1]}")
    return df


def penalty_table(df, opt):
    rows = []
    for (vname, prec), g in df.groupby(["variant_name", "precision"]):
        o = opt[(opt.variant_name == vname) & (opt.precision == prec)].set_index("depth")
        if SOURCE_DEPTH not in o.index:
            continue
        e_src = o.loc[SOURCE_DEPTH, "eta_star"]
        means = g.groupby(["depth", "eta0"])["final_val_loss"].mean().reset_index()
        for L, m in means.groupby("depth"):
            etas = m.eta0.values
            e = etas[np.argmin(np.abs(np.log2(etas) - np.log2(e_src)))]
            rows.append({"variant_name": vname, "precision": prec, "depth": L,
                         "penalty": m[m.eta0 == e]["final_val_loss"].iloc[0] - m["final_val_loss"].min(),
                         "best_loss": m["final_val_loss"].min()})
    return pd.DataFrame(rows)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="phase7_depth")
    ap.add_argument("--name", default="depth", help="output folder under plots/")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import style
    style.apply()
    out_dir = os.path.join(PROJECT_DIR, "plots", a.name)
    os.makedirs(out_dir, exist_ok=True)
    df = load(a.sweep)
    opt = optimum_table(df, ["variant_name", "depth", "precision"])
    opt.to_csv(os.path.join(out_dir, "optimum.csv"), index=False)
    pen = penalty_table(df, opt)
    pen.to_csv(os.path.join(out_dir, "penalty.csv"), index=False)
    precs = [p for p in style.PRECISION_ORDER if p in set(df.precision)]
    depths = sorted(df.depth.unique())
    dcol = style.width_colors(depths)
    vcol = {f"{a}_{d}": style.CATEGORICAL[i] for i, (a, d) in enumerate(VARIANTS)}
    vname_label = {f"{a}_{d}": VLABEL[(a, d)] for a, d in VARIANTS}

    # 1. transfer curves
    for prec in precs:
        sub = df[df.precision == prec]
        fin = sub["final_val_loss"].dropna()
        lo = fin.min()
        fig, axes = plt.subplots(1, len(VARIANTS), figsize=(3.9 * len(VARIANTS), 3.5), squeeze=False,
                                 sharey=True)
        for ax, (a, d) in zip(axes[0], VARIANTS):
            vn = f"{a}_{d}"
            for L in depths:
                s = sub[(sub.variant_name == vn) & (sub.depth == L)].groupby("eta0")["final_val_loss"] \
                    .agg(["mean", "min", "max"])
                if s.empty:
                    continue
                ax.plot(s.index, s["mean"], marker="o", ms=3.5, color=dcol[L], label=f"L={L}")
                ax.fill_between(s.index, s["min"], s["max"], color=dcol[L], alpha=0.12, lw=0)
                o = opt[(opt.variant_name == vn) & (opt.depth == L) & (opt.precision == prec)]
                if len(o) and np.isfinite(o.eta_star.iloc[0]):
                    ax.axvline(o.eta_star.iloc[0], color=dcol[L], lw=0.8, ls=":")
            ax.set_xscale("log", base=2)
            ax.set_ylim(lo - 0.003, lo + 0.08)
            ax.set_title(VLABEL[(a, d)], fontsize=9)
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
            for a, d in VARIANTS:
                vn = f"{a}_{d}"
                if kind == "eta_star":
                    o = opt[(opt.variant_name == vn) & (opt.precision == prec)].sort_values("depth")
                    ok = np.isfinite(o.eta_star.values)
                    slope = (np.polyfit(np.log2(o.depth.values[ok]), np.log2(o.eta_star.values[ok]), 1)[0]
                             if ok.sum() >= 2 else np.nan)
                    sd = o.log2_eta_star_std.fillna(0).values
                    y = o.eta_star.values
                    ax.errorbar(o.depth, y, yerr=[y - y * 2 ** -sd, y * 2 ** sd - y], marker="o", capsize=2,
                                color=vcol[vn], label=f"{vname_label[vn]} (slope {slope:+.2f})")
                    ax.set_yscale("log", base=2)
                    ax.set_ylabel(r"optimal $\eta_0^*$")
                else:
                    t = pen[(pen.variant_name == vn) & (pen.precision == prec)].sort_values("depth")
                    ax.plot(t.depth, t[kind], marker="o", color=vcol[vn], label=vname_label[vn])
                    ax.set_ylabel("val-loss penalty using $\\eta^*(L=2)$" if kind == "penalty"
                                  else "best val loss over the LR grid")
            if kind == "penalty":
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
        print(pen.pivot_table(index=["precision", "depth"], columns="variant_name", values="penalty")
              .to_string(float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
