"""Fixed-point weight formats re-picked per width vs frozen at the D=64 choice (v2 settings).

Variants per (arm, precision), widths 32..2048:
  frozen   latent format chosen once from the D=64 init weights and kept for every width (v2_phase2_fixed)
  mse      latent format re-picked per width: MSE-optimal power of two for that width's trained FP32 weights
  max      latent format re-picked per width: smallest power of two covering max |w| of the trained weights
  auto     QKeras alpha="auto_po2": per-neuron power-of-two scale recomputed every step (v2_phase2_fixed)
Activation and bias ranges are the same (init-based) in all latent variants.

Outputs (plots/v2_latent_repick/):
  eta_star_vs_width.png, best_loss_vs_width.png, quant_penalty_vs_width.png
  summary.csv            slope of eta*, penalty of eta*(D=32) at D=2048, best loss / quant penalty at 2048
  chosen_formats.csv     integer bits (log2 s) per layer and width for each rule, from the calibration files
  chosen_formats.png

python -m analysis.latent_repick
"""
import os

import numpy as np
import pandas as pd

from .analyze import PROJECT_DIR, collect, optimum_table

ARMS = ["sp", "mup", "umup"]
PRECS = ["fixed8", "fixed4"]
WIDTHS = [32, 64, 128, 256, 512, 1024, 2048]
VARIANTS = ["frozen", "mse", "max", "auto"]
VLABEL = {"frozen": "latent, frozen at D=64 format", "mse": "latent, re-picked per width (MSE)",
          "max": "latent, re-picked per width (no overflow)", "auto": "auto_po2 (per neuron, every step)"}
VSTYLE = {"frozen": ("#52514e", "-"), "mse": ("#2a78d6", "-"), "max": ("#eb6834", "-"), "auto": ("#1baf7a", "--")}


def load():
    base = collect("v2_phase2_fixed")
    base = base[(base.tag.fillna("") == "") & base.arm.isin(ARMS) & base.precision.isin(PRECS)
                & base.width.isin(WIDTHS)].copy()
    base["variant"] = np.where(base.scale_mode == "auto", "auto", "frozen")
    rep = collect("v2_latent_repick")
    rep = rep[rep.arm.isin(ARMS) & rep.width.isin(WIDTHS)].copy()
    rep["variant"] = rep["calib_rule"].fillna("mse")
    fp = collect("v2_phase1_fp32")
    fp = fp[(fp.tag.fillna("") == "") & fp.arm.isin(ARMS) & fp.width.isin(WIDTHS)].copy()
    return pd.concat([base, rep], ignore_index=True), fp


def chosen_formats(calib_dir="calib/v2"):
    from hpt.quant import cover_po2, optimal_po2_scale_samples
    rows = []
    for arm in ARMS:
        for w in WIDTHS:
            f = os.path.join(PROJECT_DIR, calib_dir, f"{arm}_D{w}.npz")
            if not os.path.exists(f):
                continue
            c = np.load(f)
            for i, role in enumerate(["input", "hidden1", "hidden2", "output"]):
                k = c[f"kernel_{i}"]
                amax = float(c[f"kernel_absmax_{i}"]) if f"kernel_absmax_{i}" in c.files else float(np.abs(k).max())
                for prec in PRECS:
                    b = int(prec[5:])
                    rows.append({"arm": arm, "width": w, "layer": role, "precision": prec,
                                 "w_rms": float(np.sqrt(np.mean(k ** 2))), "w_absmax": amax,
                                 "int_bits_mse": int(np.log2(optimal_po2_scale_samples("fixed", b, k))),
                                 "int_bits_max": int(np.log2(cover_po2(amax)))})
    return pd.DataFrame(rows)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import style
    style.apply()
    out_dir = os.path.join(PROJECT_DIR, "plots", "v2_latent_repick")
    os.makedirs(out_dir, exist_ok=True)
    df, fp = load()
    opt = optimum_table(df, ["arm", "precision", "variant", "width"])
    means = df.groupby(["arm", "precision", "variant", "width", "eta0"])["final_val_loss"].mean().reset_index()
    best = means.groupby(["arm", "precision", "variant", "width"])["final_val_loss"].min().reset_index()
    fpm = fp.groupby(["arm", "width", "eta0"])["final_val_loss"].mean().reset_index()
    fpbest = fpm.groupby(["arm", "width"])["final_val_loss"].min()

    rows = []
    for (arm, prec, var), o in opt.groupby(["arm", "precision", "variant"]):
        o = o.set_index("width").sort_index()
        ok = o[np.isfinite(o.eta_star)]
        slope = np.polyfit(np.log2(ok.index), np.log2(ok.eta_star), 1)[0] if len(ok) >= 3 else np.nan
        m = means[(means.arm == arm) & (means.precision == prec) & (means.variant == var) & (means.width == 2048)]
        pen = np.nan
        if len(m) and 32 in o.index:
            e = m.eta0.values[np.argmin(np.abs(np.log2(m.eta0.values) - np.log2(o.loc[32, "eta_star"])))]
            pen = m[m.eta0 == e].final_val_loss.iloc[0] - m.final_val_loss.min()
        b = best[(best.arm == arm) & (best.precision == prec) & (best.variant == var)].set_index("width").final_val_loss
        rows.append({"arm": arm, "precision": prec, "variant": var, "slope": slope, "penalty_eta32_at_2048": pen,
                     "best_loss_2048": b.get(2048, np.nan),
                     "quant_penalty_2048": b.get(2048, np.nan) - fpbest.get((arm, 2048), np.nan),
                     "best_loss_64": b.get(64, np.nan)})
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    with pd.option_context("display.width", 220):
        for metric in ("slope", "penalty_eta32_at_2048", "quant_penalty_2048", "best_loss_2048", "best_loss_64"):
            print(f"\n== {metric}")
            print(summ.pivot_table(index=["precision", "arm"], columns="variant", values=metric)
                  .reindex(columns=VARIANTS).round(4).to_string())

    for kind in ("eta_star", "best_loss", "quant_penalty"):
        fig, axes = plt.subplots(len(PRECS), len(ARMS), figsize=(4.4 * len(ARMS), 3.4 * len(PRECS)), squeeze=False,
                                 sharex=True)
        for r, prec in enumerate(PRECS):
            for c, arm in enumerate(ARMS):
                ax = axes[r, c]
                for v in VARIANTS:
                    colr, ls = VSTYLE[v]
                    if kind == "eta_star":
                        o = opt[(opt.arm == arm) & (opt.precision == prec) & (opt.variant == v)].sort_values("width")
                        x, y = o.width, o.eta_star
                    else:
                        b = best[(best.arm == arm) & (best.precision == prec) & (best.variant == v)].sort_values("width")
                        x, y = b.width, b.final_val_loss.values
                        if kind == "quant_penalty":
                            y = y - np.array([fpbest.get((arm, w), np.nan) for w in x])
                    if len(x):
                        ax.plot(x, y, marker="o", ms=3.5, color=colr, ls=ls, label=VLABEL[v])
                ax.set_xscale("log", base=2)
                if kind == "eta_star":
                    ax.set_yscale("log", base=2)
                ax.set_title(f"{style.ARM_LABEL[arm]}, {prec}", fontsize=9)
                if r == len(PRECS) - 1:
                    ax.set_xlabel("width D")
        axes[0, 0].set_ylabel({"eta_star": r"optimal $\eta_0^*$", "best_loss": "best val loss",
                               "quant_penalty": "best loss − FP32 best loss"}[kind])
        axes[0, -1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        fig.suptitle({"eta_star": "Optimal LR vs width for each way of choosing the weight format",
                      "best_loss": "Best val loss vs width", "quant_penalty": "Quantisation penalty vs width"}[kind],
                     fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"{kind}_vs_width.png"))
        plt.close(fig)

    fmt = chosen_formats()
    if len(fmt):
        fmt.to_csv(os.path.join(out_dir, "chosen_formats.csv"), index=False)
        with pd.option_context("display.width", 220):
            print("\n== chosen integer bits (fixed4) per layer: mse / max")
            t = fmt[fmt.precision == "fixed4"].copy()
            t["bits"] = t.int_bits_mse.astype(str) + " / " + t.int_bits_max.astype(str)
            print(t.pivot_table(index=["arm", "layer"], columns="width", values="bits", aggfunc="first").to_string())
        fig, axes = plt.subplots(1, len(ARMS), figsize=(4.4 * len(ARMS), 3.4), squeeze=False, sharey=True)
        for ax, arm in zip(axes[0], ARMS):
            t = fmt[(fmt.arm == arm) & (fmt.precision == "fixed4")]
            for i, layer in enumerate(["input", "hidden1", "hidden2", "output"]):
                g = t[t.layer == layer].sort_values("width")
                ax.plot(g.width, g.int_bits_mse, marker="o", ms=3.5, color=style.CATEGORICAL[i], label=f"{layer} (MSE)")
                ax.plot(g.width, g.int_bits_max, marker="s", ms=3, ls=":", color=style.CATEGORICAL[i],
                        label=f"{layer} (no overflow)")
            ax.set_xscale("log", base=2)
            ax.set_title(style.ARM_LABEL[arm])
            ax.set_xlabel("width D")
        axes[0, 0].set_ylabel("integer bits = log2 s  (fixed4)")
        axes[0, -1].legend(fontsize=6, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        fig.suptitle("Weight formats re-picked from each width's trained FP32 model", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "chosen_formats.png"))
        plt.close(fig)
    print("saved to", out_dir)


if __name__ == "__main__":
    main()
