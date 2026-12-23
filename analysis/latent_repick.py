"""Fixed-point weight formats re-picked per width vs frozen at the D=64 choice (v2 settings).

Question: the "latent" (frozen-grid) results freeze each layer's fixed-point format at the D=64 choice for
every width. Do the frozen-grid deficits (u-muP at 8 bits, SP at 4 bits) disappear when the format is
re-picked per width, as a practitioner would do?

Variants per (arm, precision), widths 32..2048:
  frozen   latent format chosen once from the D=64 init weights and kept for every width (v2_phase2_fixed)
  mse      latent format re-picked per width: MSE-optimal power of two for that width's trained FP32 weights
  max      latent format re-picked per width: smallest power of two covering max |w| of the trained weights
  auto     QKeras alpha="auto_po2": per-neuron power-of-two scale recomputed every step (v2_phase2_fixed)
Activation and bias ranges are the same (init-based) in all latent variants.
Sweeps: v2_phase2_fixed (frozen, auto), v2_latent_repick (mse, max), v2_phase1_fp32 (FP32 reference);
calibration weights from calib/v2/<arm>_D<width>.npz (made by sweeps/make_calib.py).

Outputs (plots/v2_latent_repick/):
  eta_star_vs_width.png, best_loss_vs_width.png, quant_penalty_vs_width.png
  summary.csv            slope of eta*, penalty of eta*(D=32) at D=2048, best loss / quant penalty at 2048,
                         best loss at 64
  chosen_formats.csv     integer bits (log2 s) per layer and width for each rule, from the calibration files
  chosen_formats.png

Run: python -m analysis.latent_repick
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
    """(quantised runs, FP32 reference runs), both as analyze.collect DataFrames.

    The quantised table gets a "variant" column (frozen / auto from v2_phase2_fixed by scale_mode;
    mse / max from v2_latent_repick by calib_rule, which defaults to mse for runs that predate it).
    """
    baseline = collect("v2_phase2_fixed")
    baseline = baseline[(baseline.tag.fillna("") == "") & baseline.arm.isin(ARMS)
                        & baseline.precision.isin(PRECS) & baseline.width.isin(WIDTHS)].copy()
    baseline["variant"] = np.where(baseline.scale_mode == "auto", "auto", "frozen")
    repicked = collect("v2_latent_repick")
    repicked = repicked[repicked.arm.isin(ARMS) & repicked.width.isin(WIDTHS)].copy()
    repicked["variant"] = repicked["calib_rule"].fillna("mse")
    fp32_runs = collect("v2_phase1_fp32")
    fp32_runs = fp32_runs[(fp32_runs.tag.fillna("") == "") & fp32_runs.arm.isin(ARMS)
                          & fp32_runs.width.isin(WIDTHS)].copy()
    return pd.concat([baseline, repicked], ignore_index=True), fp32_runs


def chosen_formats(calib_dir="calib/v2"):
    """Integer bits each re-pick rule chooses, from the trained FP32 calibration weights.

    One row per (arm, width, layer, precision) with columns w_rms, w_absmax, int_bits_mse (log2 of the
    MSE-optimal power-of-two scale) and int_bits_max (log2 of the smallest power of two >= max |w|).
    Missing calibration files are skipped.
    """
    from hpt.quant import cover_po2, optimal_po2_scale_samples
    rows = []
    for arm in ARMS:
        for width in WIDTHS:
            path = os.path.join(PROJECT_DIR, calib_dir, f"{arm}_D{width}.npz")
            if not os.path.exists(path):
                continue
            calib = np.load(path)
            for i, role in enumerate(["input", "hidden1", "hidden2", "output"]):
                kernel = calib[f"kernel_{i}"]
                absmax = (float(calib[f"kernel_absmax_{i}"]) if f"kernel_absmax_{i}" in calib.files
                          else float(np.abs(kernel).max()))
                for prec in PRECS:
                    bits = int(prec[5:])   # "fixed8" -> 8
                    rows.append({"arm": arm, "width": width, "layer": role, "precision": prec,
                                 "w_rms": float(np.sqrt(np.mean(kernel ** 2))), "w_absmax": absmax,
                                 "int_bits_mse": int(np.log2(optimal_po2_scale_samples("fixed", bits, kernel))),
                                 "int_bits_max": int(np.log2(cover_po2(absmax)))})
    return pd.DataFrame(rows)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import style
    style.apply()
    out_dir = os.path.join(PROJECT_DIR, "plots", "v2_latent_repick")
    os.makedirs(out_dir, exist_ok=True)
    df, fp32_runs = load()
    opt = optimum_table(df, ["arm", "precision", "variant", "width"])
    # seed-mean loss per LR grid point, and its minimum over the grid ("best loss") per width
    means = df.groupby(["arm", "precision", "variant", "width", "eta0"])["final_val_loss"].mean().reset_index()
    best = means.groupby(["arm", "precision", "variant", "width"])["final_val_loss"].min().reset_index()
    fp32_means = fp32_runs.groupby(["arm", "width", "eta0"])["final_val_loss"].mean().reset_index()
    fp32_best = fp32_means.groupby(["arm", "width"])["final_val_loss"].min()   # indexed by (arm, width)

    # ---- summary table: one row per (arm, precision, variant) ----
    rows = []
    for (arm, prec, variant), optima in opt.groupby(["arm", "precision", "variant"]):
        optima = optima.set_index("width").sort_index()
        finite = optima[np.isfinite(optima.eta_star)]
        slope = (np.polyfit(np.log2(finite.index), np.log2(finite.eta_star), 1)[0]
                 if len(finite) >= 3 else np.nan)
        means_2048 = means[(means.arm == arm) & (means.precision == prec) & (means.variant == variant)
                           & (means.width == 2048)]
        # penalty at D=2048 of the grid LR nearest to eta*(D=32) (NaN if eta*(D=32) is missing or NaN)
        penalty = np.nan
        if len(means_2048) and 32 in optima.index and np.isfinite(optima.loc[32, "eta_star"]):
            eta_from_32 = means_2048.eta0.values[np.argmin(np.abs(np.log2(means_2048.eta0.values)
                                                                  - np.log2(optima.loc[32, "eta_star"])))]
            penalty = (means_2048[means_2048.eta0 == eta_from_32].final_val_loss.iloc[0]
                       - means_2048.final_val_loss.min())
        best_loss = best[(best.arm == arm) & (best.precision == prec)
                         & (best.variant == variant)].set_index("width").final_val_loss
        rows.append({"arm": arm, "precision": prec, "variant": variant, "slope": slope,
                     "penalty_eta32_at_2048": penalty,
                     "best_loss_2048": best_loss.get(2048, np.nan),
                     "quant_penalty_2048": best_loss.get(2048, np.nan) - fp32_best.get((arm, 2048), np.nan),
                     "best_loss_64": best_loss.get(64, np.nan)})
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    with pd.option_context("display.width", 220):
        for metric in ("slope", "penalty_eta32_at_2048", "quant_penalty_2048", "best_loss_2048", "best_loss_64"):
            print(f"\n== {metric}")
            print(summary.pivot_table(index=["precision", "arm"], columns="variant", values=metric)
                  .reindex(columns=VARIANTS).round(4).to_string())

    # ---- eta*, best loss and quantisation penalty vs width: rows = precision, columns = arm ----
    for kind in ("eta_star", "best_loss", "quant_penalty"):
        fig, axes = plt.subplots(len(PRECS), len(ARMS), figsize=(4.4 * len(ARMS), 3.4 * len(PRECS)), squeeze=False,
                                 sharex=True)
        for row_idx, prec in enumerate(PRECS):
            for col_idx, arm in enumerate(ARMS):
                ax = axes[row_idx, col_idx]
                for variant in VARIANTS:
                    line_color, ls = VSTYLE[variant]
                    if kind == "eta_star":
                        optima = opt[(opt.arm == arm) & (opt.precision == prec)
                                     & (opt.variant == variant)].sort_values("width")
                        x, y = optima.width, optima.eta_star
                    else:
                        best_loss = best[(best.arm == arm) & (best.precision == prec)
                                         & (best.variant == variant)].sort_values("width")
                        x, y = best_loss.width, best_loss.final_val_loss.values
                        if kind == "quant_penalty":
                            y = y - np.array([fp32_best.get((arm, w), np.nan) for w in x])
                    if len(x):
                        ax.plot(x, y, marker="o", ms=3.5, color=line_color, ls=ls, label=VLABEL[variant])
                ax.set_xscale("log", base=2)
                if kind == "eta_star":
                    ax.set_yscale("log", base=2)
                ax.set_title(f"{style.ARM_LABEL[arm]}, {prec}", fontsize=9)
                if row_idx == len(PRECS) - 1:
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

    # ---- formats chosen by the two re-pick rules ----
    formats = chosen_formats()
    if len(formats):
        formats.to_csv(os.path.join(out_dir, "chosen_formats.csv"), index=False)
        with pd.option_context("display.width", 220):
            print("\n== chosen integer bits (fixed4) per layer: mse / max")
            fixed4_formats = formats[formats.precision == "fixed4"].copy()
            fixed4_formats["bits"] = (fixed4_formats.int_bits_mse.astype(str) + " / "
                                      + fixed4_formats.int_bits_max.astype(str))
            print(fixed4_formats.pivot_table(index=["arm", "layer"], columns="width", values="bits",
                                             aggfunc="first").to_string())
        fig, axes = plt.subplots(1, len(ARMS), figsize=(4.4 * len(ARMS), 3.4), squeeze=False, sharey=True)
        for ax, arm in zip(axes[0], ARMS):
            arm_formats = formats[(formats.arm == arm) & (formats.precision == "fixed4")]
            for i, layer in enumerate(["input", "hidden1", "hidden2", "output"]):
                layer_formats = arm_formats[arm_formats.layer == layer].sort_values("width")
                ax.plot(layer_formats.width, layer_formats.int_bits_mse, marker="o", ms=3.5,
                        color=style.CATEGORICAL[i], label=f"{layer} (MSE)")
                ax.plot(layer_formats.width, layer_formats.int_bits_max, marker="s", ms=3, ls=":",
                        color=style.CATEGORICAL[i], label=f"{layer} (no overflow)")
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
