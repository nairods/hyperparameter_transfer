"""Why muP beats u-muP under quantisation: separates the effect of storage scale from per-layer constants.

Question: u-muP stores every weight at unit scale, which should suit a fixed-point grid, yet it loses to
muP under QKeras quantisation. Is that because of the unit-scale *storage*, or because u-muP fixes the
per-layer O(1) *constants* (multipliers, LR factors) differently from muP? Two "twin" arms built with the
abc-symmetry (A <- A*theta, B <- B/theta, C <- C/theta per tensor) separate the two effects.

Variants (all MLP, width D = 32..2048, v2 settings):
  mup        muP                                  (v2_phase1_fp32, v2_phase2_fixed)
  mup_u      muP dynamics, stored at unit scale    (v2_swap)      == mup in FP32 (abc-symmetry)
  umup_m     u-muP dynamics, stored like muP       (v2_swap)      == umup in FP32
  umup       u-muP                                (v2_phase1_fp32, v2_phase2_fixed)
  mup+norm / umup+norm: + non-trainable RMS norm, no biases (the u-muP paper's prerequisites; v2_prereq)
  mup+norm+wd / umup+norm+wd: the same plus independent weight decay (v2_prereq, weight_decay > 0)

"storage" effect = mup -> mup_u and umup_m -> umup (same training dynamics, different stored scale);
"constants" effect = mup -> umup_m and mup_u -> umup (same storage, different per-layer O(1) constants).
Settings: FP32, fixed8 and fixed4, each with the frozen ("latent") and the "auto" weight scale.

Outputs (plots/umup_mechanism/):
  eta_star_vs_width.png, best_loss_vs_width.png, quant_penalty_vs_width.png
  summary.csv                 per (setting, variant): slope of log2 eta* vs log2 D, penalty at D=2048 of
                              reusing eta*(D=32), best loss at 2048, quantisation penalty at 2048, eta* at 256
  decomposition.csv           storage vs constants differences of those metrics (positive = worse)
  effective_rules.csv         u-muP / muP ratio of effective init std and per-step update of each layer,
                              evaluated at the two arms' measured FP32 optima (D=256)
  scale_stats.png, scale_stats_at_optimum.csv
                              end-of-training hidden pre-activation RMS, max |bias|, clipped-activation
                              fraction and max weight RMS at each width's optimal LR

Run: python -m analysis.umup_mechanism
"""
import os

import numpy as np
import pandas as pd

from .analyze import PROJECT_DIR, collect, optimum_table

SWEEPS = "v2_phase1_fp32,v2_phase2_fixed,v2_swap,v2_prereq"
VARIANTS = ["mup", "mup_u", "umup_m", "umup", "mup+norm", "umup+norm", "mup+norm+wd", "umup+norm+wd"]
SETTINGS = [("fp32", "latent"), ("fixed8", "latent"), ("fixed8", "auto"), ("fixed4", "latent"),
            ("fixed4", "auto")]
WIDTHS = [32, 64, 128, 256, 512, 1024, 2048]


def load():
    """All untagged MLP runs of SWEEPS for the VARIANTS, WIDTHS and SETTINGS above (analyze.collect columns).

    Weight-decay runs get "+wd" appended to their arm so that they form their own variant. FP32 runs are
    kept whatever their scale_mode (the scale mode only matters when quantised; the FP32 references
    below use scale_mode "latent"). Sweeps with neither results/<sweep>/ nor results/<sweep>.csv are
    skipped.
    """
    frames = []
    for sweep in SWEEPS.split(","):
        if (os.path.isdir(os.path.join(PROJECT_DIR, "results", sweep))
                or os.path.exists(os.path.join(PROJECT_DIR, "results", f"{sweep}.csv"))):
            frames.append(collect(sweep))
    if not frames:
        raise FileNotFoundError(f"none of the sweeps {SWEEPS} found in {os.path.join(PROJECT_DIR, 'results')}")
    df = pd.concat(frames, ignore_index=True)
    weight_decay = pd.to_numeric(df.get("weight_decay", pd.Series(0.0, index=df.index)),
                                 errors="coerce").fillna(0.0)
    df.loc[weight_decay > 0, "arm"] = df.loc[weight_decay > 0, "arm"] + "+wd"
    # tagged runs (extra seeds, scale_stats, ...) are not part of the plain LR grid
    df = df[(df["tag"].fillna("") == "") & df.arm.isin(VARIANTS) & df.width.isin(WIDTHS)]
    keep = pd.Series(False, index=df.index)
    for prec, mode in SETTINGS:
        keep |= (df.precision == prec) & ((df.scale_mode == mode) | (prec == "fp32"))
    return df[keep]


def penalty_using(means, eta_src, width):
    """Loss penalty at `width` of training with the grid LR nearest (in log2) to `eta_src`.

    means: rows with columns width, eta0, final_val_loss (seed-mean loss per grid point) of one variant
    and setting. Returns loss(nearest eta0 to eta_src) - min over eta0 of the loss, or NaN if `width` is
    missing or eta_src is not finite.
    """
    width_means = means[means.width == width]
    if width_means.empty or not np.isfinite(eta_src):
        return np.nan
    etas = width_means.eta0.values
    nearest_eta = etas[np.argmin(np.abs(np.log2(etas) - np.log2(eta_src)))]
    return (width_means[width_means.eta0 == nearest_eta]["final_val_loss"].iloc[0]
            - width_means["final_val_loss"].min())


def effective_rules(D=256, d_base=64, eta_ratio=None):
    """Effective init std (A*B) and effective per-step Adam update (A*C, x eta0) per layer.

    With eta_ratio=None: one row per (arm in {mup, umup}, layer role) with columns arm, role,
    eff_init_std (multiplier * init_std), eff_update_per_eta0 (multiplier * kernel LR multiplier) and
    bias_update_per_eta0 (bias LR multiplier; biases have no forward multiplier).

    With eta_ratio = eta0*(umup) / eta0*(mup): a table indexed by role with the u-muP / muP ratio of the
    kernel and bias updates *at the two arms' own optimal base LRs*, and of the effective init std.
    """
    from hpt.parametrization import get_tensor_rule, layer_shapes
    rows = []
    for arm in ("mup", "umup"):
        for role, fan_in, fan_out in layer_shapes(D):
            rule = get_tensor_rule(arm, role, fan_in, fan_out, D, d_base)
            rows.append({"arm": arm, "role": role, "eff_init_std": rule.multiplier * rule.init_std,
                         "eff_update_per_eta0": rule.multiplier * rule.lr_mult,
                         "bias_update_per_eta0": rule.bias_lr_mult})
    table = pd.DataFrame(rows).drop_duplicates(["arm", "role"])   # the two hidden layers share a rule
    if eta_ratio:
        kernel_update = table.pivot(index="role", columns="arm", values="eff_update_per_eta0")
        bias_update = table.pivot(index="role", columns="arm", values="bias_update_per_eta0")
        init_std = table.pivot(index="role", columns="arm", values="eff_init_std")
        table = pd.DataFrame({
            "umup/mup effective kernel update at optima":
                kernel_update["umup"] / kernel_update["mup"] * eta_ratio,
            "umup/mup bias update at optima": bias_update["umup"] / bias_update["mup"] * eta_ratio,
            "umup/mup effective init std": init_std.pipe(lambda p: p["umup"] / p["mup"])})
    return table


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import style
    style.apply()
    out_dir = os.path.join(PROJECT_DIR, "plots", "umup_mechanism")
    os.makedirs(out_dir, exist_ok=True)
    df = load()
    variants = [v for v in VARIANTS if v in set(df.arm)]
    color = {v: style.arm_color(v) for v in variants}
    opt = optimum_table(df, ["arm", "width", "precision", "scale_mode"])
    # seed-mean loss per LR grid point, and its minimum over the grid ("best loss") per width
    means = (df.groupby(["arm", "precision", "scale_mode", "width", "eta0"])["final_val_loss"]
             .mean().reset_index())
    best = means.groupby(["arm", "precision", "scale_mode", "width"])["final_val_loss"].min().reset_index()

    # ---- summary table: one row per (setting, variant) ----
    rows = []
    for (prec, mode) in SETTINGS:
        for variant in variants:
            optima = opt[(opt.arm == variant) & (opt.precision == prec)
                         & (opt.scale_mode == mode)].set_index("width")
            if optima.empty:
                continue
            finite = optima[np.isfinite(optima.eta_star)]
            # width-transfer slope: exponent b in eta* ~ D^b (0 = perfect transfer)
            slope = (np.polyfit(np.log2(finite.index), np.log2(finite.eta_star), 1)[0]
                     if len(finite) >= 3 else np.nan)
            variant_means = means[(means.arm == variant) & (means.precision == prec)
                                  & (means.scale_mode == mode)]
            best_loss = best[(best.arm == variant) & (best.precision == prec)
                             & (best.scale_mode == mode)].set_index("width")
            best_loss_fp32 = best[(best.arm == variant) & (best.precision == "fp32")
                                  & (best.scale_mode == "latent")].set_index("width")
            rows.append({"precision": prec, "scale_mode": mode, "variant": variant, "slope": slope,
                         "penalty_eta32_at_2048": penalty_using(variant_means, optima.eta_star.get(32, np.nan),
                                                                2048),
                         "best_loss_2048": best_loss.final_val_loss.get(2048, np.nan),
                         # quantisation penalty: best loss quantised - best loss FP32 (same variant, D=2048)
                         "quant_penalty_2048": (best_loss.final_val_loss.get(2048, np.nan)
                                                - best_loss_fp32.final_val_loss.get(2048, np.nan))
                         if prec != "fp32" else 0.0,
                         "eta_star_256": optima.eta_star.get(256, np.nan)})
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    with pd.option_context("display.width", 220):
        for metric in ("slope", "penalty_eta32_at_2048", "quant_penalty_2048", "best_loss_2048"):
            print(f"\n== {metric}")
            print(summary.pivot_table(index=["precision", "scale_mode"], columns="variant", values=metric)
                  .reindex(columns=variants).round(4).to_string())

    # ---- storage vs constants decomposition (difference of quantities between paired variants) ----
    decomposition = []
    for metric in ("penalty_eta32_at_2048", "quant_penalty_2048", "slope"):
        by_variant = summary.pivot_table(index=["precision", "scale_mode"], columns="variant", values=metric)
        if not {"mup", "mup_u", "umup_m", "umup"} <= set(by_variant.columns):
            continue
        decomposition.append(pd.DataFrame({
            "metric": metric,
            "storage (mup->mup_u)": by_variant["mup_u"] - by_variant["mup"],
            "storage (umup_m->umup)": by_variant["umup"] - by_variant["umup_m"],
            "constants (mup->umup_m)": by_variant["umup_m"] - by_variant["mup"],
            "constants (mup_u->umup)": by_variant["umup"] - by_variant["mup_u"]}))
    if decomposition:
        decomposition = pd.concat(decomposition)
        decomposition.to_csv(os.path.join(out_dir, "decomposition.csv"))
        with pd.option_context("display.width", 220):
            print("\n== decomposition (positive = worse)\n" + decomposition.round(4).to_string())

    # ---- effective per-layer rules at the measured optima (D=256, FP32) ----
    eta_star_256_fp32 = summary[(summary.precision == "fp32")].set_index("variant")["eta_star_256"]
    if {"mup", "umup"} <= set(eta_star_256_fp32.index):
        eta_ratio = eta_star_256_fp32["umup"] / eta_star_256_fp32["mup"]
        eff = effective_rules(eta_ratio=eta_ratio)
        eff.to_csv(os.path.join(out_dir, "effective_rules.csv"))
        print(f"\n== u-muP vs muP effective per-layer rules at their FP32 optima (eta* ratio {eta_ratio:.1f})\n"
              + eff.round(3).to_string())

    # ---- plots: eta*, best loss, quant penalty vs width (one panel per setting) ----
    for kind in ("eta_star", "best_loss", "quant_penalty"):
        fig, axes = plt.subplots(1, len(SETTINGS), figsize=(3.9 * len(SETTINGS), 3.6), squeeze=False,
                                 sharey=(kind != "eta_star"))
        for ax, (prec, mode) in zip(axes[0], SETTINGS):
            for variant in variants:
                if kind == "eta_star":
                    optima = opt[(opt.arm == variant) & (opt.precision == prec)
                                 & (opt.scale_mode == mode)].sort_values("width")
                    x, y = optima.width, optima.eta_star
                else:
                    best_loss = best[(best.arm == variant) & (best.precision == prec)
                                     & (best.scale_mode == mode)].sort_values("width")
                    x, y = best_loss.width, best_loss.final_val_loss
                    if kind == "quant_penalty":
                        if prec == "fp32":
                            continue
                        best_loss_fp32 = (best[(best.arm == variant) & (best.precision == "fp32")
                                               & (best.scale_mode == "latent")]
                                          .set_index("width").final_val_loss)
                        y = y.values - best_loss_fp32.reindex(x).values
                # dashed = the abc-symmetric twins (same dynamics as mup / umup, other storage scale)
                ls = "--" if variant in ("mup_u", "umup_m") else "-"
                ax.plot(x, y, ls=ls, marker="o", ms=3.5, color=color[variant], label=style.ARM_LABEL[variant])
            ax.set_xscale("log", base=2)
            if kind == "eta_star":
                ax.set_yscale("log", base=2)
            if kind == "best_loss":
                ax.set_ylim(0.622, 0.66)
            ax.set_title("FP32" if prec == "fp32" else f"{prec}, scale '{mode}'")
            ax.set_xlabel("width D")
        axes[0, 0].set_ylabel({"eta_star": r"optimal $\eta_0^*$", "best_loss": "best val loss",
                               "quant_penalty": "best loss (quantised) − best loss (FP32)"}[kind])
        axes[0, -1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        fig.suptitle({"eta_star": "Optimal LR vs width (dashed = abc-symmetric twins)",
                      "best_loss": "Best val loss vs width",
                      "quant_penalty": "Quantisation penalty vs width"}[kind], fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"{kind}_vs_width.png"))
        plt.close(fig)

    # ---- scale statistics at each width's optimum (runs at the grid LR nearest to the fitted eta*) ----
    runs_at_opt = []
    for _, optimum in opt.iterrows():
        group = df[(df.arm == optimum.arm) & (df.precision == optimum.precision)
                   & (df.scale_mode == optimum.scale_mode) & (df.width == optimum.width)]
        if group.empty or not np.isfinite(optimum.eta_star) or "pre_rms_1" not in group.columns:
            continue
        etas = np.sort(group.eta0.unique())
        nearest_eta = etas[np.argmin(np.abs(np.log2(etas) - np.log2(optimum.eta_star)))]
        runs_at_opt.append(group[group.eta0 == nearest_eta])
    if runs_at_opt:
        runs_at_opt = pd.concat(runs_at_opt, ignore_index=True)
        # dense layers 1 and 2 are the two D x D hidden layers (0 = input layer, 3 = readout)
        runs_at_opt["hidden_pre_rms"] = runs_at_opt[["pre_rms_1", "pre_rms_2"]].mean(axis=1)
        bias_cols = [c for c in runs_at_opt.columns if c.startswith("b_absmax_")]
        runs_at_opt["max_bias"] = runs_at_opt[bias_cols].max(axis=1)
        clip_cols = [c for c in ("act_clip_0", "act_clip_1", "act_clip_2") if c in runs_at_opt.columns]
        runs_at_opt["act_clip"] = runs_at_opt[clip_cols].mean(axis=1)
        w_rms_cols = [c for c in ("w_rms_0", "w_rms_1", "w_rms_2", "w_rms_3") if c in runs_at_opt.columns]
        runs_at_opt["max_w_rms"] = runs_at_opt[w_rms_cols].max(axis=1)
        runs_at_opt.to_csv(os.path.join(out_dir, "scale_stats_at_optimum.csv"), index=False)
        stat_metrics = [("hidden_pre_rms", "hidden pre-activation RMS"), ("max_bias", "max |bias|"),
                        ("act_clip", "activations clipped")]
        stat_settings = [("fp32", "latent"), ("fixed4", "latent"), ("fixed4", "auto")]
        fig, axes = plt.subplots(len(stat_settings), len(stat_metrics),
                                 figsize=(4.3 * len(stat_metrics), 3.1 * len(stat_settings)), squeeze=False)
        for row_idx, (prec, mode) in enumerate(stat_settings):
            for col_idx, (metric, metric_label) in enumerate(stat_metrics):
                ax = axes[row_idx, col_idx]
                for variant in variants:
                    per_width = (runs_at_opt[(runs_at_opt.arm == variant) & (runs_at_opt.precision == prec)
                                             & (runs_at_opt.scale_mode == mode)]
                                 .groupby("width")[metric].mean())
                    if per_width.notna().any():
                        ax.plot(per_width.index, per_width.values, marker="o", ms=3.5, color=color[variant],
                                ls="--" if variant in ("mup_u", "umup_m") else "-",
                                label=style.ARM_LABEL[variant])
                ax.set_xscale("log", base=2)
                ax.set_title(f"{metric_label} ({'FP32' if prec == 'fp32' else prec + ', ' + mode})", fontsize=9)
        axes[0, -1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        fig.suptitle("End-of-training scale at each width's optimal LR", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "scale_stats.png"))
        plt.close(fig)
        with pd.option_context("display.width", 220):
            print("\n== scale stats (mean over widths)\n" +
                  runs_at_opt.groupby(["precision", "scale_mode", "arm"])
                  [["hidden_pre_rms", "max_bias", "act_clip", "max_w_rms"]].mean().round(3).to_string())
    print("saved to", out_dir)


if __name__ == "__main__":
    main()
