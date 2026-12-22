"""Finite-width effects: at which width does LR transfer break down?

Merges the LR sweeps at D=32..2048 (phase1_fp32 / phase2_fixed) with the small-width sweep
(phase5_small_width, D=4,8,16) and produces (plots/finite_width/):

  eta_ratio_vs_width.png    eta*(D) / eta*_inf, with eta*_inf = geometric mean of eta* at D>=512.
                            Grey band = +-0.5 octave (measured eta* noise). Breakdown width D_c marked.
  transfer_heatmap_<setting>.png
                            Delta L(s -> t): val loss at target width t with the eta* tuned at source width s
                            (nearest grid point) minus the best val loss at t. Diagonal = 0.
  curves_<setting>.png      val loss vs eta0 for all widths 4..2048
  breakdown.csv             D_c per arm and setting, fitted finite-width correction exponent p

Two widths per (arm, setting), each "the smallest D such that every width >= D passes":
  D_c   (transfer breakdown): using eta*_inf costs <= max(PEN_TOL, 2 x seed standard error) in val loss
  D_eta (optimum deviation):  |log2(eta*(D)/eta*_inf)| <= 0.5 octave + 2 x bootstrap std of log2 eta*

Reads the default v1 sweeps in SWEEPS (or --sweeps, e.g. the v2_* sweeps with --name v2_finite_width)
through analyze.collect; only untagged runs of the plain MLP are used. Also writes ratio_table.csv
(per-width rows behind eta_ratio_vs_width.png).

python -m analysis.finite_width [--sweeps v2_phase1_fp32,...] [--name finite_width]
"""
import math
import os

import numpy as np
import pandas as pd

from .analyze import PROJECT_DIR, collect, optimum_table, plot_curves

# (precision, scale_mode) settings analysed; FP32 rows are selected with scale_mode "latent"
SETTINGS = [("fp32", "latent"), ("fixed8", "latent"), ("fixed8", "auto"), ("fixed4", "latent"),
            ("fixed4", "auto"), ("ternary", "latent"), ("ternary", "auto"), ("binary", "latent"),
            ("binary", "auto")]
SWEEPS = ["phase1_fp32", "phase2_fixed", "phase3_precision", "phase4_extreme", "phase5_small_width",
          "phase6_umup_fanout"]
LARGE = (512, 1024, 2048)   # widths whose eta* define the infinite-width reference eta*_inf
BAND = 0.5      # octaves
PEN_TOL = 0.002  # val-loss tolerance (~ gain from doubling the width at D=1024)


def load(sweeps=None):
    """All LR-sweep runs of the standard MLP (no tagged evaluation runs, no residual nets)."""
    df = collect(sweeps or ",".join(SWEEPS))
    df = df[(df["tag"].fillna("") == "") & (df["arch"].fillna("mlp") == "mlp")]
    keep = pd.Series(False, index=df.index)
    for prec, mode in SETTINGS:
        keep |= (df.precision == prec) & ((df.scale_mode == mode) | (prec == "fp32"))
    return df[keep]


def nearest(etas, target):
    """The value in `etas` closest to `target` in log2 (the grid LR actually run)."""
    etas = np.asarray(etas)
    return etas[np.argmin(np.abs(np.log2(etas) - math.log2(target)))]


def analyse_setting(df, opt):
    """Per arm: ratio table, eta*_inf, penalties, D_c.

    `df` holds the runs of one (precision, scale_mode) setting, `opt` its optimum_table over
    ["arm", "width"]. Returns
      table   one row per (arm, width): eta_star, log2_ratio = log2(eta*(D)/eta*_inf), log2_std
              (bootstrap), penalty_at_eta_inf (val-loss cost of using eta*_inf at D), tolerance,
              eta_inf, ok_penalty / ok_eta (the two pass criteria) and the arm's D_c / D_eta
      heat    {arm: DataFrame source width x target width of transfer penalties Delta L(s -> t)}
    All penalties use seed-mean losses at grid LRs (the grid point nearest to the transferred eta*).
    """
    rows, heat = [], {}
    for arm, arm_runs in df.groupby("arm"):
        optima = opt[opt.arm == arm].set_index("width").sort_index()
        # eta*_inf: geometric mean of eta* over the large widths, where eta* has (nearly) converged
        large_width_etas = optima.loc[[w for w in LARGE if w in optima.index], "eta_star"]
        eta_inf = float(np.exp(np.mean(np.log(large_width_etas)))) if len(large_width_etas) else np.nan
        means = (arm_runs.groupby(["width", "eta0"])["final_val_loss"].agg(["mean", "std", "count"])
                 .reset_index())
        widths = sorted(arm_runs.width.unique())
        # penalty of eta*_inf at each width, and its tolerance: 2 x the seed standard error of the best
        # grid point, but at least PEN_TOL (penalties below that are not practically relevant)
        penalty = {}
        for w in widths:
            at_width = means[means.width == w]
            if at_width["mean"].notna().sum() == 0:
                continue
            best = at_width.loc[at_width["mean"].idxmin()]
            se = best["std"] / math.sqrt(max(1, best["count"])) if best["count"] > 1 else 0.0
            at_inf = (at_width[at_width.eta0 == nearest(at_width.eta0, eta_inf)]["mean"].iloc[0]
                      if np.isfinite(eta_inf) else np.nan)
            penalty[w] = (at_inf - best["mean"], max(2 * se, PEN_TOL))
        # source -> target heatmap
        heat_matrix = pd.DataFrame(index=widths, columns=widths, dtype=float)
        for source in widths:
            if source not in optima.index or not np.isfinite(optima.loc[source, "eta_star"]):
                continue
            for target in widths:
                at_target = means[means.width == target]
                if at_target["mean"].notna().sum() == 0:
                    continue
                eta_used = nearest(at_target.eta0, optima.loc[source, "eta_star"])
                heat_matrix.loc[source, target] = (at_target[at_target.eta0 == eta_used]["mean"].iloc[0]
                                                   - at_target["mean"].min())
        heat[arm] = heat_matrix
        ok_pen, ok_eta = {}, {}
        for w in widths:
            log2_ratio = (math.log2(optima.loc[w, "eta_star"] / eta_inf)
                          if (w in optima.index and np.isfinite(eta_inf)) else np.nan)
            log2_std = optima.loc[w, "log2_eta_star_std"] if w in optima.index else np.nan
            log2_std = 0.0 if not np.isfinite(log2_std) else log2_std
            penalty_w, tol = penalty.get(w, (np.nan, np.nan))
            ok_pen[w] = bool(np.isfinite(penalty_w) and penalty_w <= tol)
            ok_eta[w] = bool(np.isfinite(log2_ratio) and abs(log2_ratio) <= BAND + 2 * log2_std)
            rows.append({"arm": arm, "width": w,
                         "eta_star": optima.loc[w, "eta_star"] if w in optima.index else np.nan,
                         "log2_ratio": log2_ratio, "log2_std": log2_std, "penalty_at_eta_inf": penalty_w,
                         "tolerance": tol, "eta_inf": eta_inf, "ok_penalty": ok_pen[w], "ok_eta": ok_eta[w]})

        def smallest_ok(ok):
            """Smallest width from which on every wider width passes (None if even the widest fails)."""
            for w in widths:
                if all(ok[v] for v in widths if v >= w):
                    return w
            return None
        d_c, d_eta = smallest_ok(ok_pen), smallest_ok(ok_eta)
        for row in rows:
            if row["arm"] == arm:
                row["D_c"], row["D_eta"] = d_c, d_eta
    return pd.DataFrame(rows), heat


def fit_power(tab):
    """log2(eta*/eta*_inf) = a * D^(-p), fitted on all widths; returns (a, p) or nan.

    `tab` is one arm's rows of the analyse_setting table. No fit (nan, nan) with fewer than 4
    widths, when all deviations are below 0.1 octave (nothing to fit), or if the fit fails.
    """
    from scipy.optimize import curve_fit
    valid = tab.dropna(subset=["log2_ratio"])
    if len(valid) < 4 or np.all(np.abs(valid.log2_ratio) < 0.1):
        return np.nan, np.nan
    try:
        (a, p), _ = curve_fit(lambda d, a, p: a * d ** (-p), valid.width.values.astype(float),
                              valid.log2_ratio.values, p0=(valid.log2_ratio.iloc[0] * 2, 0.5),
                              bounds=([-50, 0.05], [50, 3]), maxfev=20000)
        return a, p
    except Exception:
        return np.nan, np.nan


def plot_ratio(all_tabs, out):
    """eta_ratio_vs_width.png: log2(eta*(D)/eta*_inf) vs width, one panel per setting, D_c dotted."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import style
    style.apply()
    settings = [s for s in SETTINGS if s in all_tabs]
    ncol = min(3, len(settings))
    nrow = math.ceil(len(settings) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.0 * ncol, 3.6 * nrow), sharey=True, sharex=True,
                             squeeze=False)
    for ax in axes.flat[len(settings):]:
        ax.set_visible(False)
    for ax, setting in zip(axes.flat, settings):
        tab = all_tabs[setting]
        ax.axhspan(-BAND, BAND, color="#e4e3df", alpha=0.7, lw=0)
        ax.axhline(0, color="#52514e", lw=0.8)
        for i, arm in enumerate(style.ARM_ORDER):
            arm_tab = tab[tab.arm == arm].sort_values("width")
            if arm_tab.empty:
                continue
            color = style.CATEGORICAL[style.ARM_ORDER.index(arm)]
            x_offset = 1 + 0.04 * (i - 2)   # small horizontal shift per arm so error bars do not overlap
            d_c = arm_tab["D_c"].iloc[0]
            d_c = int(d_c) if pd.notna(d_c) else None
            ax.errorbar(arm_tab.width * x_offset, arm_tab.log2_ratio, yerr=arm_tab.log2_std.fillna(0),
                        marker="o", ms=4, capsize=2, color=color,
                        label=f"{style.ARM_LABEL[arm]}  ($D_c$={d_c if d_c else '>2048'})")
            if d_c:
                ax.axvline(d_c, color=color, lw=0.8, ls=":")
        ax.set_xscale("log", base=2)
        ax.set_title("FP32" if setting[0] == "fp32" else f"{setting[0]}, scale '{setting[1]}'")
        ax.set_xlabel("width D")
        ax.legend(fontsize=6.5, loc="best")
    for row in range(nrow):
        axes[row, 0].set_ylabel(r"$\log_2(\eta_0^*(D) / \eta_0^*(\infty))$  [octaves]")
    fig.suptitle(r"Finite-width deviation of the optimal LR; $\eta^*(\infty)$ = geo. mean of $\eta^*$ at "
                 r"D$\geq$512; band = $\pm$0.5 octave (noise); dotted = $D_c$ (below it, using "
                 r"$\eta^*(\infty)$ costs > 0.002 val loss)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print("saved", out)


def plot_heat(heat, setting, out, vmax=0.02):
    """transfer_heatmap_<setting>.png: Delta L(s -> t) per arm; colours clipped at vmax, cells x 1e3."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from . import style
    style.apply()
    cmap = LinearSegmentedColormap.from_list("blues", ["#fcfcfb"] + style.WIDTH_RAMP)
    arms = [a for a in style.ARM_ORDER if a in heat]
    fig, axes = plt.subplots(1, len(arms), figsize=(4.4 * len(arms), 4.2), squeeze=False)
    for ax, arm in zip(axes[0], arms):
        heat_matrix = heat[arm].astype(float)
        im = ax.imshow(np.clip(heat_matrix.values, 0, vmax), cmap=cmap, vmin=0, vmax=vmax, origin="lower")
        for i in range(heat_matrix.shape[0]):
            for j in range(heat_matrix.shape[1]):
                v = heat_matrix.values[i, j]
                if np.isfinite(v):
                    # white text on dark cells
                    ax.text(j, i, f"{1000 * v:.0f}", ha="center", va="center", fontsize=6,
                            color="#fcfcfb" if v > 0.6 * vmax else "#0b0b0b")
        ax.set_xticks(range(heat_matrix.shape[1]), [str(w) for w in heat_matrix.columns], fontsize=7,
                      rotation=45)
        ax.set_yticks(range(heat_matrix.shape[0]), [str(w) for w in heat_matrix.index], fontsize=7)
        ax.set_xlabel("target width t (trained)")
        if ax is axes[0, 0]:
            ax.set_ylabel(r"source width s (where $\eta^*$ is tuned)")
        ax.set_title(style.ARM_LABEL[arm])
        ax.grid(False)
    cb = fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8)
    cb.set_label(r"$\Delta L$ = val-loss penalty (cells: $\times 10^{-3}$)")
    name = "FP32" if setting[0] == "fp32" else f"{setting[0]}, scale '{setting[1]}'"
    fig.suptitle(f"Transfer penalty when tuning at width s and training at width t ({name})", fontsize=10)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--sweeps", default=None, help="comma-separated LR sweeps (default: the v1 phases)")
    p.add_argument("--name", default="finite_width", help="output folder under plots/")
    a = p.parse_args()
    out_dir = os.path.join(PROJECT_DIR, "plots", a.name)
    os.makedirs(out_dir, exist_ok=True)
    df = load(a.sweeps)
    all_tabs, summary = {}, []
    for prec, mode in SETTINGS:
        setting_runs = df[(df.precision == prec) & (df.scale_mode == mode)]
        if setting_runs.empty:
            continue
        opt = optimum_table(setting_runs, ["arm", "width"])
        tab, heat = analyse_setting(setting_runs, opt)
        tab["precision"], tab["scale_mode"] = prec, mode
        all_tabs[(prec, mode)] = tab
        tag = prec if prec == "fp32" else f"{prec}_{mode}"
        plot_heat(heat, (prec, mode), os.path.join(out_dir, f"transfer_heatmap_{tag}.png"))
        plot_curves(setting_runs, "arm", "width", "final_val_loss", f"val loss vs LR, widths 4-2048 ({tag})",
                    os.path.join(out_dir, f"curves_{tag}.png"), opt)
        for arm, arm_tab in tab.groupby("arm"):
            fit_a, fit_p = fit_power(arm_tab)
            summary.append({"precision": prec, "scale_mode": mode, "arm": arm, "D_c": arm_tab["D_c"].iloc[0],
                            "D_eta": arm_tab["D_eta"].iloc[0],
                            "eta_inf": arm_tab["eta_inf"].iloc[0], "fit_a": fit_a, "fit_p": fit_p,
                            "log2_ratio_D4": arm_tab[arm_tab.width == 4]["log2_ratio"].mean(),
                            "log2_ratio_D32": arm_tab[arm_tab.width == 32]["log2_ratio"].mean()})
    plot_ratio(all_tabs, os.path.join(out_dir, "eta_ratio_vs_width.png"))
    pd.concat(all_tabs.values()).to_csv(os.path.join(out_dir, "ratio_table.csv"), index=False)
    breakdown = pd.DataFrame(summary)
    breakdown.to_csv(os.path.join(out_dir, "breakdown.csv"), index=False)
    with pd.option_context("display.width", 200):
        print(breakdown.to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
