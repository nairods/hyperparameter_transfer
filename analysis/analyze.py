"""Collect sweep results and make the generic LR-transfer plots; shared helpers for analysis/.

Reads:   results/<sweep>/*.json (one JSON per training run, written by hpt.train), or the cached
         per-sweep summary results/<sweep>.csv when the raw JSONs are older or absent.
Answers: for every (arm, precision, scale mode) in a sweep, how does the validation loss depend on
         the base LR eta0, where is the optimum eta0*, how does eta0* move with width, and how much
         loss does it cost to reuse the eta0* tuned at a base width d_base at other widths?
Writes:  plots/<sweep>/
           optimum_<tag>.csv                   eta0* table (see optimum_table)
           curves_<metric>_<tag>.png           metric vs eta0, one panel per facet, one curve per value
           eta_star_vs_width_<tag>.png         eta0* vs width with fitted log-log slope (--curve width)
           degradation_<tag>.csv               transfer penalty vs width (--curve width)
         <tag> joins the values of the remaining split columns (arm / precision / scale_mode), or "all".

Usage:
python -m analysis.analyze phase1_fp32                       # facets = arm
python -m analysis.analyze phase3_precision --facet precision --curve width

The helpers collect, fit_optimum, optimum_table, transfer_degradation, plot_curves and plot_optimum
are imported by most other analysis modules (see analysis/README.md).
"""
import argparse
import glob
import json
import math
import os
import sys
import warnings

import numpy as np
import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# run-config keys copied verbatim from each run JSON's "config" into the collected DataFrame
CFG_COLS = ["arm", "width", "depth", "precision", "scale_mode", "eta0", "seed", "epochs", "d_base",
            "umup_input_lr", "readout_zero_init", "tag", "arch", "depth_scaling", "depth_base",
            "adam_eps", "mup_readout", "norm", "weight_decay", "no_bias", "range_mode", "calib_width",
            "calib_what", "calib_rule"]
CACHE_VERSION = 5   # bump when collect() output columns change
# defaults collect() fills in for options that older runs predate (all other missing CFG_COLS stay empty)
CFG_DEFAULTS = {"arch": "mlp", "depth_scaling": "none", "umup_input_lr": "const", "mup_readout": "legacy",
                "tag": ""}


def arm_label(cfg):
    """Analysis-level arm name: u-muP with the paper's input-LR rule gets its own label."""
    arm = cfg.get("arm")
    if arm == "umup" and cfg.get("umup_input_lr") == "fan_out":
        arm = "umup_fo"
    if cfg.get("norm", "none") == "rms":   # u-muP paper prerequisites (norm, weight decay, no bias)
        arm = arm + "+norm"
    return arm


def collect(sweep):
    """Load all run JSONs of a sweep (comma-separated names are merged) into a DataFrame.

    One row per run. Columns:
      - CFG_COLS from the run config (with defaults filled in for options older runs predate);
        "arm" is replaced by arm_label() (e.g. "umup_fo", "mup+norm");
      - final / best / init validation loss and accuracy, test loss / accuracy / AUC, "diverged",
        "wall_time_s", "max_train_loss", "final_train_loss";
      - "sweep" (the sweep name) and "_cache_v" (= CACHE_VERSION);
      - optional diagnostics when the run logged them: transition rates "tr@<start>:<layer>",
        end-of-training scale statistics "pre_rms_<i>", "b_absmax_<i>", "w_rms_<i>", "act_clip_<i>",
        and the final fraction of zero quantised weights "wq_zero_frac_<i>" (i = layer index).
    Diverged or non-finite runs keep their row but get NaN final losses / accuracy, so that the LR
    grid stays complete and the divergence edge is visible.

    The result is cached as results/<sweep>.csv and reused while it is newer than the raw-result
    directory and was written with the current CACHE_VERSION. Without the raw-result directory (a
    fresh clone) the CSV is used whatever its version; an older one gives a warning on stderr, and
    columns that its collect() did not have yet are added (CFG_DEFAULTS, else NaN).
    """
    if "," in sweep:
        parts = [collect(part) for part in sweep.split(",")]
        return pd.concat([p for p in parts if len(p)], ignore_index=True)
    res_dir = os.path.join(PROJECT_DIR, "results", sweep)
    cache = os.path.join(PROJECT_DIR, "results", f"{sweep}.csv")
    # use the summary CSV if it is newer than the raw JSONs, or if the raw JSONs are absent (a fresh
    # clone only has results/<sweep>.csv: raw per-run JSONs are not tracked in git)
    if os.path.exists(cache) and (not os.path.isdir(res_dir) or os.path.getmtime(cache) > os.path.getmtime(res_dir)):
        df = pd.read_csv(cache, low_memory=False)
        # a cache written by an older collect() (other columns) is ignored and rebuilt from the JSONs
        if "_cache_v" in df.columns and (df["_cache_v"] == CACHE_VERSION).all():
            df["tag"] = df["tag"].fillna("")
            return df
        if not os.path.isdir(res_dir):
            # nothing to rebuild from: use the old cache, with the newer columns added
            versions = sorted(df["_cache_v"].dropna().astype(str).unique()) if "_cache_v" in df.columns else []
            print(f"warning: {cache} was written by an older collect() (cache version "
                  f"{', '.join(versions) or 'none'}, current {CACHE_VERSION}) and results/{sweep}/ is absent: "
                  f"using it as is, columns added since are filled with defaults / NaN", file=sys.stderr)
            for col in CFG_COLS:
                if col not in df.columns:
                    df[col] = CFG_DEFAULTS.get(col, np.nan)
            df["tag"] = df["tag"].fillna("")
            return df
    rows = []
    for path in glob.glob(os.path.join(res_dir, "*.json")):
        with open(path) as fh:
            run = json.load(fh)
        row = {k: run["config"].get(k) for k in CFG_COLS}
        row["arm"] = arm_label(run["config"])
        row["arch"] = row.get("arch") or "mlp"
        row["depth_scaling"] = row.get("depth_scaling") or "none"
        row["umup_input_lr"] = row.get("umup_input_lr") or "const"
        row["mup_readout"] = row.get("mup_readout") or "legacy"   # v1 runs predate the option
        row.update({k: run.get(k) for k in ("final_val_loss", "final_val_acc", "best_val_loss",
                                            "best_val_acc", "init_val_loss", "diverged", "wall_time_s",
                                            "max_train_loss", "test_loss", "test_acc", "final_val_auc",
                                            "test_auc")})
        row["sweep"] = sweep
        row["tag"] = row.get("tag") or ""
        history = run["history"]
        row["final_train_loss"] = (history["train_loss"][-1] if history["train_loss"] and not run["diverged"]
                                   else np.nan)
        # transition rate (fraction of quantised weights that change per step), averaged over the steps
        # of each logged window; column "tr@<window start>:<layer kind><layer index>"
        transition = run.get("transition_rate", {})
        for start, vals in (transition.get("windows") or {}).items():
            if vals:
                per_layer = np.mean(np.asarray(vals), axis=0)
                for name, v in zip(transition["layers"], per_layer):
                    row[f"tr@{start}:{name.split('_', 2)[-1]}{name.split('_')[1]}"] = float(v)
        for i, layer_stats in enumerate(run.get("final_stats") or []):
            row[f"pre_rms_{i}"] = layer_stats["pre_rms"]
            row[f"b_absmax_{i}"] = layer_stats["b_absmax"]
            row[f"w_rms_{i}"] = layer_stats["w_rms"]
            row[f"act_clip_{i}"] = layer_stats["act_clip_frac"]
        w_last = run["history"]["weights"][-1] if run["history"]["weights"] else None
        if w_last:
            for i, w in enumerate(w_last):
                row[f"wq_zero_frac_{i}"] = w["wq_zero_frac"]
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):
        bad = df["diverged"].astype(bool) | ~np.isfinite(df["final_val_loss"].astype(float))
        df.loc[bad, ["final_val_loss", "final_val_acc", "final_train_loss"]] = np.nan
        df = df.sort_values(["arm", "precision", "scale_mode", "width", "eta0", "seed"])
        df = df.reset_index(drop=True)
        df["_cache_v"] = CACHE_VERSION
        df.to_csv(cache, index=False)
    return df


def fit_optimum(etas, losses, n_side=2):
    """Vertex of a quadratic in log2(eta) through the points around the argmin of `losses`.

    The LR grid is coarse (2^0.5 steps), so the raw argmin is quantised to grid points. Near the
    optimum the loss is close to a parabola in log2(eta); fitting one through the argmin and its
    `n_side` neighbours on each side gives a sub-grid estimate of eta*. Falls back to the raw grid
    argmin when the fit is not a minimum (a <= 0) or its vertex lies outside the fitted window
    (optimum at the grid edge). NaN losses (diverged runs) are ignored.

    Returns (eta_star, loss_star); loss_star is NaN when fewer than 3 finite points exist.
    """
    etas, losses = np.asarray(etas, float), np.asarray(losses, float)
    ok = np.isfinite(losses)
    if ok.sum() < 3:
        return (etas[ok][np.argmin(losses[ok])] if ok.any() else np.nan), np.nan
    log2_eta, loss = np.log2(etas[ok]), losses[ok]
    i_min = int(np.argmin(loss))
    lo, hi = max(0, i_min - n_side), min(len(log2_eta), i_min + n_side + 1)
    x_window, y_window = log2_eta[lo:hi], loss[lo:hi]
    if len(x_window) >= 3:
        a, b, c = np.polyfit(x_window, y_window, 2)
        if a > 0:
            x_vertex = -b / (2 * a)
            if x_window.min() <= x_vertex <= x_window.max():
                return 2 ** x_vertex, c - b * b / (4 * a)
    return 2 ** log2_eta[i_min], loss[i_min]


def optimum_table(df, group_cols, metric="final_val_loss", n_boot=200, seed=0):
    """Optimal LR per group, with a bootstrap-over-seeds uncertainty.

    For each group of `group_cols`, `metric` is averaged over seeds at every eta0 and fit_optimum()
    gives eta*. Its uncertainty is the std of log2(eta*) over `n_boot` bootstrap resamples of the
    seeds (columns resampled with replacement; NaN if the group has a single seed).

    Returns one row per group with the group columns and
      eta_star, loss_star     fitted optimum (loss_star NaN if fewer than 3 finite grid points)
      log2_eta_star_std       bootstrap std of log2(eta_star), in octaves
      best_grid_loss          lowest seed-mean loss on the LR grid
      n_seeds                 number of distinct seeds in the group
    """
    rng = np.random.default_rng(seed)
    rows = []
    for key, group in df.groupby(group_cols):
        loss_by_eta_seed = group.pivot_table(index="eta0", columns="seed", values=metric,
                                             aggfunc="mean").sort_index()
        etas = loss_by_eta_seed.index.values
        # points near the optimum may have more seeds than the rest of the grid: average what exists
        mean = loss_by_eta_seed.mean(axis=1, skipna=True).values
        eta_star, l_star = fit_optimum(etas, mean)
        boots = []
        n_seed_cols = loss_by_eta_seed.shape[1]
        if n_seed_cols > 1:
            for _ in range(n_boot):
                cols = rng.integers(0, n_seed_cols, n_seed_cols)
                # LR points without any finite loss in the resample give NaN (fit_optimum skips them)
                with np.errstate(all="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)   # "Mean of empty slice"
                    boot_mean = np.nanmean(loss_by_eta_seed.values[:, cols], axis=1)
                boots.append(math.log2(fit_optimum(etas, boot_mean)[0]))
        rows.append({**dict(zip(group_cols, key if isinstance(key, tuple) else (key,))),
                     "eta_star": eta_star, "loss_star": l_star,
                     "log2_eta_star_std": float(np.nanstd(boots)) if boots else np.nan,
                     "best_grid_loss": np.nanmin(mean) if np.isfinite(mean).any() else np.nan,
                     "n_seeds": n_seed_cols})
    return pd.DataFrame(rows)


def transfer_degradation(df, opt, group_cols, d_base, metric="final_val_loss"):
    """Loss at width D when using the eta* found at d_base (nearest grid point) minus the best at D.

    `opt` is the optimum_table() of `df`; `group_cols` must contain "width". Groups without a
    d_base row in `opt` are skipped; if eta*(d_base) is NaN, eta_transfer, loss_transfer and
    degradation are NaN. Only LRs that were actually run are used (no interpolation), so the penalty
    is >= 0.

    Returns one row per (other group columns, width) with
      eta_transfer     grid LR nearest (in log2) to eta*(d_base)
      loss_transfer    seed-mean loss at eta_transfer
      loss_best        best seed-mean loss over the LR grid at this width
      degradation      loss_transfer - loss_best (the transfer penalty)
    """
    rows = []
    other = [c for c in group_cols if c != "width"]
    for key, group in df.groupby(other):
        key = key if isinstance(key, tuple) else (key,)
        opt_sel = opt
        for col, value in zip(other, key):
            opt_sel = opt_sel[opt_sel[col] == value]
        base = opt_sel[opt_sel["width"] == d_base]
        if base.empty:
            continue
        eta_base = base["eta_star"].iloc[0]
        means = group.groupby(["width", "eta0"])[metric].mean().reset_index()
        for width, at_width in means.groupby("width"):
            if not np.isfinite(eta_base):   # argmin would silently pick the smallest LR
                rows.append({**dict(zip(other, key)), "width": width, "eta_transfer": np.nan,
                             "loss_transfer": np.nan, "loss_best": np.nanmin(at_width[metric].values),
                             "degradation": np.nan})
                continue
            j = np.argmin(np.abs(np.log2(at_width["eta0"].values) - math.log2(eta_base)))
            rows.append({**dict(zip(other, key)), "width": width, "eta_transfer": at_width["eta0"].values[j],
                         "loss_transfer": at_width[metric].values[j],
                         "loss_best": np.nanmin(at_width[metric].values),
                         "degradation": at_width[metric].values[j] - np.nanmin(at_width[metric].values)})
    return pd.DataFrame(rows)


def plot_curves(df, facet, curve, metric, title, out, opt=None):
    """Plot `metric` vs eta0: one panel per value of `facet`, one line per value of `curve`.

    Lines are seed means with a min..max band when several seeds exist. If `opt` (an
    optimum_table with the facet and curve columns) is given, eta* is marked by a dotted vertical
    line. The y range is clipped to the interesting region near the best value, so that diverged
    LRs do not squash the curves. Saves the figure to `out`.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import style
    style.apply()
    facets = [f for f in (style.ARM_ORDER if facet == "arm" else style.PRECISION_ORDER if facet == "precision"
                          else sorted(df[facet].unique())) if f in set(df[facet])]
    curve_values = sorted(df[curve].unique(), key=lambda v: (style.PRECISION_ORDER.index(v)
                                                             if curve == "precision" else v))
    colors = style.width_colors(curve_values) if curve == "width" else style.precision_colors(curve_values)
    fig, axes = plt.subplots(1, len(facets), figsize=(3.6 * len(facets), 3.4), sharey=True,
                             squeeze=False)
    finite = df[metric].dropna()
    if metric.endswith("loss"):
        ylo, yhi = finite.min() - 0.005, min(finite.quantile(0.9), finite.min() + 0.25)
    else:
        ylo, yhi = max(finite.quantile(0.1), finite.max() - 0.15), finite.max() + 0.003
    for ax, facet_value in zip(axes[0], facets):
        sub = df[df[facet] == facet_value]
        for curve_value in curve_values:
            stats = (sub[sub[curve] == curve_value].groupby("eta0")[metric]
                     .agg(["mean", "min", "max", "count"]))
            if stats.empty:
                continue
            label = f"D={curve_value}" if curve == "width" else str(curve_value)
            ax.plot(stats.index, stats["mean"], marker="o", color=colors[curve_value], label=label)
            if stats["count"].max() > 1:
                ax.fill_between(stats.index, stats["min"], stats["max"], color=colors[curve_value],
                                alpha=0.15, lw=0)
            if opt is not None:
                opt_row = opt[(opt[facet] == facet_value) & (opt[curve] == curve_value)]
                if len(opt_row) and np.isfinite(opt_row["eta_star"].iloc[0]):
                    ax.axvline(opt_row["eta_star"].iloc[0], color=colors[curve_value], lw=0.8, ls=":")
        ax.set_xscale("log", base=2)
        ax.set_ylim(ylo, yhi)
        ax.set_title(style.ARM_LABEL.get(facet_value, facet_value) if facet == "arm" else facet_value)
        ax.set_xlabel(r"base learning rate $\eta_0$")
    axes[0, 0].set_ylabel(metric.replace("_", " "))
    axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print("saved", out)


def plot_optimum(opt, facet, out, title):
    """Plot eta* vs width (log-log), one line per value of `facet`, error bars = bootstrap std.

    The legend shows the least-squares slope of log2 eta* vs log2 D (0 = the LR transfers across
    width unchanged). Saves the figure to `out`.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import style
    style.apply()
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    vals = sorted(opt[facet].unique(), key=lambda v: (style.ARM_ORDER + style.PRECISION_ORDER).index(v)
                  if v in style.ARM_ORDER + style.PRECISION_ORDER else 99)
    for i, facet_value in enumerate(vals):
        optima = opt[opt[facet] == facet_value].sort_values("width")
        if len(optima) < 2:
            continue
        x, y = optima["width"].values, optima["eta_star"].values
        ok = np.isfinite(y)
        slope = np.polyfit(np.log2(x[ok]), np.log2(y[ok]), 1)[0] if ok.sum() >= 2 else np.nan
        yerr = None
        if optima["log2_eta_star_std"].notna().any():
            # +-1 std in log2 space -> asymmetric error bars on the log axis
            std_octaves = optima["log2_eta_star_std"].fillna(0).values
            yerr = [y - y * 2 ** -std_octaves, y * 2 ** std_octaves - y]
        ax.errorbar(x, y, yerr=yerr, marker="o", color=style.CATEGORICAL[i % len(style.CATEGORICAL)], capsize=2,
                    label=f"{style.ARM_LABEL.get(facet_value, facet_value)}  (slope {slope:+.2f})")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xlabel("width D")
    ax.set_ylabel(r"optimal $\eta_0^*$")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print("saved", out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sweep")
    p.add_argument("--facet", default="arm")
    p.add_argument("--curve", default="width")
    p.add_argument("--d-base", type=int, default=64)
    a = p.parse_args()
    df = collect(a.sweep)
    if df.empty:
        print("no results")
        return
    # weight-decay runs (v2_prereq side block) are their own arm, as in umup_mechanism.py
    wd = pd.to_numeric(df.get("weight_decay", pd.Series(0.0, index=df.index)), errors="coerce").fillna(0.0)
    df.loc[wd > 0, "arm"] = df.loc[wd > 0, "arm"] + "+wd"
    print(f"{len(df)} runs, {int(df['diverged'].sum())} diverged")
    plot_dir = os.path.join(PROJECT_DIR, "plots", a.sweep)
    os.makedirs(plot_dir, exist_ok=True)
    # every remaining setting column that varies gets its own set of plots / tables
    split_cols = [c for c in ("arm", "precision", "scale_mode") if c not in (a.facet, a.curve)
                  and df[c].nunique() > 1]
    groups = df.groupby(split_cols) if split_cols else [((), df)]
    for key, group in groups:
        key = key if isinstance(key, tuple) else (key,)
        tag = "_".join(str(k) for k in key) or "all"
        group_cols = [a.facet, a.curve] + split_cols
        opt = optimum_table(group, [c for c in group_cols if c in group.columns])
        opt.to_csv(os.path.join(plot_dir, f"optimum_{tag}.csv"), index=False)
        print(f"\n== {tag}\n" + opt.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
        for metric in ("final_val_loss", "final_val_acc", "final_train_loss"):
            # eta* markers only on the val-loss plot (eta* is fitted on val loss)
            curve_opt = opt if metric == "final_val_loss" else None
            plot_curves(group, a.facet, a.curve, metric, f"{a.sweep} {tag}",
                        os.path.join(plot_dir, f"curves_{metric}_{tag}.png"), curve_opt)
        if a.curve == "width":
            plot_optimum(opt, a.facet, os.path.join(plot_dir, f"eta_star_vs_width_{tag}.png"),
                         f"{a.sweep} {tag}")
            deg = transfer_degradation(group, opt, group_cols, a.d_base)
            if len(deg):
                deg.to_csv(os.path.join(plot_dir, f"degradation_{tag}.csv"), index=False)
                print(deg.pivot_table(index="width", columns=a.facet, values="degradation")
                      .to_string(float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
