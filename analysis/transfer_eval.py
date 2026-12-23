"""Test accuracy / AUC and time-to-threshold vs width when the LR tuned at a small source width is reused.

Question: does tuning the LR at D=32 and training a wider network with it give the same final test
performance as re-tuning at every width, and how fast does each parametrisation reach a target accuracy?

Reads results/<sweep>/*.json directly (default sweep transfer_eval, or v2_transfer_eval; made by
sweeps/make_transfer_eval.py), because it needs the half-epoch validation checkpoints (history.evals):
  tag "transfer32": eta* tuned at D=32 used at every width
  tag "own":        each width's own eta* (per-width-tuned reference)
The source width is the number at the end of --source-tag ("transfer32" -> 32; 32 if there is none).

Outputs (plots/<sweep>/):
  perf_test_acc.png, perf_test_auc.png       test accuracy / macro AUC vs width, with literature baselines
  time_to_<metric>_<thr>.png                 epochs until the validation metric first reaches a threshold
  summary.csv                                mean / std of test and val acc / AUC and eta0 per group
  time_to_threshold.csv                      per (setting, arm, width, threshold): median / min / max
                                             epochs to threshold, n_reached, n

Run: python -m analysis.transfer_eval [--sweep v2_transfer_eval] [--source-tag transfer32]
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

from .analyze import PROJECT_DIR

# literature baselines on the hls4ml jet HLF data (see README "Baseline")
BASELINES = {
    "acc": [(0.760, "76.0%: 6-bit QAT / CERNBox float level"),
            (0.769, "76.9%: best published 16-64-32-32-5 (HGQ, da4ml; OpenML)")],
    "auc": [(0.940, "AUC 0.940: Ps&Qs FP32 mean AUC")],
}
THRESHOLDS = [("acc", 0.760), ("acc", 0.769), ("auc", 0.940)]
SETTINGS = [("fp32", "latent"), ("fixed8", "latent"), ("fixed8", "auto"), ("fixed4", "latent"),
            ("fixed4", "auto")]


def source_width(source_tag, default=32):
    """Width the LR was tuned at, from the trailing number of the source tag ("transfer32" -> 32)."""
    match = re.search(r"(\d+)$", source_tag)
    return int(match.group(1)) if match else default


def setting_label(prec, mode):
    """Panel title for a (precision, scale_mode) setting."""
    return "FP32" if prec == "fp32" else f"{prec}, scale '{mode}'"


def load(sweep):
    """One row per run of results/<sweep>/*.json.

    Columns: arm, width, precision, scale_mode, eta0, seed, tag, diverged, test_acc, test_auc, val_acc,
    val_auc (final validation metrics; NaN for diverged runs) and the validation checkpoints as lists
    ev_epoch (epoch fraction), ev_acc, ev_auc. Raises FileNotFoundError without results/<sweep>/.
    """
    res_dir = os.path.join(PROJECT_DIR, "results", sweep)
    if not os.path.isdir(res_dir):
        raise FileNotFoundError(f"{res_dir} not found: transfer_eval needs the raw run JSONs (validation "
                                f"checkpoints), which are not in git")
    rows = []
    for path in glob.glob(os.path.join(res_dir, "*.json")):
        with open(path) as fh:
            run = json.load(fh)
        cfg = run["config"]
        evals = run["history"].get("evals") or []
        rows.append({
            "arm": cfg["arm"], "width": cfg["width"], "precision": cfg["precision"],
            "scale_mode": cfg["scale_mode"], "eta0": cfg["eta0"], "seed": cfg["seed"],
            "tag": cfg.get("tag", ""),
            "diverged": run["diverged"], "test_acc": run.get("test_acc", np.nan),
            "test_auc": run.get("test_auc", np.nan), "val_acc": run["final_val_acc"],
            "val_auc": run.get("final_val_auc", np.nan),
            "ev_epoch": [e["epoch_frac"] for e in evals],
            "ev_acc": [e["val_acc"] for e in evals], "ev_auc": [e["val_auc"] for e in evals],
        })
    df = pd.DataFrame(rows)
    for col in ("test_acc", "test_auc", "val_acc", "val_auc"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.loc[df.diverged.astype(bool), ["test_acc", "test_auc", "val_acc", "val_auc"]] = np.nan
    return df


def time_to(row, metric, thr):
    """First epoch (fraction) at which the validation metric reaches thr; inf if never."""
    for epoch, value in zip(row["ev_epoch"], row[f"ev_{metric}"]):
        if value is not None and np.isfinite(value) and value >= thr:
            return epoch
    return np.inf


def _legend(axes, extra=()):
    """One legend (right of the last panel) with the arms of all panels plus optional line-style keys."""
    from matplotlib.lines import Line2D
    handle_by_label = {}
    for ax in axes[0]:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            if label and not label.startswith("_"):
                handle_by_label.setdefault(label, handle)
    handles, labels = list(handle_by_label.values()), list(handle_by_label.keys())
    for ls, label in extra:
        handles.append(Line2D([], [], color="#52514e", ls=ls))
        labels.append(label)
    axes[0, -1].legend(handles, labels, fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))


def plot_perf(df, metric, out, source_tag):
    """Test `metric` ("acc" or "auc") vs width, transferred LR (solid) vs own LR (dashed), saved to `out`.

    The "own" curve includes the `source_tag` runs at the source width (source_width(source_tag)), where
    the transferred LR is that width's own eta*.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import style
    style.apply()
    settings = [s for s in SETTINGS if ((df.precision == s[0]) & (df.scale_mode == s[1])).any()]
    fig, axes = plt.subplots(1, len(settings), figsize=(3.9 * len(settings), 3.6), sharey=True,
                             squeeze=False)
    col = f"test_{metric}"
    d_source = source_width(source_tag)
    for ax, (prec, mode) in zip(axes[0], settings):
        sub = df[(df.precision == prec) & (df.scale_mode == mode)]
        for arm in style.ARM_ORDER:
            # (the third tuple entry is not used: the line-style key is added by _legend below)
            for tag, ls, _ in ((source_tag, "-", rf"$\eta^*_{{{d_source}}}$ transferred"),
                               ("own", "--", "own $\\eta^*$")):
                runs = sub[(sub.arm == arm) & (sub.tag == tag)]
                if tag == "own":   # at the source width "own" == transferred
                    runs = pd.concat([runs, sub[(sub.arm == arm) & (sub.tag == source_tag)
                                                & (sub.width == d_source)]])
                if runs.empty:
                    continue
                stats = runs.groupby("width")[col].agg(["mean", "std", "count"])
                color = style.arm_color(arm)
                ax.errorbar(stats.index, stats["mean"], yerr=stats["std"].fillna(0), ls=ls,
                            marker="o" if ls == "-" else None,
                            ms=4, capsize=2, color=color, alpha=1 if ls == "-" else 0.7,
                            label=f"{style.ARM_LABEL[arm]}" if ls == "-" else None)
        for y, label in BASELINES[metric]:
            ax.axhline(y, color="#52514e", lw=0.8, ls=":")
            ax.annotate(label, (ax.get_xlim()[0], y), fontsize=6, color="#52514e", xytext=(2, 2),
                        textcoords="offset points")
        ax.set_xscale("log", base=2)
        ax.set_title(setting_label(prec, mode))
        ax.set_xlabel("width D")
    # y range: from the 3rd percentile (ignores collapsed runs) or the lowest baseline, to the best run
    low = np.nanpercentile(df[col], 3)
    axes[0, 0].set_ylim(min(low, min(y for y, _ in BASELINES[metric])) - 0.004, np.nanmax(df[col]) + 0.002)
    axes[0, 0].set_ylabel(f"test {metric.upper() if metric == 'auc' else 'accuracy'}")
    _legend(axes, extra=[("-", rf"$\eta^*$ from D={d_source} (transferred)"), ("--", r"each width's own $\eta^*$")])
    fig.suptitle(f"Test {metric} after 15 epochs vs width (mean ± std over seeds)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print("saved", out)


def plot_time(df, metric, thr, out, source_tag, max_epoch=15):
    """Epochs until val `metric` >= thr vs width, with the transferred LR; saved to `out`.

    Returns a DataFrame with one row per (precision, scale_mode, arm, width): metric, threshold and
    median / min / max epochs to threshold over seeds (inf if not reached), n_reached and n (seeds).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import style
    style.apply()
    settings = [s for s in SETTINGS if ((df.precision == s[0]) & (df.scale_mode == s[1])).any()]
    fig, axes = plt.subplots(1, len(settings), figsize=(3.9 * len(settings), 3.6), sharey=True,
                             squeeze=False)
    top = max_epoch + 1   # y position of the "never reached" markers
    rows = []
    for ax, (prec, mode) in zip(axes[0], settings):
        sub = df[(df.precision == prec) & (df.scale_mode == mode) & (df.tag == source_tag)].copy()
        sub["t"] = sub.apply(lambda run: time_to(run, metric, thr), axis=1)
        for arm_idx, arm in enumerate(style.ARM_ORDER):
            runs = sub[sub.arm == arm]
            if runs.empty:
                continue
            color = style.arm_color(arm)
            agg = runs.groupby("width")["t"].agg(["median", "min", "max"])
            agg["n_reached"] = runs.groupby("width")["t"].apply(lambda v: np.isfinite(v).sum())
            agg["n"] = runs.groupby("width")["t"].size()
            for width, width_stats in agg.iterrows():
                rows.append({"precision": prec, "scale_mode": mode, "arm": arm, "width": width,
                             "metric": metric, "threshold": thr, **width_stats.to_dict()})
            reached = agg[np.isfinite(agg["median"])]
            offset = 1 + 0.04 * (arm_idx - 1.5)   # small horizontal offset per arm
            ax.errorbar(reached.index * offset, reached["median"],
                        yerr=[reached["median"] - reached["min"],
                              np.minimum(reached["max"], top) - reached["median"]],
                        marker="o", ms=4, capsize=2, color=color, label=style.ARM_LABEL[arm])
            not_reached = agg[~np.isfinite(agg["median"])]
            if len(not_reached):
                ax.scatter(not_reached.index * offset, [top] * len(not_reached), marker="o", facecolors="none",
                           edgecolors=color, s=30)
        ax.axhline(max_epoch, color="#52514e", lw=0.6, ls=":")
        ax.annotate("open circles: not reached in 15 epochs", (0.98, 0.03), xycoords="axes fraction", ha="right",
                    fontsize=6, color="#52514e", va="bottom")
        ax.set_xscale("log", base=2)
        ax.set_ylim(0, top + 0.6)
        ax.set_title(setting_label(prec, mode))
        ax.set_xlabel("width D")
    name = f"val accuracy ≥ {thr:.1%}" if metric == "acc" else f"val AUC ≥ {thr:.3f}"
    axes[0, 0].set_ylabel(f"epochs until {name}")
    _legend(axes)
    fig.suptitle(f"Time to threshold ({name}) with the LR transferred from D={source_width(source_tag)} "
                 f"(median, min–max over seeds; 15-epoch cosine schedule)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print("saved", out)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", default="transfer_eval")
    parser.add_argument("--source-tag", default="transfer32")
    args = parser.parse_args()
    df = load(args.sweep)
    print(f"{len(df)} runs, {int(df.diverged.sum())} diverged")
    out_dir = os.path.join(PROJECT_DIR, "plots", args.sweep)
    os.makedirs(out_dir, exist_ok=True)
    summary = (df.groupby(["precision", "scale_mode", "arm", "tag", "width"])
               [["test_acc", "test_auc", "val_acc", "val_auc", "eta0"]].agg(["mean", "std"]))
    summary.to_csv(os.path.join(out_dir, "summary.csv"))
    for metric in ("acc", "auc"):
        plot_perf(df, metric, os.path.join(out_dir, f"perf_test_{metric}.png"), args.source_tag)
    time_tables = [plot_time(df, metric, thr, os.path.join(out_dir, f"time_to_{metric}_{thr:g}.png"),
                             args.source_tag)
                   for metric, thr in THRESHOLDS]
    time_tables = pd.concat(time_tables, ignore_index=True)
    time_tables.to_csv(os.path.join(out_dir, "time_to_threshold.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(df[df.tag == args.source_tag].pivot_table(index=["precision", "scale_mode", "width"],
                                                        columns="arm", values="test_acc").round(4))


if __name__ == "__main__":
    main()
