"""Study 6: Python vs HLS (hls4ml, bit-accurate) degradation by parametrisation and QAT workflow.

python -m analysis.hls_degradation [--sweeps hls_width,hls_bench_lr,hls_bench]

Pipeline position: last step of study 6 (docs/hls_pipeline.md), after sweeps/make_hls.py (training)
and sweeps/make_hls_eval.py -> hpt.hls_eval (emulation).

Reads results/hls_eval/<sweep>/*.json (hpt.hls_eval) and writes plots/hls_degradation/:
  width_disagreement_<policy>.png   1 - class agreement vs width; rows precision, columns tuned /
                                    transferred LR; one line per arm (seed mean, band min..max)
  width_dauc_<policy>.png           the same for the AUC change
  min_accum_bits.png                smallest scan accumulator width passing the benchmark gate
                                    (|dAUC| <= 0.005 and agreement >= 0.99) vs width
  ranges.png                        largest |pre-activation| of the hidden layers vs width (H1)
  umup_fixed_vs_float.png           u-muP weights rounded to the layer bits vs 32-bit (H2)
  bench_lr.png                      benchmark architecture, D = 64: disagreement vs LR per arm,
                                    benchmark workflows (eta 1e-3) as markers
  summary.csv, models.csv, headline.csv

Two kinds of models are left out of every plot and table except models.csv:
  - superseded hls_bench models, trained at an eta*(64) that a later, extended hls_bench_lr scan
    replaced (u-muP's first scan ended at its optimum): only models at the current eta*(64) count;
  - dead models (every hidden pre-activation 0, i.e. a constant predictor): Python and HLS trivially
    agree, which would read as a perfect export. models.csv marks them with dead = True.

summary.csv: one row per (sweep, precision, scale_mode, arm, latent_scale, lr, policy, weight_mode,
width) with the seed count and seed means of disagreement / dAUC / dloss, the gate pass fraction and
the largest out-of-range fraction. models.csv: one row per model (profiled ranges, BitNet twin check,
dead / superseded flags). headline.csv: hls_width, rounded weights, per (policy, precision, arm,
width): seed-mean disagreement, worst |dAUC| and gate pass fraction over both LR choices.
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analysis import style  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "plots", "hls_degradation")
ARM_COLOR = dict(zip(["sp", "sp_sqrtD", "mup", "umup", "std_lecun", "std_glorot", "std_torch"],
                     style.CATEGORICAL))
PREC_ROWS = [("fp32", "latent"), ("fixed8", "latent"), ("fixed4", "latent"), ("fixed4", "auto"),
             ("bitnet_bin", "latent"), ("bitnet_tern", "latent"), ("hgq", "latent")]
GATE_AUC, GATE_AGREE = 0.005, 0.99


def arm_label(arm, latent_scale):
    """Legend label of an arm; the standard QKeras workflow (std_lecun, unit range) gets its own."""
    if arm == "std_lecun" and latent_scale == "unit":
        return "standard QKeras (lecun, unit range, 1e-3)"
    return style.ARM_LABEL.get(arm, arm)


def load(sweeps, root=None):
    """(evaluations, models) DataFrames from the hls_eval JSONs of `sweeps` (root: results/hls_eval).

    evaluations: one row per (model, policy, weight mode), "same_as" duplicates skipped.
    models: one row per model with the largest |z| of the hidden layers (dense layers 1 .. n-2, i.e.
    the D x D weights; the input layer and the readout are excluded) and of the readout.
    """
    rows, models = [], []
    for sweep in sweeps:
        for path in sorted(glob.glob(os.path.join(root or os.path.join(ROOT, "results", "hls_eval"), sweep,
                                                  "*.json"))):
            with open(path) as f:
                result = json.load(f)
            config = result["config"]
            base = {"sweep": sweep, "run_id": result["run_id"], "arm": config["arm"],
                    "precision": config["precision"],
                    "scale_mode": config.get("scale_mode", "latent"),
                    "latent_scale": config.get("latent_scale", "init"),
                    "width": int(config["width"]), "eta0": float(config["eta0"]), "seed": int(config["seed"]),
                    "bench": bool(config.get("hidden_dims"))}
            max_abs_z = result.get("layer_max_abs_z") or []
            models.append({**base, "max_z_hidden": max(max_abs_z[1:-1]) if len(max_abs_z) > 2 else np.nan,
                           "max_z_out": max_abs_z[-1] if max_abs_z else np.nan,
                           "twin_disagree": (1 - result["twin_vs_python"]["class_agreement"]
                                             if "twin_vs_python" in result else np.nan)})
            for ev in result["evals"]:
                if "same_as" in ev:
                    continue
                overflow = ev.get("overflow") or {}
                rows.append({**base, "policy": ev["policy"], "weight_mode": ev.get("weight_mode", "-"),
                             "disagree": 1 - ev["class_agreement"], "dauc": ev["delta_auc"],
                             "dloss": ev["delta_loss"], "dacc": ev["delta_acc"], "rmse": ev["logit_rmse"],
                             "gate": bool(ev["gate_pass"]), "n_events": ev.get("n_events"),
                             "overflow_max": max(overflow.values()) if overflow else np.nan,
                             "nonexact": len(ev.get("nonexact_weights") or []),
                             "emu_rel": ev.get("emu_vs_hls4ml_rel")})
    return pd.DataFrame(rows), pd.DataFrame(models)


def current_bench_etas():
    """{(arm, precision): eta*(64)} that hls_bench is generated from now (None if unavailable)."""
    try:
        from sweeps.make_hls import bench_runs
        _, best_eta = bench_runs()
    except Exception as e:  # noqa: BLE001
        print("current hls_bench etas unavailable, keeping every hls_bench model:", e)
        return None
    return best_eta


def flag_models(models):
    """Add the `dead` and `superseded` columns to the per-model table (see the module docstring)."""
    models = models.copy()
    models["dead"] = models.max_z_hidden.fillna(1.0) == 0
    models["superseded"] = False
    best_eta = current_bench_etas()
    if best_eta is not None:
        bench = models.sweep == "hls_bench"
        current = [np.isclose(row.eta0, best_eta.get((row.arm, row.precision), np.nan), rtol=1e-3)
                   for row in models[bench].itertuples()]
        models.loc[bench, "superseded"] = ~np.array(current, dtype=bool)
    return models


def headline(df):
    """hls_width, rounded weights: seed mean disagreement, worst |dAUC|, gate fraction per width."""
    sel = df[(df.sweep == "hls_width") & df.weight_mode.isin(["fixed", "-"])]
    keys = ["policy", "precision", "scale_mode", "arm", "latent_scale", "width"]
    table = sel.groupby(keys).agg(n=("seed", "size"), disagree=("disagree", "mean"),
                                  max_abs_dauc=("dauc", lambda x: x.abs().max()),
                                  gate_frac=("gate", "mean")).reset_index()
    table.to_csv(os.path.join(OUT, "headline.csv"), index=False)


def lr_choice(df):
    """tuned / transfer / both (D=64) for hls_width models, from the sweep generator's eta* tables

    "both" when the model's eta0 is at the same time eta*(D) and eta*(64) (D = 64, a single eta at D,
    or the fixed-LR standard QKeras workflow); "?" if the generator cannot be run.
    """
    try:
        from sweeps.make_hls import width_runs
        runs, _ = width_runs()
    except Exception as e:  # noqa: BLE001
        print("lr_choice unavailable:", e)
        return pd.Series("?", index=df.index)
    etas_by_key = {}                            # (arm, precision, scale_mode, latent_scale) -> {width: {eta}}
    for run in runs:
        key = (run["arm"], run["precision"], run.get("scale_mode", "latent"), run.get("latent_scale", "init"))
        etas_by_key.setdefault(key, {}).setdefault(run["width"], set()).add(run["eta0"])
    out = []
    for _, row in df.iterrows():
        key = (row.arm, row.precision, row.scale_mode, row.latent_scale)
        etas_by_width = etas_by_key.get(key, {})
        etas_64 = sorted(etas_by_width.get(64, []))
        etas_w = etas_by_width.get(row.width, set())
        if row.latent_scale == "unit":
            out.append("both")
        elif row.width == 64:
            out.append("both")
        elif len(etas_64) == 1 and np.isclose(row.eta0, etas_64[0]) and len(etas_w) > 1:
            out.append("transfer")
        elif len(etas_w) == 1:
            out.append("both")                  # tuned eta* equals eta*(64)
        else:
            out.append("tuned")
    return pd.Series(out, index=df.index)


def _band(ax, g, ycol, color, label, x="width", logy=False):
    """Seed-mean line of g[ycol] vs g[x] with a min..max band (clipped at 1e-5 on log axes)."""
    summary = g.groupby(x)[ycol].agg(["mean", "min", "max"]).reset_index().sort_values(x)
    if logy:
        summary[["mean", "min", "max"]] = summary[["mean", "min", "max"]].clip(lower=1e-5)
    ax.plot(summary[x], summary["mean"], marker="o", ms=4, color=color, label=label)
    ax.fill_between(summary[x], summary["min"], summary["max"], color=color, alpha=0.15, lw=0)


def _arm_color(arm, latent_scale):
    """Arm colour; the standard QKeras workflow (unit range) is drawn in black."""
    return ARM_COLOR.get(arm, "#52514e") if latent_scale != "unit" else "#0b0b0b"


def width_plots(df, policy, metric, ylabel, logy, fname):
    """Grid of `metric` vs width under `policy` (HGQ rows: its proxy): rows precision, columns tuned /
    transferred LR, one band per arm; dotted lines mark the benchmark gate."""
    sel = df[(~df.bench) & (df.weight_mode.isin(["fixed", "-"]))]
    sel = sel[(sel.policy == policy) | (sel.policy == "hgq_proxy")]
    if sel.empty:
        return
    rows = [pr for pr in PREC_ROWS if not sel[(sel.precision == pr[0]) & (sel.scale_mode == pr[1])].empty]
    fig, axes = plt.subplots(len(rows), 2, figsize=(8.5, 2.1 * len(rows)), sharex=True, squeeze=False)
    for i, (prec, mode) in enumerate(rows):
        for j, choice in enumerate(("tuned", "transfer")):
            ax = axes[i, j]
            group = sel[(sel.precision == prec) & (sel.scale_mode == mode) & sel.lr.isin([choice, "both"])]
            for (arm, latent_scale), arm_group in group.groupby(["arm", "latent_scale"]):
                _band(ax, arm_group, metric, _arm_color(arm, latent_scale), arm_label(arm, latent_scale),
                      logy=logy)
            ax.set_xscale("log", base=2)
            if logy:
                ax.set_yscale("log")
            if metric == "dauc":
                ax.axhline(-GATE_AUC, color="#e34948", lw=0.8, ls=":")
                ax.axhline(0, color="#52514e", lw=0.6)
            if metric == "disagree":
                ax.axhline(1 - GATE_AGREE, color="#e34948", lw=0.8, ls=":")
            policy_label = "HGQ proxy" if prec == "hgq" else policy
            ax.set_title(f"{prec} {mode if prec.startswith('fixed') else ''} — {policy_label}, "
                         f"{'tuned' if choice == 'tuned' else 'transferred'} LR", fontsize=8.5)
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == len(rows) - 1:
                ax.set_xlabel("width D")
            if ax.lines:
                ax.legend(fontsize=6.5, loc="best")
    fig.suptitle(f"Python vs hls4ml ({policy}); dotted: benchmark gate", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname))
    plt.close(fig)


def min_bits(df):
    """Smallest scan<W> accumulator width passing the gate per model (32 if none of the scan does);
    plots it vs width and returns the per-model table (None without scan results)."""
    scan = df[(~df.bench) & df.policy.str.startswith("scan") & (df.weight_mode == "fixed")
              & df.lr.isin(["tuned", "both"])].copy()
    if scan.empty:
        return None
    scan["bits"] = scan.policy.str[4:].astype(int)
    keys = ["arm", "latent_scale", "precision", "scale_mode", "width", "seed"]
    passing = scan[scan.gate].groupby(keys).bits.min().reset_index()
    all_models = scan.groupby(keys).bits.max().reset_index()[keys]
    per_model = all_models.merge(passing, on=keys, how="left")
    per_model["bits"] = per_model.bits.fillna(32)                 # never passes within the scan
    rows = [pr for pr in PREC_ROWS
            if pr[0] != "hgq" and not per_model[(per_model.precision == pr[0])
                                                & (per_model.scale_mode == pr[1])].empty]
    fig, axes = plt.subplots(1, len(rows), figsize=(2.6 * len(rows), 2.6), sharey=True, squeeze=False)
    for ax, (prec, mode) in zip(axes[0], rows):
        group = per_model[(per_model.precision == prec) & (per_model.scale_mode == mode)]
        for (arm, latent_scale), arm_group in group.groupby(["arm", "latent_scale"]):
            _band(ax, arm_group, "bits", _arm_color(arm, latent_scale), arm_label(arm, latent_scale))
        ax.set_xscale("log", base=2)
        ax.set_title(f"{prec} {mode if prec.startswith('fixed') else ''}", fontsize=8.5)
        ax.set_xlabel("width D")
    axes[0, 0].set_ylabel("min accumulator bits passing gate\n(32 = none of 12..24)")
    axes[0, -1].legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "min_accum_bits.png"))
    plt.close(fig)
    return per_model


def ranges(models):
    """Largest |pre-activation| of the hidden layers vs width per precision (hypothesis H1)."""
    sel = models[~models.bench & models.max_z_hidden.notna()]
    if sel.empty:
        return
    rows = [pr for pr in PREC_ROWS
            if pr[0] != "hgq" and not sel[(sel.precision == pr[0]) & (sel.scale_mode == pr[1])].empty]
    fig, axes = plt.subplots(1, len(rows), figsize=(2.6 * len(rows), 2.6), squeeze=False)
    for ax, (prec, mode) in zip(axes[0], rows):
        group = sel[(sel.precision == prec) & (sel.scale_mode == mode)]
        for (arm, latent_scale), arm_group in group.groupby(["arm", "latent_scale"]):
            _band(ax, arm_group, "max_z_hidden", _arm_color(arm, latent_scale), arm_label(arm, latent_scale))
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=2)
        ax.set_title(f"{prec} {mode if prec.startswith('fixed') else ''}", fontsize=8.5)
        ax.set_xlabel("width D")
    axes[0, 0].set_ylabel("max |z| of hidden layers")
    axes[0, -1].legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "ranges.png"))
    plt.close(fig)


def umup_modes(df):
    """u-muP models with non-power-of-two weights: fixed vs float weight mode (hypothesis H2)."""
    umup = df[(df.arm == "umup") & (df.nonexact > 0) & ~df.bench
              & (df.policy.isin(["standard", "auto", "default16"]))]
    if umup.empty:
        return
    precs = [p for p in PREC_ROWS if not umup[(umup.precision == p[0]) & (umup.scale_mode == p[1])].empty]
    fig, axes = plt.subplots(1, len(precs), figsize=(2.8 * len(precs), 2.6), sharey=True, squeeze=False)
    for ax, (prec, mode) in zip(axes[0], precs):
        group = umup[(umup.precision == prec) & (umup.scale_mode == mode)]
        for k, (pol, weight_mode) in enumerate(sorted(set(zip(group.policy, group.weight_mode)))):
            mode_group = group[(group.policy == pol) & (group.weight_mode == weight_mode)]
            _band(ax, mode_group, "disagree", style.CATEGORICAL[k % len(style.CATEGORICAL)],
                  f"{pol}, {weight_mode} weights", logy=True)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_title(f"u-μP {prec} {mode if prec.startswith('fixed') else ''}", fontsize=8.5)
        ax.set_xlabel("width D (fan_in = 4^k only)")
    axes[0, 0].set_ylabel("1 - class agreement")
    axes[0, -1].legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "umup_fixed_vs_float.png"))
    plt.close(fig)


def bench_lr(df):
    """Benchmark architecture at D = 64: disagreement vs LR per arm and policy; the benchmark workflows
    (std_lecun at eta 1e-3) as star markers."""
    bench = df[df.bench & (df.width == 64) & df.weight_mode.isin(["fixed", "-"])]
    if bench.empty:
        return
    precs = [p for p in ("fp32", "fixed7", "fixed4") if not bench[bench.precision == p].empty]
    pols = ["standard", "default16"]
    fig, axes = plt.subplots(len(pols), len(precs), figsize=(3.0 * len(precs), 2.5 * len(pols)),
                             squeeze=False, sharex=True)
    for i, pol in enumerate(pols):
        for j, prec in enumerate(precs):
            ax = axes[i, j]
            group = bench[(bench.precision == prec) & (bench.policy == pol)]
            for arm in ("sp", "mup", "umup"):
                arm_group = group[(group.arm == arm) & (group.latent_scale == "init")]
                if len(arm_group):
                    _band(ax, arm_group, "disagree", ARM_COLOR[arm], arm_label(arm, "init"), x="eta0", logy=True)
            std = group[group.arm == "std_lecun"]
            if len(std):
                ax.scatter(std.eta0, std.disagree.clip(lower=1e-5), marker="*", s=40, color="#0b0b0b",
                           label=arm_label("std_lecun", std.latent_scale.iloc[0]), zorder=5)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.axhline(1 - GATE_AGREE, color="#e34948", lw=0.8, ls=":")
            ax.set_title(f"{prec}, {pol}", fontsize=8.5)
            if i == len(pols) - 1:
                ax.set_xlabel(r"$\eta_0$")
            if j == 0:
                ax.set_ylabel("1 - class agreement")
            if ax.lines or ax.collections:
                ax.legend(fontsize=6)
    fig.suptitle("Benchmark architecture (64-32-32, q/g vs W/Z/t), D = 64", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "bench_lr.png"))
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweeps", default="hls_width,hls_bench_lr,hls_bench")
    ap.add_argument("--root", default=None, help="results/hls_eval by default")
    cli = ap.parse_args(argv)
    style.apply()
    os.makedirs(OUT, exist_ok=True)
    df, models = load(cli.sweeps.split(","), cli.root)
    if df.empty:
        print("no hls_eval results")
        return
    # the emulator must equal hls4ml's compiled C++ up to float32 output rounding
    bad = df[df.emu_rel.notna() & (df.emu_rel > 1e-6)]
    if len(bad):
        print(f"WARNING: {len(bad)} evaluations where the emulator differs from hls4ml")
    models = flag_models(models)
    models.to_csv(os.path.join(OUT, "models.csv"), index=False)
    dropped = models[models.dead | models.superseded]
    for flag in ("dead", "superseded"):
        print(f"{int(models[flag].sum())} {flag} models left out:",
              ", ".join(sorted(models[models[flag]].run_id)) or "-")
    df = df[~df.run_id.isin(dropped.run_id)].copy()
    models = models[~models.run_id.isin(dropped.run_id)]
    df["lr"] = lr_choice(df)
    for pol in ("standard", "default16"):
        width_plots(df, pol, "disagree", "1 - class agreement", True, f"width_disagreement_{pol}.png")
        width_plots(df, pol, "dauc", "ΔAUC (HLS - Python)", False, f"width_dauc_{pol}.png")
    min_bits(df)
    ranges(models)
    umup_modes(df)
    bench_lr(df)
    keys = ["sweep", "precision", "scale_mode", "arm", "latent_scale", "lr", "policy", "weight_mode", "width"]
    summary = df.groupby(keys).agg(n=("seed", "size"), disagree=("disagree", "mean"), dauc=("dauc", "mean"),
                                   dloss=("dloss", "mean"), gate_frac=("gate", "mean"),
                                   overflow_max=("overflow_max", "max")).reset_index()
    summary.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    headline(df)
    print(f"{len(df)} evaluations of {df.run_id.nunique()} models -> {OUT}")


if __name__ == "__main__":
    main()
