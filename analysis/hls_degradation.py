"""Study 6: Python vs HLS (hls4ml, bit-accurate) degradation by parametrisation and QAT workflow.

python -m analysis.hls_degradation [--sweeps hls_width,hls_bench_lr,hls_bench]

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
  summary.csv, models.csv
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
    if arm == "std_lecun" and latent_scale == "unit":
        return "standard QKeras (lecun, unit range, 1e-3)"
    return style.ARM_LABEL.get(arm, arm)


def load(sweeps, root=None):
    rows, models = [], []
    for sweep in sweeps:
        for f in sorted(glob.glob(os.path.join(root or os.path.join(ROOT, "results", "hls_eval"), sweep, "*.json"))):
            r = json.load(open(f))
            c = r["config"]
            base = {"sweep": sweep, "run_id": r["run_id"], "arm": c["arm"], "precision": c["precision"],
                    "scale_mode": c.get("scale_mode", "latent"), "latent_scale": c.get("latent_scale", "init"),
                    "width": int(c["width"]), "eta0": float(c["eta0"]), "seed": int(c["seed"]),
                    "bench": bool(c.get("hidden_dims"))}
            zs = r.get("layer_max_abs_z") or []
            models.append({**base, "max_z_hidden": max(zs[1:-1]) if len(zs) > 2 else np.nan,
                           "max_z_out": zs[-1] if zs else np.nan,
                           "twin_disagree": 1 - r["twin_vs_python"]["class_agreement"] if "twin_vs_python" in r else np.nan})
            for e in r["evals"]:
                if "same_as" in e:
                    continue
                ov = e.get("overflow") or {}
                rows.append({**base, "policy": e["policy"], "weight_mode": e.get("weight_mode", "-"),
                             "disagree": 1 - e["class_agreement"], "dauc": e["delta_auc"],
                             "dloss": e["delta_loss"], "dacc": e["delta_acc"], "rmse": e["logit_rmse"],
                             "gate": bool(e["gate_pass"]), "n_events": e.get("n_events"),
                             "overflow_max": max(ov.values()) if ov else np.nan,
                             "nonexact": len(e.get("nonexact_weights") or []),
                             "emu_rel": e.get("emu_vs_hls4ml_rel")})
    return pd.DataFrame(rows), pd.DataFrame(models)


def lr_choice(df):
    """tuned / transfer / both (D=64) for hls_width models, from the sweep generator's eta* tables"""
    try:
        from sweeps.make_hls import width_runs
        runs, _ = width_runs()
    except Exception as e:  # noqa: BLE001
        print("lr_choice unavailable:", e)
        return pd.Series("?", index=df.index)
    star = {}
    for r in runs:
        k = (r["arm"], r["precision"], r.get("scale_mode", "latent"), r.get("latent_scale", "init"))
        star.setdefault(k, {}).setdefault(r["width"], set()).add(r["eta0"])
    out = []
    for _, r in df.iterrows():
        k = (r.arm, r.precision, r.scale_mode, r.latent_scale)
        ws = star.get(k, {})
        e64 = sorted(ws.get(64, []))
        etas_w = ws.get(r.width, set())
        if r.latent_scale == "unit":
            out.append("both")
        elif r.width == 64:
            out.append("both")
        elif len(e64) == 1 and np.isclose(r.eta0, e64[0]) and len(etas_w) > 1:
            out.append("transfer")
        elif len(etas_w) == 1:
            out.append("both")                  # tuned eta* equals eta*(64)
        else:
            out.append("tuned")
    return pd.Series(out, index=df.index)


def _band(ax, g, ycol, color, label, x="width", logy=False):
    s = g.groupby(x)[ycol].agg(["mean", "min", "max"]).reset_index().sort_values(x)
    if logy:
        s[["mean", "min", "max"]] = s[["mean", "min", "max"]].clip(lower=1e-5)
    ax.plot(s[x], s["mean"], marker="o", ms=4, color=color, label=label)
    ax.fill_between(s[x], s["min"], s["max"], color=color, alpha=0.15, lw=0)


def width_plots(df, policy, metric, ylabel, logy, fname):
    w = df[(~df.bench) & (df.weight_mode.isin(["fixed", "-"]))]
    w = w[(w.policy == policy) | (w.policy == "hgq_proxy")]
    if w.empty:
        return
    rows = [pr for pr in PREC_ROWS if not w[(w.precision == pr[0]) & (w.scale_mode == pr[1])].empty]
    fig, axes = plt.subplots(len(rows), 2, figsize=(8.5, 2.1 * len(rows)), sharex=True, squeeze=False)
    for i, (prec, mode) in enumerate(rows):
        for j, choice in enumerate(("tuned", "transfer")):
            ax = axes[i, j]
            g = w[(w.precision == prec) & (w.scale_mode == mode) & w.lr.isin([choice, "both"])]
            for (arm, ls), ga in g.groupby(["arm", "latent_scale"]):
                _band(ax, ga, metric, ARM_COLOR.get(arm, "#52514e") if ls != "unit" else "#0b0b0b",
                      arm_label(arm, ls), logy=logy)
            ax.set_xscale("log", base=2)
            if logy:
                ax.set_yscale("log")
            if metric == "dauc":
                ax.axhline(-GATE_AUC, color="#e34948", lw=0.8, ls=":")
                ax.axhline(0, color="#52514e", lw=0.6)
            if metric == "disagree":
                ax.axhline(1 - GATE_AGREE, color="#e34948", lw=0.8, ls=":")
            pol = "HGQ proxy" if prec == "hgq" else policy
            ax.set_title(f"{prec} {mode if prec.startswith('fixed') else ''} — {pol}, "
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
    s = df[(~df.bench) & df.policy.str.startswith("scan") & (df.weight_mode == "fixed") & df.lr.isin(["tuned", "both"])].copy()
    if s.empty:
        return None
    s["bits"] = s.policy.str[4:].astype(int)
    keys = ["arm", "latent_scale", "precision", "scale_mode", "width", "seed"]
    ok = s[s.gate].groupby(keys).bits.min().reset_index()
    allk = s.groupby(keys).bits.max().reset_index()[keys]
    m = allk.merge(ok, on=keys, how="left")
    m["bits"] = m.bits.fillna(32)                 # never passes within the scan
    rows = [pr for pr in PREC_ROWS if pr[0] != "hgq" and not m[(m.precision == pr[0]) & (m.scale_mode == pr[1])].empty]
    fig, axes = plt.subplots(1, len(rows), figsize=(2.6 * len(rows), 2.6), sharey=True, squeeze=False)
    for ax, (prec, mode) in zip(axes[0], rows):
        g = m[(m.precision == prec) & (m.scale_mode == mode)]
        for (arm, ls), ga in g.groupby(["arm", "latent_scale"]):
            _band(ax, ga, "bits", ARM_COLOR.get(arm, "#52514e") if ls != "unit" else "#0b0b0b", arm_label(arm, ls))
        ax.set_xscale("log", base=2)
        ax.set_title(f"{prec} {mode if prec.startswith('fixed') else ''}", fontsize=8.5)
        ax.set_xlabel("width D")
    axes[0, 0].set_ylabel("min accumulator bits passing gate\n(32 = none of 12..24)")
    axes[0, -1].legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "min_accum_bits.png"))
    plt.close(fig)
    return m


def ranges(models):
    w = models[~models.bench & models.max_z_hidden.notna()]
    if w.empty:
        return
    rows = [pr for pr in PREC_ROWS if pr[0] != "hgq" and not w[(w.precision == pr[0]) & (w.scale_mode == pr[1])].empty]
    fig, axes = plt.subplots(1, len(rows), figsize=(2.6 * len(rows), 2.6), squeeze=False)
    for ax, (prec, mode) in zip(axes[0], rows):
        g = w[(w.precision == prec) & (w.scale_mode == mode)]
        for (arm, ls), ga in g.groupby(["arm", "latent_scale"]):
            _band(ax, ga, "max_z_hidden", ARM_COLOR.get(arm, "#52514e") if ls != "unit" else "#0b0b0b",
                  arm_label(arm, ls))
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
    u = df[(df.arm == "umup") & (df.nonexact > 0) & ~df.bench & (df.policy.isin(["standard", "auto", "default16"]))]
    if u.empty:
        return
    precs = [p for p in PREC_ROWS if not u[(u.precision == p[0]) & (u.scale_mode == p[1])].empty]
    fig, axes = plt.subplots(1, len(precs), figsize=(2.8 * len(precs), 2.6), sharey=True, squeeze=False)
    for ax, (prec, mode) in zip(axes[0], precs):
        g = u[(u.precision == prec) & (u.scale_mode == mode)]
        for k, (pol, wm) in enumerate(sorted(set(zip(g.policy, g.weight_mode)))):
            gg = g[(g.policy == pol) & (g.weight_mode == wm)]
            _band(ax, gg, "disagree", style.CATEGORICAL[k % len(style.CATEGORICAL)], f"{pol}, {wm} weights", logy=True)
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
    b = df[df.bench & (df.width == 64) & df.weight_mode.isin(["fixed", "-"])]
    if b.empty:
        return
    precs = [p for p in ("fp32", "fixed7", "fixed4") if not b[b.precision == p].empty]
    pols = ["standard", "default16"]
    fig, axes = plt.subplots(len(pols), len(precs), figsize=(3.0 * len(precs), 2.5 * len(pols)),
                             squeeze=False, sharex=True)
    for i, pol in enumerate(pols):
        for j, prec in enumerate(precs):
            ax = axes[i, j]
            g = b[(b.precision == prec) & (b.policy == pol)]
            for arm in ("sp", "mup", "umup"):
                ga = g[(g.arm == arm) & (g.latent_scale == "init")]
                if len(ga):
                    _band(ax, ga, "disagree", ARM_COLOR[arm], arm_label(arm, "init"), x="eta0", logy=True)
            std = g[g.arm == "std_lecun"]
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
    a = ap.parse_args(argv)
    style.apply()
    os.makedirs(OUT, exist_ok=True)
    df, models = load(a.sweeps.split(","), a.root)
    if df.empty:
        print("no hls_eval results")
        return
    bad = df[df.emu_rel.notna() & (df.emu_rel > 1e-6)]
    if len(bad):
        print(f"WARNING: {len(bad)} evaluations where the emulator differs from hls4ml")
    df["lr"] = lr_choice(df)
    models.to_csv(os.path.join(OUT, "models.csv"), index=False)
    for pol in ("standard", "default16"):
        width_plots(df, pol, "disagree", "1 - class agreement", True, f"width_disagreement_{pol}.png")
        width_plots(df, pol, "dauc", "ΔAUC (HLS - Python)", False, f"width_dauc_{pol}.png")
    min_bits(df)
    ranges(models)
    umup_modes(df)
    bench_lr(df)
    keys = ["sweep", "precision", "scale_mode", "arm", "latent_scale", "lr", "policy", "weight_mode", "width"]
    summ = df.groupby(keys).agg(n=("seed", "size"), disagree=("disagree", "mean"), dauc=("dauc", "mean"),
                                dloss=("dloss", "mean"), gate_frac=("gate", "mean"),
                                overflow_max=("overflow_max", "max")).reset_index()
    summ.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    print(f"{len(df)} evaluations of {df.run_id.nunique()} models -> {OUT}")


if __name__ == "__main__":
    main()
