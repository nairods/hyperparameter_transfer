"""Side project: LR curves of the standard (framework-default) models, and LR / beta transfer for
BitNet and legacy HGQ.

python -m analysis.std_hgqbit std_fp32          # overlay on v2_phase1_fp32 (SP / muP / u-muP)
python -m analysis.std_hgqbit std_benchproto    # benchmark protocol, metric best_val_loss
python -m analysis.std_hgqbit hgqbit_bitnet     # + eta*(BitNet) / eta*(FP32)
python -m analysis.std_hgqbit hgqbit_hgq        # per beta variant + bits / BOPs at eta*

Reference FP32 sweeps are read from the summary CSVs (results/<sweep>.csv) of this checkout, or of
--ref-root (e.g. the main checkout). Reuses fit/plot helpers from analysis.analyze; the loader is
separate so that analyze.collect's columns stay untouched.
"""
import argparse
import glob
import json
import math
import os

import numpy as np
import pandas as pd

from .analyze import (CFG_COLS, PROJECT_DIR, arm_label, optimum_table, plot_curves, plot_optimum,
                      transfer_degradation)

EXTRA_CFG = ["hidden_dims", "task", "schedule", "hgq_beta", "hgq_beta_exp", "hgq_bw_lr_mult", "hidden_lr_exp"]
SIDE_CACHE_VERSION = "side1"
FP32_REFS = {"sp": "v2_phase1_fp32", "mup": "v2_phase1_fp32", "umup": "v2_phase1_fp32",
             "std_torch": "std_fp32", "std_glorot": "std_fp32", "std_lecun": "std_fp32"}


def load(sweep, root=PROJECT_DIR):
    """One row per run, analyze.collect's columns plus the side-project options and HGQ stats."""
    res_dir = os.path.join(root, "results", sweep)
    cache = os.path.join(root, "results", f"{sweep}.csv")
    if os.path.exists(cache) and (not os.path.isdir(res_dir)
                                  or os.path.getmtime(cache) > os.path.getmtime(res_dir)):
        df = pd.read_csv(cache, low_memory=False)
        if not os.path.isdir(res_dir) or ("_cache_v" in df and (df["_cache_v"].astype(str) == SIDE_CACHE_VERSION).all()):
            df["tag"] = df["tag"].fillna("") if "tag" in df else ""
            return df
    rows = []
    for f in glob.glob(os.path.join(res_dir, "*.json")):
        r = json.load(open(f))
        c = r["config"]
        row = {k: c.get(k) for k in CFG_COLS + EXTRA_CFG}
        row["arm"] = arm_label(c)
        for k, v in (("hidden_dims", ""), ("task", "multiclass"), ("schedule", "warmup_cosine"),
                     ("hgq_beta", 3e-6), ("hgq_beta_exp", 0.0), ("hidden_lr_exp", 1.0), ("tag", "")):
            row[k] = row.get(k) if row.get(k) is not None else v
        row.update({k: r.get(k) for k in ("final_val_loss", "final_val_acc", "best_val_loss",
                                          "best_val_acc", "init_val_loss", "diverged", "wall_time_s",
                                          "final_val_auc", "final_bops")})
        h = r["history"]
        if r["diverged"]:
            row["best_val_loss"] = np.nan
        row["best_val_auc"] = max(h["val_auc"]) if h.get("val_auc") and not r["diverged"] else np.nan
        if h.get("kernel_bits"):
            row["kernel_bits_mean"] = float(np.mean(h["kernel_bits"][-1]))
        w_last = h["weights"][-1] if h.get("weights") else None
        if w_last:
            row["wq_zero_frac"] = float(np.mean([w["wq_zero_frac"] for w in w_last]))
        row["sweep"] = sweep
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):
        bad = df["diverged"].astype(bool) | ~np.isfinite(df["final_val_loss"].astype(float))
        df.loc[bad, ["final_val_loss", "final_val_acc"]] = np.nan
        df = df.sort_values(["arm", "precision", "width", "eta0", "seed"]).reset_index(drop=True)
        df["_cache_v"] = SIDE_CACHE_VERSION
        df.to_csv(cache, index=False)
    return df


def load_ref(sweep, ref_root):
    """FP32 reference sweep: summary CSV here, else in ref_root (read-only)."""
    for root in (PROJECT_DIR, ref_root):
        if root and (os.path.isdir(os.path.join(root, "results", sweep))
                     or os.path.exists(os.path.join(root, "results", f"{sweep}.csv"))):
            if root == PROJECT_DIR:
                return load(sweep, root)
            return pd.read_csv(os.path.join(root, "results", f"{sweep}.csv"), low_memory=False)
    return pd.DataFrame()


def beta_variant(df):
    """file-name safe label: beta3e-06, or beta3e-06_wexp2 for beta * (d_base/D)**2"""
    return df.apply(lambda r: f"beta{r['hgq_beta']:.0e}" + (f"_wexp{r['hgq_beta_exp']:g}"
                                                         if r["hgq_beta_exp"] else ""), axis=1)


def analyse_group(g, name, plot_dir, metric, facet="arm", d_base=64):
    gcols = [facet, "width"]
    opt = optimum_table(g, gcols, metric=metric)
    opt.to_csv(os.path.join(plot_dir, f"optimum_{name}.csv"), index=False)
    print(f"\n== {name}\n" + opt.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    plot_curves(g, facet, "width", metric, name, os.path.join(plot_dir, f"curves_{metric}_{name}.png"), opt)
    if g["width"].nunique() > 1:
        plot_optimum(opt, facet, os.path.join(plot_dir, f"eta_star_vs_width_{name}.png"), name)
        deg = transfer_degradation(g, opt, gcols, d_base, metric=metric)
        if len(deg):
            deg.to_csv(os.path.join(plot_dir, f"degradation_{name}.csv"), index=False)
            print(f"loss penalty of eta*(D={d_base}) at width D:\n" +
                  deg.pivot_table(index="width", columns=facet, values="degradation")
                  .to_string(float_format=lambda v: f"{v:.4f}"))
    return opt


def slopes(opt, facet="arm"):
    out = {}
    for fv, o in opt.groupby(facet):
        o = o[np.isfinite(o["eta_star"])]
        if len(o) >= 2:
            out[fv] = float(np.polyfit(np.log2(o["width"]), np.log2(o["eta_star"]), 1)[0])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sweep")
    p.add_argument("--ref-root", default="/eos/home-d/dsloot/hyperparameter_transfer",
                   help="checkout holding the FP32 reference summary CSVs (read-only)")
    p.add_argument("--d-base", type=int, default=64)
    a = p.parse_args()
    df = load(a.sweep)
    if df.empty:
        print("no results")
        return
    print(f"{len(df)} runs, {int(df['diverged'].astype(bool).sum())} diverged")
    plot_dir = os.path.join(PROJECT_DIR, "plots", a.sweep)
    os.makedirs(plot_dir, exist_ok=True)
    summary = {}

    if a.sweep.startswith("std_fp32"):
        ref = load_ref("v2_phase1_fp32", a.ref_root)
        ref = ref[ref["arm"].isin(["sp", "mup", "umup"]) & ref["width"].isin(df["width"].unique())]
        both = pd.concat([ref, df], ignore_index=True)
        opt = analyse_group(both, "fp32_std_vs_sp_mup_umup", plot_dir, "final_val_loss", d_base=a.d_base)
        summary["slope_log2_eta_star_vs_log2_D"] = slopes(opt)

    elif a.sweep.startswith("std_benchproto"):
        for prec, g in df.groupby("precision"):
            opt = analyse_group(g, f"benchproto_{prec}", plot_dir, "best_val_loss", d_base=a.d_base)
            summary[f"slope_{prec}"] = slopes(opt)
            best = g.groupby(["arm", "width", "eta0"])["best_val_auc"].mean().reset_index()
            summary[f"auc_at_eta1e-3_{prec}"] = {
                f"{r.arm}_D{r.width}": round(r.best_val_auc, 5)
                for r in best[np.isclose(best["eta0"], 1e-3)].itertuples()}

    elif a.sweep.startswith("hgqbit_bitnet") or a.sweep.startswith("hgqbit_hgq"):
        hgq = a.sweep.startswith("hgqbit_hgq")
        if hgq:
            df["variant"] = beta_variant(df)
        groups = df.groupby(["precision", "variant"]) if hgq else df.groupby(["precision"])
        fp32 = {}
        for arm, sw in FP32_REFS.items():
            r = load_ref(sw, a.ref_root)
            if len(r):
                r = r[(r["arm"] == arm) & r["width"].isin(df["width"].unique())]
                if len(r):
                    fp32[arm] = optimum_table(r, ["arm", "width"])
        fp32 = pd.concat(fp32.values(), ignore_index=True) if fp32 else pd.DataFrame()
        for key, g in groups:
            key = key if isinstance(key, tuple) else (key,)
            name = "_".join(str(k) for k in key)
            opt = analyse_group(g, name, plot_dir, "final_val_loss", d_base=a.d_base)
            summary[f"slope_{name}"] = slopes(opt)
            if len(fp32):   # transfer across precision: eta*(quantised) / eta*(FP32), same arm and width
                m = opt.merge(fp32[["arm", "width", "eta_star"]], on=["arm", "width"], suffixes=("", "_fp32"))
                m["log2_ratio"] = np.log2(m["eta_star"] / m["eta_star_fp32"])
                m.to_csv(os.path.join(plot_dir, f"precision_ratio_{name}.csv"), index=False)
                print("log2 eta*(quantised)/eta*(FP32):\n" +
                      m.pivot_table(index="width", columns="arm", values="log2_ratio")
                      .to_string(float_format=lambda v: f"{v:+.2f}"))
        if hgq:   # beta transfer: bit allocation and loss at each run's own eta* (nearest grid point)
            rows = []
            for (arm, var, w), g in df.groupby(["arm", "variant", "width"]):
                mean = g.groupby("eta0")[["final_val_loss", "kernel_bits_mean", "final_bops"]].mean()
                if mean["final_val_loss"].notna().any():
                    best = mean["final_val_loss"].idxmin()
                    rows.append({"arm": arm, "variant": var, "width": w, "eta0": best,
                                 **mean.loc[best].to_dict()})
            bt = pd.DataFrame(rows)
            bt.to_csv(os.path.join(plot_dir, "beta_transfer.csv"), index=False)
            for col in ("final_val_loss", "kernel_bits_mean"):
                print(f"\n{col} at eta*:\n" + bt.pivot_table(index="width", columns=["arm", "variant"],
                                                            values=col).to_string(float_format=lambda v: f"{v:.3f}"))

    with open(os.path.join(plot_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=float)
    print("\nsummary:", json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
