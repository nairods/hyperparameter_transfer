"""Side project: LR transfer of framework-default ("standard") inits, and LR / beta transfer for BitNet and HGQ.

Question: are the Keras / PyTorch default initialisations width-transferable (they are "SP" in the
muP sense), and does LR transfer across width / precision survive BitNet (binary / ternary BitLinear)
and legacy HGQ (learned per-weight bit-widths with a BOPs penalty beta * BOPs)?

Sweeps (one per call; the branch is chosen by the sweep-name prefix):
  python -m analysis.std_hgqbit std_fp32          # overlay on v2_phase1_fp32 (SP / muP / u-muP)
  python -m analysis.std_hgqbit std_benchproto    # benchmark protocol, metric best_val_loss
  python -m analysis.std_hgqbit hgqbit_bitnet     # + eta*(BitNet) / eta*(FP32)
  python -m analysis.std_hgqbit hgqbit_hgq        # per beta variant + bits / BOPs at eta*

Outputs (plots/<sweep>/), per group <name> (e.g. a precision, or precision_betavariant for HGQ):
  optimum_<name>.csv, curves_<metric>_<name>.png    LR curves and fitted eta* per (arm, width)
  eta_star_vs_width_<name>.png, degradation_<name>.csv
                                                    eta* vs width; loss penalty of eta*(D=d_base) at width D
  precision_ratio_<name>.csv                        (BitNet / HGQ) log2 eta*(quantised) / eta*(FP32)
  beta_transfer.csv                                 (HGQ) loss, mean kernel bits and BOPs at the best grid LR
  summary.json                                      slopes of log2 eta* vs log2 D, and other headline numbers

Reference FP32 sweeps are read from this checkout, or else from --ref-root (e.g. the main checkout;
read-only), with the same raw-JSON / summary-CSV rule as load(). Reuses fit/plot helpers from
analysis.analyze; the loader is separate so that analyze.collect's columns stay untouched.
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd

from .analyze import (CACHE_VERSION, CFG_COLS, PROJECT_DIR, arm_label, optimum_table, plot_curves,
                      plot_optimum, transfer_degradation)

EXTRA_CFG = ["hidden_dims", "task", "schedule", "hgq_beta", "hgq_beta_exp", "hgq_bw_lr_mult", "hidden_lr_exp"]
SIDE_CACHE_VERSION = "side1"
# load() defaults for the side-project options that older runs predate
EXTRA_DEFAULTS = {"hidden_dims": "", "task": "multiclass", "schedule": "warmup_cosine", "hgq_beta": 3e-6,
                  "hgq_beta_exp": 0.0, "hidden_lr_exp": 1.0}
# arm -> sweep holding its FP32 reference (for the precision ratio eta*(quantised) / eta*(FP32))
FP32_REFS = {"sp": "v2_phase1_fp32", "mup": "v2_phase1_fp32", "umup": "v2_phase1_fp32",
             "std_torch": "std_fp32", "std_glorot": "std_fp32", "std_lecun": "std_fp32"}


def load(sweep, root=PROJECT_DIR, write_cache=True, reference=False):
    """One row per run, analyze.collect's columns plus the side-project options and HGQ stats.

    Extra columns: EXTRA_CFG (with defaults for runs that predate an option), best_val_auc,
    kernel_bits_mean (HGQ: mean learned kernel bit-width at the end), final_bops, wq_zero_frac (mean
    fraction of quantised weights that are zero, over layers). best_val_loss / final_val_loss /
    final_val_acc are NaN for diverged runs. The table is cached in <root>/results/<sweep>.csv
    (unless write_cache is False).

    Source, as in analyze.collect: the raw JSONs in <root>/results/<sweep>/, unless the CSV is newer
    and was written by this loader (SIDE_CACHE_VERSION) or, with reference=True (a read-only reference
    checkout), by analyze.collect (CACHE_VERSION). Without the raw JSONs (a fresh clone) the CSV is
    used in any case: silently if it has one of those two versions, otherwise with a warning on stderr
    and with its missing CFG_COLS / EXTRA_CFG columns added (EXTRA_DEFAULTS, else NaN).
    FileNotFoundError if there is neither.
    """
    res_dir = os.path.join(root, "results", sweep)
    cache = os.path.join(root, "results", f"{sweep}.csv")
    have_raw = os.path.isdir(res_dir)
    if os.path.exists(cache) and (not have_raw or os.path.getmtime(cache) > os.path.getmtime(res_dir)):
        df = pd.read_csv(cache, low_memory=False)
        versions = set(df["_cache_v"].astype(str)) if "_cache_v" in df else set()
        accepted = {SIDE_CACHE_VERSION}
        if reference or not have_raw:
            accepted.add(str(CACHE_VERSION))
        if not have_raw and not (versions and versions <= accepted):
            # without raw JSONs the CSV is all there is
            print(f"warning: {cache} has cache version {', '.join(sorted(versions)) or 'none'} (this loader "
                  f"writes {SIDE_CACHE_VERSION}) and {res_dir} is absent: using it as is, missing columns "
                  f"are filled with defaults / NaN", file=sys.stderr)
            for col in CFG_COLS + EXTRA_CFG:
                if col not in df:
                    df[col] = EXTRA_DEFAULTS.get(col, np.nan)
            versions = accepted
        if versions and versions <= accepted:
            df["tag"] = df["tag"].fillna("") if "tag" in df else ""
            return df
    if not have_raw:
        raise FileNotFoundError(f"neither {res_dir} (raw run JSONs) nor {cache} (summary CSV) exists")
    rows = []
    for path in glob.glob(os.path.join(res_dir, "*.json")):
        with open(path) as fh:
            run = json.load(fh)
        cfg = run["config"]
        row = {k: cfg.get(k) for k in CFG_COLS + EXTRA_CFG}
        row["arm"] = arm_label(cfg)
        for key, default in (*EXTRA_DEFAULTS.items(), ("tag", "")):
            row[key] = row.get(key) if row.get(key) is not None else default
        row.update({k: run.get(k) for k in ("final_val_loss", "final_val_acc", "best_val_loss",
                                            "best_val_acc", "init_val_loss", "diverged", "wall_time_s",
                                            "final_val_auc", "final_bops")})
        history = run["history"]
        if run["diverged"]:
            row["best_val_loss"] = np.nan
        row["best_val_auc"] = (max(history["val_auc"]) if history.get("val_auc") and not run["diverged"]
                               else np.nan)
        if history.get("kernel_bits"):
            row["kernel_bits_mean"] = float(np.mean(history["kernel_bits"][-1]))
        w_last = history["weights"][-1] if history.get("weights") else None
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
        if write_cache:
            df.to_csv(cache, index=False)
    return df


def load_ref(sweep, ref_root):
    """Reference sweep (FP32 eta*): load() from this checkout if it has results/<sweep>/ or
    results/<sweep>.csv, else from ref_root. ref_root is read-only: no cache is written there, and its
    up-to-date summary CSV is used as written by either loader (load(..., reference=True)).

    Raises FileNotFoundError if neither checkout has the sweep.
    """
    for root in (PROJECT_DIR, ref_root):
        if root and (os.path.isdir(os.path.join(root, "results", sweep))
                     or os.path.exists(os.path.join(root, "results", f"{sweep}.csv"))):
            if root == PROJECT_DIR:
                return load(sweep, root)
            return load(sweep, root, write_cache=False, reference=True)
    raise FileNotFoundError(f"reference sweep {sweep}: no results/{sweep}/ or results/{sweep}.csv in "
                            f"{PROJECT_DIR} or --ref-root {ref_root}")


def beta_variant(df):
    """file-name safe label: beta3e-06, or beta3e-06_wexp2 for beta * (d_base/D)**2"""
    return df.apply(lambda run: f"beta{run['hgq_beta']:.0e}" + (f"_wexp{run['hgq_beta_exp']:g}"
                                                             if run["hgq_beta_exp"] else ""), axis=1)


def analyse_group(g, name, plot_dir, metric, facet="arm", d_base=64):
    """Fit eta* per (facet, width) for the runs `g`, plot LR curves / eta* vs width, write CSVs.

    Writes optimum_<name>.csv, curves_<metric>_<name>.png and, if there are several widths,
    eta_star_vs_width_<name>.png and degradation_<name>.csv (loss penalty at width D of the eta*
    fitted at d_base) into plot_dir. Returns the analyze.optimum_table DataFrame.
    """
    group_cols = [facet, "width"]
    opt = optimum_table(g, group_cols, metric=metric)
    opt.to_csv(os.path.join(plot_dir, f"optimum_{name}.csv"), index=False)
    print(f"\n== {name}\n" + opt.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    plot_curves(g, facet, "width", metric, name, os.path.join(plot_dir, f"curves_{metric}_{name}.png"), opt)
    if g["width"].nunique() > 1:
        plot_optimum(opt, facet, os.path.join(plot_dir, f"eta_star_vs_width_{name}.png"), name)
        degradation = transfer_degradation(g, opt, group_cols, d_base, metric=metric)
        if len(degradation):
            degradation.to_csv(os.path.join(plot_dir, f"degradation_{name}.csv"), index=False)
            print(f"loss penalty of eta*(D={d_base}) at width D:\n" +
                  degradation.pivot_table(index="width", columns=facet, values="degradation")
                  .to_string(float_format=lambda v: f"{v:.4f}"))
    return opt


def slopes(opt, facet="arm"):
    """{facet value: slope b of the fit log2 eta* = a + b log2 D} (0 = LR transfers across width)."""
    out = {}
    for facet_value, optima in opt.groupby(facet):
        optima = optima[np.isfinite(optima["eta_star"])]
        if len(optima) >= 2:
            out[facet_value] = float(np.polyfit(np.log2(optima["width"]), np.log2(optima["eta_star"]), 1)[0])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sweep")
    parser.add_argument("--ref-root", default="/eos/home-d/dsloot/hyperparameter_transfer",
                        help="checkout holding the FP32 reference summary CSVs (read-only)")
    parser.add_argument("--d-base", type=int, default=64)
    args = parser.parse_args()
    df = load(args.sweep)
    if df.empty:
        print("no results")
        return
    print(f"{len(df)} runs, {int(df['diverged'].astype(bool).sum())} diverged")
    plot_dir = os.path.join(PROJECT_DIR, "plots", args.sweep)
    os.makedirs(plot_dir, exist_ok=True)
    summary = {}

    if args.sweep.startswith("std_fp32"):
        # standard inits vs SP / muP / u-muP under the same protocol, on the shared widths
        ref = load_ref("v2_phase1_fp32", args.ref_root)
        ref = ref[ref["arm"].isin(["sp", "mup", "umup"]) & ref["width"].isin(df["width"].unique())]
        both = pd.concat([ref, df], ignore_index=True)
        opt = analyse_group(both, "fp32_std_vs_sp_mup_umup", plot_dir, "final_val_loss", d_base=args.d_base)
        summary["slope_log2_eta_star_vs_log2_D"] = slopes(opt)

    elif args.sweep.startswith("std_benchproto"):
        # benchmark protocol (constant LR, no schedule): judge by the best epoch, not the last one
        for prec, prec_runs in df.groupby("precision"):
            opt = analyse_group(prec_runs, f"benchproto_{prec}", plot_dir, "best_val_loss", d_base=args.d_base)
            summary[f"slope_{prec}"] = slopes(opt)
            # AUC at the benchmark's fixed LR of 1e-3, to compare with its published numbers
            auc_means = prec_runs.groupby(["arm", "width", "eta0"])["best_val_auc"].mean().reset_index()
            summary[f"auc_at_eta1e-3_{prec}"] = {
                f"{rec.arm}_D{rec.width}": round(rec.best_val_auc, 5)
                for rec in auc_means[np.isclose(auc_means["eta0"], 1e-3)].itertuples()}

    elif args.sweep.startswith("hgqbit_bitnet") or args.sweep.startswith("hgqbit_hgq"):
        is_hgq = args.sweep.startswith("hgqbit_hgq")
        if is_hgq:
            df["variant"] = beta_variant(df)
        groups = df.groupby(["precision", "variant"]) if is_hgq else df.groupby(["precision"])
        # FP32 eta* per (arm, width) of the matching reference sweep, for the precision ratio
        fp32_optima = {}
        for arm, ref_sweep in FP32_REFS.items():
            try:
                ref = load_ref(ref_sweep, args.ref_root)
            except FileNotFoundError as err:
                print(f"no FP32 reference for {arm}: {err}")
                continue
            if len(ref):
                ref = ref[(ref["arm"] == arm) & ref["width"].isin(df["width"].unique())]
                if len(ref):
                    fp32_optima[arm] = optimum_table(ref, ["arm", "width"])
        fp32_optima = pd.concat(fp32_optima.values(), ignore_index=True) if fp32_optima else pd.DataFrame()
        for key, group in groups:
            key = key if isinstance(key, tuple) else (key,)
            name = "_".join(str(k) for k in key)
            opt = analyse_group(group, name, plot_dir, "final_val_loss", d_base=args.d_base)
            summary[f"slope_{name}"] = slopes(opt)
            if len(fp32_optima):   # transfer across precision: eta*(quantised) / eta*(FP32), same arm and width
                ratio = opt.merge(fp32_optima[["arm", "width", "eta_star"]], on=["arm", "width"],
                                  suffixes=("", "_fp32"))
                ratio["log2_ratio"] = np.log2(ratio["eta_star"] / ratio["eta_star_fp32"])
                ratio.to_csv(os.path.join(plot_dir, f"precision_ratio_{name}.csv"), index=False)
                print("log2 eta*(quantised)/eta*(FP32):\n" +
                      ratio.pivot_table(index="width", columns="arm", values="log2_ratio")
                      .to_string(float_format=lambda v: f"{v:+.2f}"))
        if is_hgq:   # beta transfer: bit allocation and loss at the best grid LR of each (arm, variant, width)
            rows = []
            for (arm, variant, width), group in df.groupby(["arm", "variant", "width"]):
                mean = group.groupby("eta0")[["final_val_loss", "kernel_bits_mean", "final_bops"]].mean()
                if mean["final_val_loss"].notna().any():
                    best_eta = mean["final_val_loss"].idxmin()
                    rows.append({"arm": arm, "variant": variant, "width": width, "eta0": best_eta,
                                 **mean.loc[best_eta].to_dict()})
            beta_table = pd.DataFrame(rows)
            beta_table.to_csv(os.path.join(plot_dir, "beta_transfer.csv"), index=False)
            for col in ("final_val_loss", "kernel_bits_mean"):
                print(f"\n{col} at eta*:\n" + beta_table.pivot_table(index="width", columns=["arm", "variant"],
                                                                    values=col)
                      .to_string(float_format=lambda v: f"{v:.3f}"))

    with open(os.path.join(plot_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=float)
    print("\nsummary:", json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
