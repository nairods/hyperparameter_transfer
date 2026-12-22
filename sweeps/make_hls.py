"""Training sweeps of study 6 (Python vs HLS degradation); every run saves its model (--save-model auto).

hls_width     project MLP (3 x D, 5 classes), D = 32 .. 1024, at the arm's tuned eta*(D) and at
              eta*(64) transferred; 3 seeds. eta* = argmin over the LR grid of the seed-mean final
              validation loss in the existing sweeps:
                fp32 sp / mup / umup      v2_phase1_fp32      std_lecun   std_fp32
                fixed8 / fixed4 latent, fixed4 auto (sp / mup / umup)      v2_phase2_fixed
                bitnet_bin / bitnet_tern (sp / mup / umup / std_torch)     hgqbit_bitnet
                hgq beta 3e-6 * (64/D)^2 (sp / mup / umup / std_glorot)    hgqbit_hgq
              plus the standard QKeras workflow: std_lecun, --latent-scale unit, eta 1e-3, fixed8 / fixed4.
hls_bench_lr  benchmark protocol (64-32-32 scaled by D/64, q/g vs W/Z/t, 20 epochs, constant LR):
              LR scan at D = 64 for sp / mup / umup x fp32 / fixed7 / fixed4, 2 seeds (every model saved:
              degradation vs LR), plus the benchmark workflows at eta 1e-3: std_lecun unit (fixed7 /
              fixed4 / fp32), bitnet_bin / bitnet_tern (std_torch), hgq raw beta (std_glorot).
hls_bench     (after hls_bench_lr) D = 32 / 128 at eta*(64) of hls_bench_lr; written by --bench.

python -m sweeps.make_hls [--bench] [--dry]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hpt.train import CONFIG_KEYS, parse_args, run_id  # noqa: E402
from sweeps.make_sweep import PROJECT, to_cli, write_jobs  # noqa: E402

MAIN = "/eos/home-d/dsloot/hyperparameter_transfer/results"
RESULT_ROOTS = (MAIN, "/eos/home-d/dsloot/hpt_side/results")   # side-project raw JSONs live in hpt_side
WIDTHS = [32, 64, 128, 256, 512, 1024]
SEEDS = [0, 1, 2]
BENCH = {"hidden_dims": "64,32,32", "task": "qg_vs_wzt", "schedule": "constant", "epochs": 20,
         "adam_eps": 1e-07}
DIVERGED_LOSS = 5.0


def load(sweep):
    d = pd.read_csv(os.path.join(MAIN, sweep + ".csv"), low_memory=False)
    # default settings only (variants live in their own sweeps, but be safe)
    for col, ok in (("umup_input_lr", ["const"]), ("readout_zero_init", [False, "False"]),
                    ("mup_readout", ["base"]), ("range_mode", ["init"])):
        if col in d:
            d = d[d[col].isin(ok) | d[col].isna()]
    for col in ("norm", "tag"):
        if col in d:
            d = d[d[col].isna() | (d[col].astype(str).isin(["none", "", "nan"]))]
    for col in ("weight_decay",):
        if col in d:
            d = d[d[col].isna() | (d[col] == 0)]
    if "no_bias" in d:
        d = d[d.no_bias.isna() | ~d.no_bias.astype(str).isin(["True"])]
    return d


def eta_star(d, keys):
    """{key tuple: eta*} from seed-mean final validation loss (diverged -> DIVERGED_LOSS)."""
    d = d.copy()
    loss = d.final_val_loss.where(~d.diverged.astype(str).isin(["True"]), DIVERGED_LOSS)
    d["L"] = loss.fillna(DIVERGED_LOSS).clip(upper=DIVERGED_LOSS)
    m = d.groupby(keys + ["eta0"]).L.mean().reset_index()
    best = m.loc[m.groupby(keys).L.idxmin()]
    return {tuple(r[k] for k in keys): float(r.eta0) for _, r in best.iterrows()}


def check_reproduces(run, sweep):
    """the eta* run (seed 0, as configured here) must have the run id of an existing result"""
    a = parse_args(to_cli({**run, "seed": 0}) + ["--sweep", sweep])
    rid = run_id({k: getattr(a, k) for k in CONFIG_KEYS})
    return any(os.path.exists(os.path.join(r, sweep, rid + ".json")) for r in RESULT_ROOTS)


def width_runs():
    runs, missing = [], []
    sources = [
        ("v2_phase1_fp32", {"precision": ["fp32"]}, ["sp", "mup", "umup"], {"scale_mode": "latent"}),
        ("std_fp32", {"precision": ["fp32"]}, ["std_lecun"], {"scale_mode": "latent"}),
        ("v2_phase2_fixed", {"precision": ["fixed8", "fixed4"], "scale_mode": ["latent"]},
         ["sp", "mup", "umup"], {}),
        ("v2_phase2_fixed", {"precision": ["fixed4"], "scale_mode": ["auto"]}, ["sp", "mup", "umup"], {}),
        ("hgqbit_bitnet", {"precision": ["bitnet_bin", "bitnet_tern"]},
         ["sp", "mup", "umup", "std_torch"], {"scale_mode": "latent"}),
        ("hgqbit_hgq", {"precision": ["hgq"], "hgq_beta": [3e-6], "hgq_beta_exp": [2.0]},
         ["sp", "mup", "umup", "std_glorot"], {"scale_mode": "latent"}),
    ]
    for sweep, sel, arms, fixed in sources:
        d = load(sweep)
        for col, vals in sel.items():
            d = d[d[col].isin(vals)]
        d = d[d.arm.isin(arms) & d.width.isin(WIDTHS)]
        keys = ["arm", "precision", "scale_mode"] + [k for k in ("hgq_beta", "hgq_beta_exp") if k in sel]
        star = eta_star(d, keys + ["width"])
        for gk in sorted({k[:-1] for k in star}):
            base = dict(zip(keys, gk))
            if base.get("hgq_beta_exp") is not None:
                base["hgq_beta_exp"] = float(base["hgq_beta_exp"])
            eta64 = star.get(gk + (64,))
            if eta64 is None:
                missing.append((sweep, gk, 64))
                continue
            for w in WIDTHS:
                tuned = star.get(gk + (w,))
                if tuned is None:
                    missing.append((sweep, gk, w))
                choices = {"tuned": tuned, "transfer": eta64}
                for which, eta in choices.items():
                    if eta is None:
                        continue
                    run = {**fixed, **base, "width": w, "eta0": eta, "epochs": 15, "save_model": "auto"}
                    if which == "tuned" and w in (64, 1024) and not check_reproduces(run, sweep):
                        missing.append(("no-reproduce", sweep, gk, w, eta))
                    for s in SEEDS:
                        runs.append({**run, "seed": s})
    # standard QKeras workflow: unit-range quantizers, LeCun init, Adam 1e-3
    for prec in ("fixed8", "fixed4"):
        for w in WIDTHS:
            for s in SEEDS:
                runs.append({"arm": "std_lecun", "precision": prec, "scale_mode": "latent",
                             "latent_scale": "unit", "width": w, "eta0": 1e-3, "epochs": 15,
                             "seed": s, "save_model": "auto"})
    return runs, missing


def bench_lr_runs():
    runs = []
    for arm in ("sp", "mup", "umup"):
        for prec in ("fp32", "fixed7", "fixed4"):
            # u-muP's optimum lies above the first grid (eta* = 0.016 at its edge): extend to ~0.5
            for k in range(-8, 19 if arm == "umup" else 9):
                for s in (0, 1):
                    runs.append({**BENCH, "arm": arm, "precision": prec, "scale_mode": "latent", "width": 64,
                                 "eta0": float(f"{1e-3 * 2 ** (k / 2):.6g}"), "seed": s, "save_model": "auto"})
    for w in (32, 64, 128):
        for s in SEEDS:
            for prec in ("fp32", "fixed7", "fixed4"):
                runs.append({**BENCH, "arm": "std_lecun", "precision": prec, "scale_mode": "latent",
                             "latent_scale": "unit" if prec != "fp32" else "init", "width": w, "eta0": 1e-3,
                             "seed": s, "save_model": "auto"})
            for prec in ("bitnet_bin", "bitnet_tern"):
                runs.append({**BENCH, "arm": "std_torch", "precision": prec, "scale_mode": "latent",
                             "width": w, "eta0": 1e-3, "seed": s, "save_model": "auto", "adam_eps": 1e-08})
            runs.append({**BENCH, "arm": "std_glorot", "precision": "hgq", "scale_mode": "latent", "width": w,
                         "eta0": 1e-3, "hgq_beta": 3e-6, "hgq_beta_exp": 0.0, "seed": s, "save_model": "auto"})
    return runs


def bench_runs():
    import glob
    import json
    recs = []
    for f in glob.glob(os.path.join(PROJECT, "results", "hls_bench_lr", "*.json")):
        r = json.load(open(f))
        recs.append({**r["config"], "final_val_loss": r.get("final_val_loss"), "diverged": r.get("diverged")})
    d = pd.DataFrame(recs)
    d = d[d.get("latent_scale", pd.Series("init", index=d.index)).fillna("init") == "init"]
    d = d[d.arm.isin(["sp", "mup", "umup"]) & (d.width == 64)]
    star = eta_star(d, ["arm", "precision"])
    runs = []
    for (arm, prec), eta in sorted(star.items()):
        for w in (32, 128):
            for s in SEEDS:
                runs.append({**BENCH, "arm": arm, "precision": prec, "scale_mode": "latent", "width": w,
                             "eta0": eta, "seed": s, "save_model": "auto"})
    return runs, star


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true", help="write hls_bench (needs hls_bench_lr results)")
    ap.add_argument("--dry", action="store_true", help="print eta* tables and checks only")
    a = ap.parse_args()
    if a.bench:
        runs, star = bench_runs()
        print(star)
        if not a.dry:
            write_jobs("hls_bench", runs)
        return
    runs, missing = width_runs()
    print(f"hls_width: {len(runs)} runs listed; problems: {missing if missing else 'none'}")
    tab = pd.DataFrame(runs).drop_duplicates(["arm", "precision", "scale_mode", "width", "eta0",
                                              "hgq_beta_exp", "latent_scale"])
    print(tab.groupby(["precision", "scale_mode", "arm"]).eta0.apply(lambda e: sorted(set(e))).to_string())
    if a.dry:
        return
    write_jobs("hls_width", runs)
    write_jobs("hls_bench_lr", bench_lr_runs())


if __name__ == "__main__":
    main()
