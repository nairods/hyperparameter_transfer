"""Training sweeps of study 6 (Python vs HLS degradation); every run saves its model (--save-model auto).

Pipeline position: first step of study 6. The trained models are then evaluated by
sweeps/make_hls_eval.py -> hpt.hls_eval (condor) and summarised by analysis/hls_degradation.py
(docs/hls_pipeline.md).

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

--dry prints the number of hls_width runs, the problems found (missing eta* entries, eta* runs whose
run id does not match an existing result: "problems: none" when everything reproduces) and the eta*
table, without writing job files. Otherwise the job lists are written by sweeps.make_sweep.write_jobs.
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
    """The sweep's results CSV (MAIN/<sweep>.csv) restricted to runs with default settings."""
    df = pd.read_csv(os.path.join(MAIN, sweep + ".csv"), low_memory=False)
    # default settings only (variants live in their own sweeps, but be safe)
    for col, ok in (("umup_input_lr", ["const"]), ("readout_zero_init", [False, "False"]),
                    ("mup_readout", ["base"]), ("range_mode", ["init"])):
        if col in df:
            df = df[df[col].isin(ok) | df[col].isna()]
    for col in ("norm", "tag"):
        if col in df:
            df = df[df[col].isna() | (df[col].astype(str).isin(["none", "", "nan"]))]
    for col in ("weight_decay",):
        if col in df:
            df = df[df[col].isna() | (df[col] == 0)]
    if "no_bias" in df:
        df = df[df.no_bias.isna() | ~df.no_bias.astype(str).isin(["True"])]
    return df


def eta_star(d, keys):
    """{key tuple: eta*} from seed-mean final validation loss (diverged -> DIVERGED_LOSS).

    d: results DataFrame with columns keys + eta0, final_val_loss, diverged. Losses are capped at
    DIVERGED_LOSS so a diverged seed penalises its LR instead of being dropped.
    """
    d = d.copy()
    loss = d.final_val_loss.where(~d.diverged.astype(str).isin(["True"]), DIVERGED_LOSS)
    d["L"] = loss.fillna(DIVERGED_LOSS).clip(upper=DIVERGED_LOSS)
    mean_loss = d.groupby(keys + ["eta0"]).L.mean().reset_index()
    best = mean_loss.loc[mean_loss.groupby(keys).L.idxmin()]
    return {tuple(row[k] for k in keys): float(row.eta0) for _, row in best.iterrows()}


def check_reproduces(run, sweep):
    """the eta* run (seed 0, as configured here) must have the run id of an existing result"""
    args = parse_args(to_cli({**run, "seed": 0}) + ["--sweep", sweep])
    expected_id = run_id({k: getattr(args, k) for k in CONFIG_KEYS})
    return any(os.path.exists(os.path.join(root, sweep, expected_id + ".json")) for root in RESULT_ROOTS)


def width_runs():
    """(runs, missing): the hls_width run configs and the problems found while building them."""
    runs, missing = [], []
    # (source sweep, column filters, arms, options fixed for the new runs)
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
    for sweep, selection, arms, fixed_options in sources:
        df = load(sweep)
        for col, vals in selection.items():
            df = df[df[col].isin(vals)]
        df = df[df.arm.isin(arms) & df.width.isin(WIDTHS)]
        keys = ["arm", "precision", "scale_mode"] + [k for k in ("hgq_beta", "hgq_beta_exp") if k in selection]
        best_eta = eta_star(df, keys + ["width"])             # {(*keys, width): eta*}
        for group_key in sorted({k[:-1] for k in best_eta}):
            base = dict(zip(keys, group_key))
            if base.get("hgq_beta_exp") is not None:
                base["hgq_beta_exp"] = float(base["hgq_beta_exp"])
            eta64 = best_eta.get(group_key + (64,))
            if eta64 is None:
                missing.append((sweep, group_key, 64))
                continue
            for width in WIDTHS:
                tuned = best_eta.get(group_key + (width,))
                if tuned is None:
                    missing.append((sweep, group_key, width))
                choices = {"tuned": tuned, "transfer": eta64}
                for which, eta in choices.items():
                    if eta is None:
                        continue
                    run = {**fixed_options, **base, "width": width, "eta0": eta, "epochs": 15,
                           "save_model": "auto"}
                    # spot check: the configuration rebuilt here reproduces the source sweep's run id
                    if which == "tuned" and width in (64, 1024) and not check_reproduces(run, sweep):
                        missing.append(("no-reproduce", sweep, group_key, width, eta))
                    for seed in SEEDS:
                        runs.append({**run, "seed": seed})
    # standard QKeras workflow: unit-range quantizers, LeCun init, Adam 1e-3
    for prec in ("fixed8", "fixed4"):
        for width in WIDTHS:
            for seed in SEEDS:
                runs.append({"arm": "std_lecun", "precision": prec, "scale_mode": "latent",
                             "latent_scale": "unit", "width": width, "eta0": 1e-3, "epochs": 15,
                             "seed": seed, "save_model": "auto"})
    return runs, missing


def bench_lr_runs():
    """The hls_bench_lr run configs (LR scan at D = 64 plus the benchmark workflows at eta 1e-3)."""
    runs = []
    for arm in ("sp", "mup", "umup"):
        for prec in ("fp32", "fixed7", "fixed4"):
            # LR grid 1e-3 * 2^(k/2); u-muP's optimum lies above the first grid (eta* = 0.016 at its
            # edge): extend to ~0.5
            for k in range(-8, 19 if arm == "umup" else 9):
                for seed in (0, 1):
                    runs.append({**BENCH, "arm": arm, "precision": prec, "scale_mode": "latent", "width": 64,
                                 "eta0": float(f"{1e-3 * 2 ** (k / 2):.6g}"), "seed": seed,
                                 "save_model": "auto"})
    for width in (32, 64, 128):
        for seed in SEEDS:
            for prec in ("fp32", "fixed7", "fixed4"):
                runs.append({**BENCH, "arm": "std_lecun", "precision": prec, "scale_mode": "latent",
                             "latent_scale": "unit" if prec != "fp32" else "init", "width": width,
                             "eta0": 1e-3, "seed": seed, "save_model": "auto"})
            for prec in ("bitnet_bin", "bitnet_tern"):
                runs.append({**BENCH, "arm": "std_torch", "precision": prec, "scale_mode": "latent",
                             "width": width, "eta0": 1e-3, "seed": seed, "save_model": "auto",
                             "adam_eps": 1e-08})
            runs.append({**BENCH, "arm": "std_glorot", "precision": "hgq", "scale_mode": "latent",
                         "width": width, "eta0": 1e-3, "hgq_beta": 3e-6, "hgq_beta_exp": 0.0, "seed": seed,
                         "save_model": "auto"})
    return runs


def bench_runs():
    """(runs, eta*): hls_bench configs at D = 32 / 128 using eta*(64) of the finished hls_bench_lr."""
    import glob
    import json
    records = []
    for f in glob.glob(os.path.join(PROJECT, "results", "hls_bench_lr", "*.json")):
        result = json.load(open(f))
        records.append({**result["config"], "final_val_loss": result.get("final_val_loss"),
                        "diverged": result.get("diverged")})
    df = pd.DataFrame(records)
    df = df[df.get("latent_scale", pd.Series("init", index=df.index)).fillna("init") == "init"]
    df = df[df.arm.isin(["sp", "mup", "umup"]) & (df.width == 64)]
    best_eta = eta_star(df, ["arm", "precision"])
    runs = []
    for (arm, prec), eta in sorted(best_eta.items()):
        for width in (32, 128):
            for seed in SEEDS:
                runs.append({**BENCH, "arm": arm, "precision": prec, "scale_mode": "latent", "width": width,
                             "eta0": eta, "seed": seed, "save_model": "auto"})
    return runs, best_eta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true", help="write hls_bench (needs hls_bench_lr results)")
    ap.add_argument("--dry", action="store_true", help="print eta* tables and checks only")
    cli = ap.parse_args()
    if cli.bench:
        runs, best_eta = bench_runs()
        print(best_eta)
        if not cli.dry:
            write_jobs("hls_bench", runs)
        return
    runs, missing = width_runs()
    print(f"hls_width: {len(runs)} runs listed; problems: {missing if missing else 'none'}")
    eta_table = pd.DataFrame(runs).drop_duplicates(["arm", "precision", "scale_mode", "width", "eta0",
                                                    "hgq_beta_exp", "latent_scale"])
    print(eta_table.groupby(["precision", "scale_mode", "arm"]).eta0.apply(
        lambda e: sorted(set(e))).to_string())
    if cli.dry:
        return
    write_jobs("hls_width", runs)
    write_jobs("hls_bench_lr", bench_lr_runs())


if __name__ == "__main__":
    main()
