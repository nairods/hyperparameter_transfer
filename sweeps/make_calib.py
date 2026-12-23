"""Calibration models for re-picking the fixed-point format per width: one FP32 run per (arm, width) at
that width's fitted optimal LR, saving its trained weights (--save-calib).

Inputs
    --opt        CSV of fitted optimal LRs (columns arm, width, eta_star), written by the analysis
                 of an FP32 LR sweep (default plots/v2_phase1_fp32/optimum_all.csv)
    --arms, --widths  which (arm, width) pairs to train; every pair must have a row in --opt
                 (otherwise the script exits with an error naming the missing pairs)
    --force      rewrite the job lists even if condor_q shows jobs of the sweep (see make_sweep.py)
Outputs
    sweeps/<sweep>.args + sweeps/chunks/<sweep>/ (via make_sweep.write_jobs); when the condor jobs
    have run, <calib-dir>/<arm>_D<width>.npz holds the trained weights. These files are read by the
    v2_latent_repick sweep (--range-mode calib --calib-dir calib/v2) to choose each layer's format
    from trained rather than initial weights.

Usage
    python sweeps/make_calib.py --opt plots/v2_phase1_fp32/optimum_all.csv --sweep v2_calib --calib-dir calib/v2
    condor/submit.sh sweeps/v2_calib.args
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sweeps.make_sweep import PROJECT, write_jobs  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--opt", default="plots/v2_phase1_fp32/optimum_all.csv")
    parser.add_argument("--sweep", default="v2_calib")
    parser.add_argument("--calib-dir", default="calib/v2")
    parser.add_argument("--arms", default="sp,mup,umup")
    parser.add_argument("--widths", default="32,64,128,256,512,1024,2048")
    parser.add_argument("--force", action="store_true",
                        help="rewrite the job lists even if condor_q shows queued / running jobs of the "
                             "sweep (same as HPT_FORCE_REWRITE=1)")
    args = parser.parse_args()
    optimum_table = pd.read_csv(os.path.join(PROJECT, args.opt))   # paths are relative to the repo root
    runs, missing = [], []
    for arm in args.arms.split(","):
        for width in [int(x) for x in args.widths.split(",")]:
            # fitted optimum for this (arm, width). Unlike make_scale_stats.py there is no fallback to
            # the nearest width: each calibration model must be trained at its own width's eta*.
            match = optimum_table[(optimum_table.arm == arm) & (optimum_table.width == width)]
            if match.empty:
                missing.append((arm, width))
                continue
            eta_star = match.eta_star.iloc[0]
            runs.append({"arm": arm, "width": width, "precision": "fp32", "eta0": float(f"{eta_star:.6g}"),
                         "seed": 0, "epochs": 15, "tag": "calib",
                         # absolute path, so the output location does not depend on the job's cwd
                         "save_calib": os.path.join(PROJECT, args.calib_dir, f"{arm}_D{width}.npz")})
    if missing:
        available = {arm: sorted(int(w) for w in optimum_table[optimum_table.arm == arm].width.unique())
                     for arm in args.arms.split(",")}
        sys.exit(f"make_calib: {args.opt} has no fitted eta* for (arm, width) "
                 f"{', '.join(f'({arm}, {width})' for arm, width in missing)}. Widths available per arm: "
                 f"{available}. Restrict --arms / --widths, or fit the missing optima first.")
    write_jobs(args.sweep, runs, force=args.force)


if __name__ == "__main__":
    main()
