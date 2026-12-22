"""Calibration models for re-picking the fixed-point format per width: one FP32 run per (arm, width) at
that width's fitted optimal LR, saving its trained weights (--save-calib).

Inputs
    --opt        CSV of fitted optimal LRs (columns arm, width, eta_star), written by the analysis
                 of an FP32 LR sweep (default plots/v2_phase1_fp32/optimum_all.csv)
    --arms, --widths  which (arm, width) pairs to train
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
    args = parser.parse_args()
    optimum_table = pd.read_csv(os.path.join(PROJECT, args.opt))   # paths are relative to the repo root
    runs = []
    for arm in args.arms.split(","):
        for width in [int(x) for x in args.widths.split(",")]:
            # fitted optimum for this (arm, width); IndexError if the CSV has no such row
            eta_star = optimum_table[(optimum_table.arm == arm) & (optimum_table.width == width)].eta_star.iloc[0]
            runs.append({"arm": arm, "width": width, "precision": "fp32", "eta0": float(f"{eta_star:.6g}"),
                         "seed": 0, "epochs": 15, "tag": "calib",
                         # absolute path, so the output location does not depend on the job's cwd
                         "save_calib": os.path.join(PROJECT, args.calib_dir, f"{arm}_D{width}.npz")})
    write_jobs(args.sweep, runs)


if __name__ == "__main__":
    main()
