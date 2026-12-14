"""Calibration models for re-picking the fixed-point format per width: one FP32 run per (arm, width) at
that width's fitted optimal LR, saving its trained weights (--save-calib).

python sweeps/make_calib.py --opt plots/v2_phase1_fp32/optimum_all.csv --sweep v2_calib --calib-dir calib/v2
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sweeps.make_sweep import PROJECT, write_jobs  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--opt", default="plots/v2_phase1_fp32/optimum_all.csv")
    p.add_argument("--sweep", default="v2_calib")
    p.add_argument("--calib-dir", default="calib/v2")
    p.add_argument("--arms", default="sp,mup,umup")
    p.add_argument("--widths", default="32,64,128,256,512,1024,2048")
    a = p.parse_args()
    opt = pd.read_csv(os.path.join(PROJECT, a.opt))
    runs = []
    for arm in a.arms.split(","):
        for w in [int(x) for x in a.widths.split(",")]:
            eta = opt[(opt.arm == arm) & (opt.width == w)].eta_star.iloc[0]
            runs.append({"arm": arm, "width": w, "precision": "fp32", "eta0": float(f"{eta:.6g}"), "seed": 0,
                         "epochs": 15, "tag": "calib",
                         "save_calib": os.path.join(PROJECT, a.calib_dir, f"{arm}_D{w}.npz")})
    write_jobs(a.sweep, runs)


if __name__ == "__main__":
    main()
