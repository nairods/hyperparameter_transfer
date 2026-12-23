"""Small sweep: muP and u-muP (original input rule) at their fitted optimal LR, to record the end-of-
training scale statistics (final_stats) that the original LR sweeps did not log. Compared with the
u-muP fan_out-input-rule runs of phase6 in analysis/umup_fanout.py.

Inputs
    plots/[v2_]phase1_fp32/optimum_all.csv and plots/[v2_]phase2_fixed/optimum_all.csv: fitted eta*
    per (arm, width[, precision, scale_mode]), written by the analysis of those LR sweeps.
Outputs
    sweeps/[v2_]scale_stats.args + chunks (via make_sweep.write_jobs): muP and u-muP, FP32 and
    fixed4/latent, D in WIDTHS, seeds 0 and 1, each at its fitted eta*.

Usage
    python sweeps/make_scale_stats.py [--version v1|v2] [--force]
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sweeps.make_sweep import PROJECT, write_jobs  # noqa: E402

WIDTHS = [16, 64, 256, 1024]


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="v1", choices=["v1", "v2"])
    parser.add_argument("--force", action="store_true",
                        help="rewrite the job lists even if condor_q shows queued / running jobs of the "
                             "sweep (same as HPT_FORCE_REWRITE=1)")
    args = parser.parse_args()
    sweep_prefix = "v2_" if args.version == "v2" else ""
    fp32_optima = pd.read_csv(os.path.join(PROJECT, "plots", f"{sweep_prefix}phase1_fp32", "optimum_all.csv"))
    # the FP32 table has no precision / scale_mode columns: add them so both tables can be filtered alike
    fp32_optima["precision"], fp32_optima["scale_mode"] = "fp32", "latent"
    quant_optima = pd.read_csv(os.path.join(PROJECT, "plots", f"{sweep_prefix}phase2_fixed", "optimum_all.csv"))
    optima = pd.concat([fp32_optima, quant_optima], ignore_index=True)
    runs = []
    for (precision, scale_mode) in [("fp32", "latent"), ("fixed4", "latent")]:
        for arm in ("mup", "umup"):
            for width in WIDTHS:
                match = optima[(optima.arm == arm) & (optima.precision == precision)
                               & (optima.scale_mode == scale_mode) & (optima.width == width)]
                if match.empty:   # no fitted eta* at this width (e.g. D=16 not in phase1/2): nearest width
                    match = optima[(optima.arm == arm) & (optima.precision == precision)
                                   & (optima.scale_mode == scale_mode)]
                    # nearest in log2(width), i.e. in octaves
                    match = match.iloc[[int(np.argmin(np.abs(np.log2(match.width) - np.log2(width))))]]
                for seed in (0, 1):
                    runs.append({"arm": arm, "width": width, "precision": precision, "scale_mode": scale_mode,
                                 "eta0": float(f"{match.eta_star.iloc[0]:.6g}"), "seed": seed, "epochs": 15,
                                 "tag": "scale_stats",
                                 # v1 training settings (Adam eps 1e-8, legacy muP readout) for v1 runs
                                 **({"adam_eps": 1e-8, "mup_readout": "legacy"} if args.version == "v1" else {})})
    write_jobs(f"{sweep_prefix}scale_stats", runs, force=args.force)


if __name__ == "__main__":
    main()
