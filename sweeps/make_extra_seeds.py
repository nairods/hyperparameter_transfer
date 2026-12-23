"""Add seeds to an existing LR sweep, only at the grid points near each fitted optimum.

For every (arm, width, precision, scale_mode, umup_input_lr) group of the sweep, the eta0 grid points
within +-K grid steps of the fitted eta* get runs with the new seeds. The runs go into the same sweep
directory, so all analyses pick them up automatically (means use all available seeds per point).

Why only near the optimum: the fitted eta* comes from a parabola through the points around the
minimum of the seed-averaged loss, so extra seeds there reduce its noise at a fraction of the cost
of re-running the whole LR grid.

Inputs
    results/<sweep>/*.json (read through analysis.analyze.collect; tagged runs are ignored)
Outputs
    sweeps/<sweep>.args + chunks (via make_sweep.write_jobs). Note that this overwrites the args
    file / chunk directory of the original sweep of the same name; like make_sweep.py it refuses to
    do so while condor_q shows jobs of that sweep (override: --force or HPT_FORCE_REWRITE=1).

Usage
    python sweeps/make_extra_seeds.py phase2_fixed --seeds 2,3 --half-steps 4
    condor/submit.sh sweeps/phase2_fixed.args
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.analyze import collect, optimum_table  # noqa: E402
from sweeps.make_sweep import write_jobs  # noqa: E402

# columns that identify one LR curve (one eta* is fitted per combination)
KEYS = ["arm", "width", "precision", "scale_mode", "umup_input_lr"]


V1_SETTINGS = {"adam_eps": 1e-8, "mup_readout": "legacy"}   # settings of the v1 sweeps (phase*)


def runs(sweep, seeds, half_steps, precisions=None, epochs=15, version="v2"):
    """Yield hpt.train option dicts: new `seeds` at the `half_steps` grid points on either side of each eta*.

    The eta0 values are taken from the grid points that already exist in the sweep (not recomputed),
    so the new runs line up exactly with the existing ones.
    """
    results = collect(sweep)
    results = results[results["tag"].fillna("") == ""]         # only the plain LR-sweep runs
    if precisions:
        results = results[results.precision.isin(precisions)]
    # runs made before umup_input_lr existed have NaN there; "const" is the default rule
    results["umup_input_lr"] = results["umup_input_lr"].fillna("const")
    optima = optimum_table(results, KEYS)
    for _, optimum in optima.iterrows():
        if not np.isfinite(optimum.eta_star):     # fit failed (e.g. minimum at the grid edge)
            continue
        group = results
        for key in KEYS:
            group = group[group[key] == optimum[key]]
        grid_etas = np.sort(group.eta0.unique())
        # grid point closest to eta* in log2 (octaves)
        nearest = int(np.argmin(np.abs(np.log2(grid_etas) - np.log2(optimum.eta_star))))
        for eta in grid_etas[max(0, nearest - half_steps): nearest + half_steps + 1]:
            for seed in seeds:
                run_options = {"arm": optimum.arm, "width": int(optimum.width), "precision": optimum.precision,
                               "scale_mode": optimum.scale_mode, "eta0": float(eta), "seed": seed,
                               "epochs": epochs}
                if optimum.umup_input_lr != "const":     # default value: leave out of the command line
                    run_options["umup_input_lr"] = optimum.umup_input_lr
                if version == "v1":
                    run_options.update(V1_SETTINGS)
                yield run_options


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sweep")
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--half-steps", type=int, default=4)
    parser.add_argument("--precisions", default=None, help="comma-separated filter, e.g. fixed8,fixed4")
    parser.add_argument("--version", default=None, choices=["v1", "v2"],
                        help="training settings of the sweep (default: v2 if the sweep name starts with v2_)")
    parser.add_argument("--force", action="store_true",
                        help="rewrite the job lists even if condor_q shows queued / running jobs of the "
                             "sweep (same as HPT_FORCE_REWRITE=1)")
    args = parser.parse_args()
    version = args.version or ("v2" if args.sweep.startswith("v2_") else "v1")
    seeds = [int(s) for s in args.seeds.split(",")]
    precisions = args.precisions.split(",") if args.precisions else None
    write_jobs(args.sweep, list(runs(args.sweep, seeds, args.half_steps, precisions, version=version)),
               force=args.force)


if __name__ == "__main__":
    main()
