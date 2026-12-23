"""Generate the transfer-evaluation sweep: train every width with (a) the LR tuned at the source width
(default D=32, tag "transfer32") and (b) each width's own optimal LR (tag "own"), for a fixed budget,
with half-epoch validation checkpoints, AUC and a test-set evaluation.

The optimal LRs are fitted from the LR-sweep results (analysis.analyze.optimum_table), so rerunning this
script after more sweeps have finished adds the runs that were not possible before (e.g. "own" runs at
widths 4, 8, 16 once phase5_small_width is done). Finished runs are skipped.

Inputs
    results/<sweep>/*.json of the LR sweeps named by --fp32-sweeps / --quant-sweeps
Outputs
    sweeps/<--sweep>.args + chunks (via make_sweep.write_jobs); prints how many (setting, width)
    entries were skipped because no eta* could be fitted yet.

Usage
    python sweeps/make_transfer_eval.py [--source-width 32]
    python sweeps/make_transfer_eval.py --sweep v2_transfer_eval \
        --fp32-sweeps v2_phase1_fp32 --quant-sweeps v2_phase2_fixed     # e.g. with the v2 LR sweeps
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.analyze import collect, optimum_table  # noqa: E402
from sweeps.make_sweep import write_jobs  # noqa: E402

WIDTHS = [4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
# (precision, scale_mode, arm) combinations to evaluate
SETTINGS = ([("fp32", "latent", arm) for arm in ("sp", "sp_sqrtD", "mup", "umup")] +
            [(precision, scale_mode, arm) for precision in ("fixed8", "fixed4") for scale_mode in ("latent", "auto")
             for arm in ("sp", "mup", "umup")])
FP32_SWEEPS = "phase1_fp32,phase5_small_width"
QUANT_SWEEPS = "phase2_fixed,phase5_small_width"
V1_SETTINGS = {"adam_eps": 1e-8, "mup_readout": "legacy"}


def optimal_lrs(fp32_sweeps=FP32_SWEEPS, quant_sweeps=QUANT_SWEEPS):
    """DataFrame (arm, width, precision, scale_mode, eta_star) from all LR sweeps."""
    import pandas as pd
    tables = []
    for sweeps in (fp32_sweeps, quant_sweeps):
        results = collect(sweeps)
        results = results[results["tag"].fillna("") == ""]     # only plain LR-sweep runs
        tables.append(optimum_table(results, ["arm", "width", "precision", "scale_mode"]))
    optima = pd.concat(tables, ignore_index=True)
    # a sweep listed in both groups (phase5_small_width) yields the same rows twice: keep the first
    return optima.drop_duplicates(["arm", "width", "precision", "scale_mode"])


def runs(opt, source_width, seeds, epochs, evals_per_epoch, extra=None):
    """Yield hpt.train option dicts for the "transfer<source_width>" and "own" runs of every SETTING x width.

    opt: table from optimal_lrs(). extra: options added to every run (e.g. V1_SETTINGS).
    Settings without a fitted eta* at the source width are skipped entirely; widths without their
    own eta* get only the transfer run. Both are reported in one summary line at the end.
    """
    missing = []
    for precision, scale_mode, arm in SETTINGS:
        setting_optima = opt[(opt.arm == arm) & (opt.precision == precision) & (opt.scale_mode == scale_mode)]
        eta_star_by_width = dict(zip(setting_optima.width, setting_optima.eta_star))
        if not np.isfinite(eta_star_by_width.get(source_width, np.nan)):
            missing.append(f"{arm}/{precision}/{scale_mode} source D={source_width}")
            continue
        for width in WIDTHS:
            lr_choices = [(f"transfer{source_width}", eta_star_by_width[source_width])]
            if width != source_width:       # at the source width "own" == "transfer": run it once
                if np.isfinite(eta_star_by_width.get(width, np.nan)):
                    lr_choices.append(("own", eta_star_by_width[width]))
                else:
                    missing.append(f"{arm}/{precision}/{scale_mode} own D={width}")
            for tag, eta in lr_choices:
                for seed in seeds:
                    yield {"arm": arm, "width": width, "precision": precision, "scale_mode": scale_mode,
                           "eta0": float(f"{eta:.6g}"), "seed": seed, "epochs": epochs,
                           "evals_per_epoch": evals_per_epoch, "eval_test": True, "tag": tag,
                           **(extra or {})}
    if missing:
        print(f"skipped (no fitted eta* yet): {len(missing)} entries, e.g. {missing[:4]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-width", type=int, default=32)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--evals-per-epoch", type=int, default=2)
    parser.add_argument("--sweep", default="transfer_eval")
    parser.add_argument("--fp32-sweeps", default=FP32_SWEEPS, help="LR sweeps the FP32 eta* are fitted from")
    parser.add_argument("--quant-sweeps", default=QUANT_SWEEPS, help="LR sweeps the quantised eta* come from")
    parser.add_argument("--version", default=None, choices=["v1", "v2"],
                        help="training settings (default: v2 if the sweep name starts with v2_)")
    parser.add_argument("--force", action="store_true",
                        help="rewrite the job lists even if condor_q shows queued / running jobs of the "
                             "sweep (same as HPT_FORCE_REWRITE=1)")
    args = parser.parse_args()
    version = args.version or ("v2" if args.sweep.startswith("v2_") else "v1")
    optima = optimal_lrs(args.fp32_sweeps, args.quant_sweeps)
    seeds = [int(s) for s in args.seeds.split(",")]
    write_jobs(args.sweep, list(runs(optima, args.source_width, seeds, args.epochs, args.evals_per_epoch,
                                     V1_SETTINGS if version == "v1" else None)), force=args.force)


if __name__ == "__main__":
    main()
