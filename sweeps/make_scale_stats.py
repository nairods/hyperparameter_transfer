"""Small sweep: muP and u-muP (original input rule) at their fitted optimal LR, to record the end-of-
training scale statistics (final_stats) that the original LR sweeps did not log. Compared with the
u-muP fan_out-input-rule runs of phase6 in analysis/umup_fanout.py.

python sweeps/make_scale_stats.py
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1", choices=["v1", "v2"])
    a = ap.parse_args()
    pre = "v2_" if a.version == "v2" else ""
    fp = pd.read_csv(os.path.join(PROJECT, "plots", f"{pre}phase1_fp32", "optimum_all.csv"))
    fp["precision"], fp["scale_mode"] = "fp32", "latent"
    q = pd.read_csv(os.path.join(PROJECT, "plots", f"{pre}phase2_fixed", "optimum_all.csv"))
    opt = pd.concat([fp, q], ignore_index=True)
    runs = []
    for (prec, mode) in [("fp32", "latent"), ("fixed4", "latent")]:
        for arm in ("mup", "umup"):
            for w in WIDTHS:
                o = opt[(opt.arm == arm) & (opt.precision == prec) & (opt.scale_mode == mode) & (opt.width == w)]
                if o.empty:   # no fitted eta* at this width (e.g. D=16 not in phase1/2): nearest width
                    o = opt[(opt.arm == arm) & (opt.precision == prec) & (opt.scale_mode == mode)]
                    o = o.iloc[[int(np.argmin(np.abs(np.log2(o.width) - np.log2(w))))]]
                for seed in (0, 1):
                    runs.append({"arm": arm, "width": w, "precision": prec, "scale_mode": mode,
                                 "eta0": float(f"{o.eta_star.iloc[0]:.6g}"), "seed": seed, "epochs": 15,
                                 "tag": "scale_stats",
                                 **({"adam_eps": 1e-8, "mup_readout": "legacy"} if a.version == "v1" else {})})
    write_jobs(f"{pre}scale_stats", runs)


if __name__ == "__main__":
    main()
