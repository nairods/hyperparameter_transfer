"""Study 1: LR transfer with auto-scaled weight quantisers.

python -m analysis.auto_scale auto_lrexp   # muP hidden LR (d_base/fan_in)^gamma, gamma = 1 / 0.75 / 0.5
python -m analysis.auto_scale auto_scale   # scale variants auto_float / auto_tensor / auto_epoch vs latent / auto

gamma = 1 (muP) and the latent / auto references come from v2_phase2_fixed (QKeras) and hgqbit_bitnet
(BitNet), read from the summary CSVs of this checkout (results/<sweep>.csv).
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from .analyze import PROJECT_DIR
from .std_hgqbit import analyse_group, load, slopes

REFS = {"fixed4": "v2_phase2_fixed", "fixed8": "v2_phase2_fixed",
        "bitnet_bin": "hgqbit_bitnet", "bitnet_tern": "hgqbit_bitnet"}


def ref(sweep):
    df = load(sweep)
    if "hidden_lr_exp" not in df:
        df["hidden_lr_exp"] = 1.0
    df["hidden_lr_exp"] = df["hidden_lr_exp"].fillna(1.0)
    return df


def summarise(opt, g, name, summary, facet):
    summary[f"slope_{name}"] = slopes(opt, facet)
    best = opt.pivot_table(index="width", columns=facet, values="loss_star")
    print(f"loss at eta* ({name}):\n{best.round(4)}")
    summary[f"loss_star_{name}"] = {str(k): v.dropna().round(4).to_dict() for k, v in best.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sweep", choices=["auto_lrexp", "auto_scale"])
    a = p.parse_args()
    pd.set_option("display.width", 200)
    df = ref(a.sweep)
    print(f"{len(df)} runs, {int(df['diverged'].astype(bool).sum())} diverged")
    plot_dir = os.path.join(PROJECT_DIR, "plots", a.sweep)
    os.makedirs(plot_dir, exist_ok=True)
    summary = {}
    if a.sweep == "auto_lrexp":
        for prec in sorted(df.precision.unique()):
            r = ref(REFS[prec])
            r = r[(r.arm == "mup") & (r.precision == prec) & r.width.isin(df.width.unique())]
            if prec.startswith("fixed"):
                r = r[r.scale_mode == "auto"]
            both = pd.concat([r, df[df.precision == prec]], ignore_index=True)
            both["gamma"] = both["hidden_lr_exp"].map(lambda v: f"gamma{v:g}")
            name = f"{prec}_auto" if prec.startswith("fixed") else prec
            opt = analyse_group(both, name, plot_dir, "final_val_loss", facet="gamma")
            summarise(opt, both, name, summary, "gamma")
    else:
        r = ref("v2_phase2_fixed")
        r = r[(r.precision == "fixed4") & r.arm.isin(df.arm.unique()) & r.width.isin(df.width.unique())]
        both = pd.concat([r, df], ignore_index=True)
        for arm in sorted(df.arm.unique()):
            g = both[both.arm == arm]
            opt = analyse_group(g, f"fixed4_{arm}", plot_dir, "final_val_loss", facet="scale_mode")
            summarise(opt, g, f"fixed4_{arm}", summary, "scale_mode")
    with open(os.path.join(plot_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k.startswith("slope")}, indent=1))


if __name__ == "__main__":
    main()
