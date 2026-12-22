"""Study 1: LR transfer with auto-scaled weight quantisers.

With an auto-scaled quantiser (QKeras alpha="auto_po2", BitNet absmax) the grid step follows |W|.
Under muP the relative update of a hidden weight shrinks as D^-1/2, so at large width fewer updates
cross a grid step. This script checks whether a different hidden-LR exponent gamma (0.5 keeps the
relative update width-independent), or a different scale variant, restores width transfer.

python -m analysis.auto_scale auto_lrexp   # muP hidden LR (d_base/fan_in)^gamma, gamma = 1 / 0.75 / 0.5
python -m analysis.auto_scale auto_scale   # scale variants auto_float / auto_tensor / auto_epoch vs latent / auto

gamma = 1 (muP) and the latent / auto references come from v2_phase2_fixed (QKeras) and hgqbit_bitnet
(BitNet), read from the summary CSVs of this checkout (results/<sweep>.csv).

Writes plots/<sweep>/ (sweep = auto_lrexp or auto_scale), via std_hgqbit.analyse_group per group:
  optimum_<name>.csv, curves_final_val_loss_<name>.png, eta_star_vs_width_<name>.png,
  degradation_<name>.csv; plus summary.json with eta*-vs-width slopes and the loss at eta* per width.
  auto_lrexp: <name> = fixed4_auto / fixed8_auto / bitnet_bin / bitnet_tern, curves = gamma values.
  auto_scale: <name> = fixed4_<arm>, curves = scale_mode.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from .analyze import PROJECT_DIR
from .std_hgqbit import analyse_group, load, slopes

# reference sweep (gamma = 1 muP, latent / auto scale) for each precision of the new sweeps
REFS = {"fixed4": "v2_phase2_fixed", "fixed8": "v2_phase2_fixed",
        "bitnet_bin": "hgqbit_bitnet", "bitnet_tern": "hgqbit_bitnet"}


def ref(sweep):
    """Load a sweep with std_hgqbit.load; runs that predate --hidden-lr-exp get the muP value 1.0."""
    df = load(sweep)
    if "hidden_lr_exp" not in df:
        df["hidden_lr_exp"] = 1.0
    df["hidden_lr_exp"] = df["hidden_lr_exp"].fillna(1.0)
    return df


def summarise(opt, g, name, summary, facet):
    """Add eta*-vs-width slopes and the loss at eta* (width x facet) of one group to `summary`.

    `opt` is the optimum table of the group; `g` (the group's runs) is currently unused.
    """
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
            # gamma = 1 reference: muP runs of the same precision and widths (auto scale for QKeras)
            reference = ref(REFS[prec])
            reference = reference[(reference.arm == "mup") & (reference.precision == prec)
                                  & reference.width.isin(df.width.unique())]
            if prec.startswith("fixed"):
                reference = reference[reference.scale_mode == "auto"]
            both = pd.concat([reference, df[df.precision == prec]], ignore_index=True)
            both["gamma"] = both["hidden_lr_exp"].map(lambda v: f"gamma{v:g}")
            name = f"{prec}_auto" if prec.startswith("fixed") else prec
            opt = analyse_group(both, name, plot_dir, "final_val_loss", facet="gamma")
            summarise(opt, both, name, summary, "gamma")
    else:
        # latent / auto references: fixed4 runs of the same arms and widths
        reference = ref("v2_phase2_fixed")
        reference = reference[(reference.precision == "fixed4") & reference.arm.isin(df.arm.unique())
                              & reference.width.isin(df.width.unique())]
        both = pd.concat([reference, df], ignore_index=True)
        for arm in sorted(df.arm.unique()):
            arm_runs = both[both.arm == arm]
            opt = analyse_group(arm_runs, f"fixed4_{arm}", plot_dir, "final_val_loss", facet="scale_mode")
            summarise(opt, arm_runs, f"fixed4_{arm}", summary, "scale_mode")
    with open(os.path.join(plot_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k.startswith("slope")}, indent=1))


if __name__ == "__main__":
    main()
