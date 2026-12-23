"""Why do SP / PyTorch-default BitNet nets transfer the LR across width better than muP and u-muP?

Ablation sweep `bitnet_ablate` (configs/bitnet_ablate.json) against the baselines of the side project:
  baseline   bitnet_bin / bitnet_tern, arms sp, mup, umup, std_torch     (hgqbit_bitnet, 3 seeds)
  gamma      muP with hidden-layer LR multiplier (d_base/fan_in)^gamma:
             gamma 0.5, 0.75 (auto_lrexp), 0, 0.25 (bitnet_ablate); gamma 1 = muP baseline
  noact      no per-sample absmax input quantiser                  (muP, SP)
  frozen     beta frozen at its expected init value E|W|           (muP, SP, std_torch)
  float      float beta and bias, no Q1.7 rounding / clamp at 1    (u-muP, muP)

Hypotheses (see the BitNet discussion in README.md):
  H_act    the activation absmax causes the muP drift  -> noact would remove it
  H_beta   SP/std are width-stable because beta = mean|W| grows with the latent weights and so
           shrinks their effective (relative) step  -> frozen beta would make SP/std drift
  H_clamp  u-muP fails because its unit-scale latents put beta at the Q1.7 clamp (0.992)
           -> float beta/bias would rescue u-muP's loss
  H_rel    codes flip on relative updates, so the hidden LR should keep |dW|/|W| width-independent
           -> gamma ~ 0.5 or below flattens eta*

Outputs (plots/bitnet_ablation/):
  eta_star.png       eta*(D) per comparison group (columns) and precision (rows); hollow = grid edge
  penalty.png        val-loss penalty of eta*(D=64) used at width D
  best_loss.png      best val loss vs D
  optima.csv, penalties.csv, summary.json (slopes d log2 eta* / d log2 D, penalties, best losses)

Needs the raw run JSONs of bitnet_ablate and auto_lrexp (not in git). Without them (a fresh clone) the
script stops with a message; the committed plots/bitnet_ablation/*.csv hold its results.

python -m analysis.bitnet_ablation
"""
import glob
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import style  # noqa: E402
from .analyze import PROJECT_DIR, optimum_table  # noqa: E402

OUT = os.path.join(PROJECT_DIR, "plots", "bitnet_ablation")
# raw result folders; the side-project baseline lives in its own worktree, with a CSV copy in main
SOURCES = {
    "bitnet_ablate": os.path.join(PROJECT_DIR, "results", "bitnet_ablate"),
    "auto_lrexp": os.path.join(PROJECT_DIR, "results", "auto_lrexp"),
    "hgqbit_bitnet": "/eos/home-d/dsloot/hpt_side/results/hgqbit_bitnet",
}
BASELINE_CSV = "/eos/home-d/dsloot/hyperparameter_transfer/results/hgqbit_bitnet.csv"
BASE_WIDTH = 64
PRECISIONS = ["bin", "tern"]
ARM_COLOR = {"sp": style.CATEGORICAL[0], "mup": style.CATEGORICAL[1], "umup": style.CATEGORICAL[2],
             "std_torch": style.CATEGORICAL[6]}
GAMMA_COLOR = {0.0: style.CATEGORICAL[0], 0.25: style.CATEGORICAL[5], 0.5: style.CATEGORICAL[3],
               0.75: style.CATEGORICAL[4], 1.0: style.CATEGORICAL[1]}

# comparison groups: (title, [(variant key, label, colour, linestyle)])
GROUPS = [
    ("activation absmax (H_act)", [
        ("base:mup", r"$\mu$P", ARM_COLOR["mup"], "-"), ("noact:mup", r"$\mu$P, no act. quant.", ARM_COLOR["mup"], "--"),
        ("base:sp", "SP", ARM_COLOR["sp"], "-"), ("noact:sp", "SP, no act. quant.", ARM_COLOR["sp"], "--")]),
    (r"$\beta$ follows |W| vs frozen (H_beta)", [
        ("base:sp", "SP", ARM_COLOR["sp"], "-"), ("frozen:sp", r"SP, frozen $\beta$", ARM_COLOR["sp"], "--"),
        ("base:std_torch", "PyTorch default", ARM_COLOR["std_torch"], "-"),
        ("frozen:std_torch", r"PyTorch, frozen $\beta$", ARM_COLOR["std_torch"], "--"),
        ("base:mup", r"$\mu$P", ARM_COLOR["mup"], "-"), ("frozen:mup", r"$\mu$P, frozen $\beta$", ARM_COLOR["mup"], "--")]),
    ("Q1.7 clamp of beta / bias (H_clamp)", [
        ("base:umup", r"u-$\mu$P", ARM_COLOR["umup"], "-"), ("float:umup", r"u-$\mu$P, float $\beta$/bias", ARM_COLOR["umup"], "--"),
        ("base:mup", r"$\mu$P", ARM_COLOR["mup"], "-"), ("float:mup", r"$\mu$P, float $\beta$/bias", ARM_COLOR["mup"], "--")]),
    (r"hidden LR $\propto (64/D)^\gamma$ (H_rel)", [
        (f"gamma{g:g}:mup", rf"$\mu$P, $\gamma$={g:g}", GAMMA_COLOR[g], "-") for g in (1.0, 0.75, 0.5, 0.25, 0.0)]
     + [("base:std_torch", "PyTorch default", ARM_COLOR["std_torch"], ":")]),
]


def _load_json_dir(path, sweep):
    rows = []
    for fname in glob.glob(os.path.join(path, "*.json")):
        with open(fname) as fh:
            run = json.load(fh)
        cfg = run["config"]
        rows.append({"sweep": sweep, "arm": cfg["arm"], "width": cfg["width"], "precision": cfg["precision"],
                     "eta0": cfg["eta0"], "seed": cfg["seed"], "hidden_lr_exp": cfg.get("hidden_lr_exp", 1.0),
                     "final_val_loss": run["final_val_loss"], "diverged": bool(run["diverged"])})
    return pd.DataFrame(rows)


def load():
    """One row per run with a `variant` key such as 'noact:mup' or 'gamma0.5:mup', and `prec` bin/tern.

    Raises FileNotFoundError if results/bitnet_ablate/ or results/auto_lrexp/ is missing.
    """
    missing = [SOURCES[s] for s in ("bitnet_ablate", "auto_lrexp") if not os.path.isdir(SOURCES[s])]
    if missing:
        raise FileNotFoundError(
            f"raw run JSONs not found: {', '.join(missing)} (not in git). The results of this script are "
            f"committed in {os.path.join(OUT, '*.csv')} (optima.csv, penalties.csv, summary.csv).")
    parts = [_load_json_dir(SOURCES["bitnet_ablate"], "bitnet_ablate")]
    lrexp = _load_json_dir(SOURCES["auto_lrexp"], "auto_lrexp")
    parts.append(lrexp[lrexp.precision.str.startswith("bitnet")])
    if os.path.isdir(SOURCES["hgqbit_bitnet"]):
        parts.append(_load_json_dir(SOURCES["hgqbit_bitnet"], "hgqbit_bitnet"))
    else:   # fresh clone: the tracked summary CSV of the baseline sweep
        base = pd.read_csv(BASELINE_CSV, low_memory=False)
        base["sweep"], base["hidden_lr_exp"] = "hgqbit_bitnet", 1.0
        parts.append(base[["sweep", "arm", "width", "precision", "eta0", "seed", "hidden_lr_exp",
                           "final_val_loss", "diverged"]])
    df = pd.concat(parts, ignore_index=True)
    df["diverged"] = df["diverged"].astype(str).isin(["True", "true", "1"])
    df.loc[df.diverged | ~np.isfinite(df.final_val_loss.astype(float)), "final_val_loss"] = 5.0   # as the side project
    df["prec"] = df.precision.str.extract(r"bitnet_(bin|tern)")[0]
    suffix = df.precision.str.extract(r"bitnet_(?:bin|tern)_?(\w*)")[0].fillna("")
    kind = np.where(suffix != "", suffix, np.where(df.hidden_lr_exp != 1.0, "gamma", "base"))
    df["variant"] = [f"gamma{g:g}:{a}" if k == "gamma" else f"{k}:{a}"
                     for k, g, a in zip(kind, df.hidden_lr_exp, df.arm)]
    # muP with gamma = 1 is the muP baseline: also list it under the gamma group
    mup_base = df[df.variant == "base:mup"].copy()
    mup_base["variant"] = "gamma1:mup"
    return pd.concat([df, mup_base], ignore_index=True)


def optima(df):
    """eta*(D) per (variant, prec, width) by a quadratic fit in log2(eta) (analysis.analyze.optimum_table),
    plus `edge`: the raw seed-mean argmin sits at the smallest or largest LR of the grid."""
    opt = optimum_table(df, ["variant", "prec", "width"])
    edges = []
    for _, row in opt.iterrows():
        cell = df[(df.variant == row.variant) & (df.prec == row.prec) & (df.width == row.width)]
        mean_loss = cell.groupby("eta0").final_val_loss.mean()
        edges.append(mean_loss.idxmin() in (mean_loss.index.min(), mean_loss.index.max()))
    opt["edge"] = edges
    return opt


def penalties(df, opt):
    """Loss at width D with eta*(D=64) (nearest grid LR) minus the best loss at D."""
    rows = []
    for (variant, prec), runs in df.groupby(["variant", "prec"]):
        base = opt[(opt.variant == variant) & (opt.prec == prec) & (opt.width == BASE_WIDTH)]
        if base.empty:
            continue
        eta_base = float(base.eta_star.iloc[0])
        means = runs.groupby(["width", "eta0"]).final_val_loss.mean().reset_index()
        for width, at_width in means.groupby("width"):
            nearest = int(np.argmin(np.abs(np.log2(at_width.eta0.values) - math.log2(eta_base))))
            best = float(at_width.final_val_loss.min())
            rows.append({"variant": variant, "prec": prec, "width": width, "eta_used": at_width.eta0.values[nearest],
                         "loss_transfer": at_width.final_val_loss.values[nearest], "loss_best": best,
                         "penalty": at_width.final_val_loss.values[nearest] - best})
    return pd.DataFrame(rows)


def slope(opt_rows):
    """d log2(eta*) / d log2(D) over the bracketed optima (needs >= 3 widths)."""
    ok = opt_rows[~opt_rows.edge]
    if len(ok) < 3:
        return float("nan")
    return float(np.polyfit(np.log2(ok.width), np.log2(ok.eta_star), 1)[0])


def plot(table, column, ylabel, fname, log_y):
    fig, axes = plt.subplots(len(PRECISIONS), len(GROUPS), figsize=(4.0 * len(GROUPS), 3.2 * len(PRECISIONS)),
                             squeeze=False, layout="constrained")
    for i, prec in enumerate(PRECISIONS):
        for j, (title, series) in enumerate(GROUPS):
            ax = axes[i, j]
            for variant, label, color, linestyle in series:
                rows = table[(table.variant == variant) & (table.prec == prec)].sort_values("width")
                if rows.empty:
                    continue
                ax.plot(rows.width, rows[column], color=color, ls=linestyle, label=label, marker="o", ms=4)
                if "edge" in rows:   # optimum not bracketed by the LR grid: hollow marker
                    e = rows[rows.edge]
                    ax.plot(e.width, e[column], "o", ms=7, mfc="#fcfcfb", mec=color, ls="none")
            ax.set_xscale("log", base=2)
            if log_y:
                ax.set_yscale("log", base=2)
            ax.set_title(f"{title}\nbitnet_{prec}", fontsize=9)
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == len(PRECISIONS) - 1:
                ax.set_xlabel("width D")
            if i == 0:
                ax.legend(fontsize=6.5)
    fig.savefig(os.path.join(OUT, fname))
    plt.close(fig)


def main():
    style.apply()
    try:
        df = load()
    except FileNotFoundError as err:
        print(err)
        return
    os.makedirs(OUT, exist_ok=True)
    opt = optima(df)
    pen = penalties(df, opt)
    opt.to_csv(os.path.join(OUT, "optima.csv"), index=False)
    pen.to_csv(os.path.join(OUT, "penalties.csv"), index=False)
    plot(opt, "eta_star", r"$\eta^*$", "eta_star.png", True)
    plot(pen, "penalty", r"penalty of $\eta^*(64)$", "penalty.png", False)
    plot(opt, "best_grid_loss", "best val loss", "best_loss.png", False)
    summary = {"n_runs": {s: int((df.sweep == s).sum()) for s in df.sweep.unique()}}
    rows = []
    for (variant, prec), o in opt.groupby(["variant", "prec"]):
        p = pen[(pen.variant == variant) & (pen.prec == prec)]
        big = o[o.width == o.width.max()]
        rows.append({"variant": variant, "prec": prec, "slope": slope(o), "n_edge": int(o.edge.sum()),
                     "max_penalty": float(p.penalty.max()) if len(p) else float("nan"),
                     "penalty_D1024": float(p[p.width == 1024].penalty.iloc[0]) if (p.width == 1024).any() else float("nan"),
                     "best_loss_Dmax": float(big.best_grid_loss.iloc[0]), "D_max": int(big.width.iloc[0])})
    table = pd.DataFrame(rows).sort_values(["prec", "variant"])
    table.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    summary["table"] = table.to_dict(orient="records")
    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    pd.set_option("display.width", 200)
    print(json.dumps(summary["n_runs"]))
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
