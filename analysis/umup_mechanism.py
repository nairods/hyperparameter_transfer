"""Why does muP beat u-muP under quantisation? Storage vs constants decomposition (v2 settings).

Variants (all MLP, width D = 32..2048):
  mup        muP                                  (v2_phase1_fp32, v2_phase2_fixed)
  mup_u      muP dynamics, stored at unit scale    (v2_swap)      == mup in FP32 (abc-symmetry)
  umup_m     u-muP dynamics, stored like muP       (v2_swap)      == umup in FP32
  umup       u-muP                                (v2_phase1_fp32, v2_phase2_fixed)
  mup+norm / umup+norm: + non-trainable RMS norm, independent weight decay, no biases (v2_prereq)

"storage" effect = mup -> mup_u and umup_m -> umup (same training dynamics, different stored scale);
"constants" effect = mup -> umup_m and mup_u -> umup (same storage, different per-layer O(1) constants).

Outputs (plots/umup_mechanism/):
  eta_star_vs_width.png, best_loss_vs_width.png, quant_penalty_vs_width.png, scale_stats.png,
  summary.csv (slope, transfer penalty at D=2048 using eta*(32), best loss at 2048, quant penalty),
  effective_rules.csv (effective init std and per-step update of each layer, muP vs u-muP)

python -m analysis.umup_mechanism
"""
import os

import numpy as np
import pandas as pd

from .analyze import PROJECT_DIR, collect, optimum_table

SWEEPS = "v2_phase1_fp32,v2_phase2_fixed,v2_swap,v2_prereq"
VARIANTS = ["mup", "mup_u", "umup_m", "umup", "mup+norm", "umup+norm", "mup+norm+wd", "umup+norm+wd"]
SETTINGS = [("fp32", "latent"), ("fixed8", "latent"), ("fixed8", "auto"), ("fixed4", "latent"),
            ("fixed4", "auto")]
WIDTHS = [32, 64, 128, 256, 512, 1024, 2048]


def load():
    frames = []
    for s in SWEEPS.split(","):
        if os.path.isdir(os.path.join(PROJECT_DIR, "results", s)):
            frames.append(collect(s))
    df = pd.concat(frames, ignore_index=True)
    wd = pd.to_numeric(df.get("weight_decay", 0.0), errors="coerce").fillna(0.0)
    df.loc[wd > 0, "arm"] = df.loc[wd > 0, "arm"] + "+wd"
    df = df[(df["tag"].fillna("") == "") & df.arm.isin(VARIANTS) & df.width.isin(WIDTHS)]
    keep = pd.Series(False, index=df.index)
    for prec, mode in SETTINGS:
        keep |= (df.precision == prec) & ((df.scale_mode == mode) | (prec == "fp32"))
    return df[keep]


def penalty_using(means, eta_src, width):
    m = means[means.width == width]
    if m.empty or not np.isfinite(eta_src):
        return np.nan
    etas = m.eta0.values
    e = etas[np.argmin(np.abs(np.log2(etas) - np.log2(eta_src)))]
    return m[m.eta0 == e]["final_val_loss"].iloc[0] - m["final_val_loss"].min()


def effective_rules(D=256, d_base=64, eta_ratio=None):
    """Effective init std (A*B) and effective per-step Adam update (A*C, x eta0) per layer."""
    from hpt.parametrization import get_tensor_rule, layer_shapes
    rows = []
    for arm in ("mup", "umup"):
        for role, fi, fo in layer_shapes(D):
            r = get_tensor_rule(arm, role, fi, fo, D, d_base)
            rows.append({"arm": arm, "role": role, "eff_init_std": r.multiplier * r.init_std,
                         "eff_update_per_eta0": r.multiplier * r.lr_mult, "bias_update_per_eta0": r.bias_lr_mult})
    t = pd.DataFrame(rows).drop_duplicates(["arm", "role"])
    if eta_ratio:
        piv = t.pivot(index="role", columns="arm", values="eff_update_per_eta0")
        bias = t.pivot(index="role", columns="arm", values="bias_update_per_eta0")
        t = pd.DataFrame({"umup/mup effective kernel update at optima": piv["umup"] / piv["mup"] * eta_ratio,
                          "umup/mup bias update at optima": bias["umup"] / bias["mup"] * eta_ratio,
                          "umup/mup effective init std": (t.pivot(index="role", columns="arm", values="eff_init_std")
                                                          .pipe(lambda p: p["umup"] / p["mup"]))})
    return t


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import style
    style.apply()
    out_dir = os.path.join(PROJECT_DIR, "plots", "umup_mechanism")
    os.makedirs(out_dir, exist_ok=True)
    df = load()
    variants = [v for v in VARIANTS if v in set(df.arm)]
    col = {v: style.CATEGORICAL[style.ARM_ORDER.index(v) % len(style.CATEGORICAL)] for v in variants}
    opt = optimum_table(df, ["arm", "width", "precision", "scale_mode"])
    means = df.groupby(["arm", "precision", "scale_mode", "width", "eta0"])["final_val_loss"].mean().reset_index()
    best = means.groupby(["arm", "precision", "scale_mode", "width"])["final_val_loss"].min().reset_index()

    rows = []
    for (prec, mode) in SETTINGS:
        for v in variants:
            o = opt[(opt.arm == v) & (opt.precision == prec) & (opt.scale_mode == mode)].set_index("width")
            if o.empty:
                continue
            ok = o[np.isfinite(o.eta_star)]
            slope = np.polyfit(np.log2(ok.index), np.log2(ok.eta_star), 1)[0] if len(ok) >= 3 else np.nan
            mm = means[(means.arm == v) & (means.precision == prec) & (means.scale_mode == mode)]
            b = best[(best.arm == v) & (best.precision == prec) & (best.scale_mode == mode)].set_index("width")
            bf = best[(best.arm == v) & (best.precision == "fp32")].set_index("width")
            rows.append({"precision": prec, "scale_mode": mode, "variant": v, "slope": slope,
                         "penalty_eta32_at_2048": penalty_using(mm, o.eta_star.get(32, np.nan), 2048),
                         "best_loss_2048": b.final_val_loss.get(2048, np.nan),
                         "quant_penalty_2048": (b.final_val_loss.get(2048, np.nan) - bf.final_val_loss.get(2048, np.nan))
                         if prec != "fp32" else 0.0,
                         "eta_star_256": o.eta_star.get(256, np.nan)})
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    with pd.option_context("display.width", 220):
        for metric in ("slope", "penalty_eta32_at_2048", "quant_penalty_2048", "best_loss_2048"):
            print(f"\n== {metric}")
            print(summ.pivot_table(index=["precision", "scale_mode"], columns="variant", values=metric)
                  .reindex(columns=variants).round(4).to_string())

    # storage vs constants decomposition (difference of quantities between paired variants)
    dec = []
    for metric in ("penalty_eta32_at_2048", "quant_penalty_2048", "slope"):
        p = summ.pivot_table(index=["precision", "scale_mode"], columns="variant", values=metric)
        if not {"mup", "mup_u", "umup_m", "umup"} <= set(p.columns):
            continue
        dec.append(pd.DataFrame({"metric": metric,
                                 "storage (mup->mup_u)": p["mup_u"] - p["mup"],
                                 "storage (umup_m->umup)": p["umup"] - p["umup_m"],
                                 "constants (mup->umup_m)": p["umup_m"] - p["mup"],
                                 "constants (mup_u->umup)": p["umup"] - p["mup_u"]}))
    if dec:
        dec = pd.concat(dec)
        dec.to_csv(os.path.join(out_dir, "decomposition.csv"))
        with pd.option_context("display.width", 220):
            print("\n== decomposition (positive = worse)\n" + dec.round(4).to_string())

    # effective per-layer rules at the measured optima (D=256, FP32)
    r = summ[(summ.precision == "fp32")].set_index("variant")["eta_star_256"]
    if {"mup", "umup"} <= set(r.index):
        eff = effective_rules(eta_ratio=r["umup"] / r["mup"])
        eff.to_csv(os.path.join(out_dir, "effective_rules.csv"))
        print(f"\n== u-muP vs muP effective per-layer rules at their FP32 optima (eta* ratio {r['umup'] / r['mup']:.1f})\n"
              + eff.round(3).to_string())

    # plots: eta*, best loss, quant penalty vs width
    for kind in ("eta_star", "best_loss", "quant_penalty"):
        fig, axes = plt.subplots(1, len(SETTINGS), figsize=(3.9 * len(SETTINGS), 3.6), squeeze=False,
                                 sharey=(kind != "eta_star"))
        for ax, (prec, mode) in zip(axes[0], SETTINGS):
            for v in variants:
                if kind == "eta_star":
                    o = opt[(opt.arm == v) & (opt.precision == prec) & (opt.scale_mode == mode)].sort_values("width")
                    x, y = o.width, o.eta_star
                else:
                    b = best[(best.arm == v) & (best.precision == prec) & (best.scale_mode == mode)].sort_values("width")
                    x, y = b.width, b.final_val_loss
                    if kind == "quant_penalty":
                        if prec == "fp32":
                            continue
                        bf = best[(best.arm == v) & (best.precision == "fp32")].set_index("width").final_val_loss
                        y = y.values - bf.reindex(x).values
                ls = "--" if v in ("mup_u", "umup_m") else "-"
                ax.plot(x, y, ls=ls, marker="o", ms=3.5, color=col[v], label=style.ARM_LABEL[v])
            ax.set_xscale("log", base=2)
            if kind == "eta_star":
                ax.set_yscale("log", base=2)
            if kind == "best_loss":
                ax.set_ylim(0.622, 0.66)
            ax.set_title("FP32" if prec == "fp32" else f"{prec}, scale '{mode}'")
            ax.set_xlabel("width D")
        axes[0, 0].set_ylabel({"eta_star": r"optimal $\eta_0^*$", "best_loss": "best val loss",
                               "quant_penalty": "best loss (quantised) − best loss (FP32)"}[kind])
        axes[0, -1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        fig.suptitle({"eta_star": "Optimal LR vs width (dashed = abc-symmetric twins)",
                      "best_loss": "Best val loss vs width",
                      "quant_penalty": "Quantisation penalty vs width"}[kind], fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"{kind}_vs_width.png"))
        plt.close(fig)

    # scale statistics at each width's optimum
    at = []
    for _, o in opt.iterrows():
        g = df[(df.arm == o.arm) & (df.precision == o.precision) & (df.scale_mode == o.scale_mode) & (df.width == o.width)]
        if g.empty or not np.isfinite(o.eta_star) or "pre_rms_1" not in g.columns:
            continue
        etas = np.sort(g.eta0.unique())
        at.append(g[g.eta0 == etas[np.argmin(np.abs(np.log2(etas) - np.log2(o.eta_star)))]])
    if at:
        at = pd.concat(at, ignore_index=True)
        at["hidden_pre_rms"] = at[["pre_rms_1", "pre_rms_2"]].mean(axis=1)
        at["max_bias"] = at[[c for c in at.columns if c.startswith("b_absmax_")]].max(axis=1)
        cc = [c for c in ("act_clip_0", "act_clip_1", "act_clip_2") if c in at.columns]
        at["act_clip"] = at[cc].mean(axis=1)
        wc = [c for c in ("w_rms_0", "w_rms_1", "w_rms_2", "w_rms_3") if c in at.columns]
        at["max_w_rms"] = at[wc].max(axis=1)
        at.to_csv(os.path.join(out_dir, "scale_stats_at_optimum.csv"), index=False)
        mets = [("hidden_pre_rms", "hidden pre-activation RMS"), ("max_bias", "max |bias|"),
                ("act_clip", "activations clipped")]
        sets = [("fp32", "latent"), ("fixed4", "latent"), ("fixed4", "auto")]
        fig, axes = plt.subplots(len(sets), len(mets), figsize=(4.3 * len(mets), 3.1 * len(sets)), squeeze=False)
        for r_, (prec, mode) in enumerate(sets):
            for c_, (m_, lab) in enumerate(mets):
                ax = axes[r_, c_]
                for v in variants:
                    g = at[(at.arm == v) & (at.precision == prec) & (at.scale_mode == mode)].groupby("width")[m_].mean()
                    if g.notna().any():
                        ax.plot(g.index, g.values, marker="o", ms=3.5, color=col[v],
                                ls="--" if v in ("mup_u", "umup_m") else "-", label=style.ARM_LABEL[v])
                ax.set_xscale("log", base=2)
                ax.set_title(f"{lab} ({'FP32' if prec == 'fp32' else prec + ', ' + mode})", fontsize=9)
        axes[0, -1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        fig.suptitle("End-of-training scale at each width's optimal LR", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "scale_stats.png"))
        plt.close(fig)
        with pd.option_context("display.width", 220):
            print("\n== scale stats (mean over widths)\n" +
                  at.groupby(["precision", "scale_mode", "arm"])[["hidden_pre_rms", "max_bias", "act_clip", "max_w_rms"]]
                  .mean().round(3).to_string())
    print("saved to", out_dir)


if __name__ == "__main__":
    main()
