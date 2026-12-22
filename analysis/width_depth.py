"""Study 4: joint width x depth transfer (wd_grid).

Residual MLP, D = 32..1024 x L = 1..32 blocks; SP and muP without depth scaling, muP + depth-muP
(branch multiplier and block LR x sqrt(L_base/L), L_base = 2); FP32 and fixed4 latent; seed 0.
Question: does eta* tuned at (D, L) = (64, 2) transfer to (1024, 32)?

Figures (plots/width_depth/):
  eta_star_heatmap.png     log2(eta*(D, L) / eta*(64, 2)); 'e' marks optima at the LR-grid edge
  penalty_heatmap.png      val loss at the (64, 2)-tuned eta (nearest grid point) - best val loss
  best_loss_heatmap.png    best val loss per cell
  eta_star_lines.png       eta* vs D (one line per L) and eta* vs L (one line per D)
  slopes.csv, optima.csv, penalties.csv, summary.json

python -m analysis.width_depth
"""
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

from . import style  # noqa: E402
from .analyze import PROJECT_DIR, collect, optimum_table  # noqa: E402

OUT = os.path.join(PROJECT_DIR, "plots", "width_depth")
VARIANTS = [("sp", "none"), ("mup", "none"), ("mup", "sqrt")]
VLABEL = {("sp", "none"): "SP", ("mup", "none"): r"$\mu$P", ("mup", "sqrt"): r"$\mu$P + depth-$\mu$P"}
SRC = (64, 2)
TGT = (1024, 32)
DIVERGING = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#e4e3df", "#eb6834"])
SEQUENTIAL = LinearSegmentedColormap.from_list("seq", ["#f3f6fb", "#86b6ef", "#2a78d6", "#0d366b"])


def load():
    df = collect("wd_grid")
    df["vname"] = df.arm + "_" + df.depth_scaling.fillna("none")
    return df


def optima(df):
    opt = optimum_table(df, ["vname", "precision", "width", "depth"])
    grid = df.groupby(["vname", "precision", "width", "depth"]).eta0.agg(["min", "max"]).reset_index()
    opt = opt.merge(grid, on=["vname", "precision", "width", "depth"])
    # argmin of the raw grid at an end point = optimum not bracketed
    edge = []
    for _, r in opt.iterrows():
        g = df[(df.vname == r.vname) & (df.precision == r.precision) & (df.width == r.width) & (df.depth == r.depth)]
        m = g.groupby("eta0").final_val_loss.mean()
        edge.append(bool(m.notna().any() and m.idxmin() in (m.index.min(), m.index.max())))
    opt["edge"] = edge
    return opt


def penalties(df, opt):
    rows = []
    for (v, p), g in df.groupby(["vname", "precision"]):
        o = opt[(opt.vname == v) & (opt.precision == p)]
        src = o[(o.width == SRC[0]) & (o.depth == SRC[1])]
        if src.empty:
            continue
        eta_src = float(src.eta_star.iloc[0])
        means = g.groupby(["width", "depth", "eta0"]).final_val_loss.mean().reset_index()
        for (w, L), gc in means.groupby(["width", "depth"]):
            j = int(np.argmin(np.abs(np.log2(gc.eta0.values) - math.log2(eta_src))))
            best = np.nanmin(gc.final_val_loss.values)
            lt = gc.final_val_loss.values[j]
            rows.append({"vname": v, "precision": p, "width": w, "depth": L, "eta_src": eta_src,
                         "eta_used": gc.eta0.values[j], "loss_transfer": lt, "loss_best": best,
                         "penalty": (lt - best) if np.isfinite(lt) else np.inf})
    return pd.DataFrame(rows)


def _heat(ax, mat, widths, depths, cmap, norm, fmt, marks=None):
    im = ax.imshow(mat, origin="lower", cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(len(depths)), depths)
    ax.set_yticks(range(len(widths)), widths)
    ax.grid(False)
    for i in range(len(widths)):
        for j in range(len(depths)):
            v = mat[i, j]
            if np.isfinite(v):
                txt = fmt(v) + ("e" if marks is not None and marks[i, j] else "")
                r, g, b = im.cmap(im.norm(v))[:3]
                lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
                ax.text(j, i, txt, ha="center", va="center", fontsize=6.5,
                        color="#fcfcfb" if lum < 0.45 else "#0b0b0b")
            else:
                ax.text(j, i, "div", ha="center", va="center", fontsize=6, color="#e34948")
    return im


def heatmaps(opt, pen, df):
    widths = sorted(df.width.unique())
    depths = sorted(df.depth.unique())
    precs = [p for p in ("fp32", "fixed4") if p in set(df.precision)]
    vnames = [f"{a}_{d}" for a, d in VARIANTS if f"{a}_{d}" in set(df.vname)]

    def grid_of(tab, col, v, p):
        m = np.full((len(widths), len(depths)), np.nan)
        e = np.zeros_like(m, dtype=bool)
        t = tab[(tab.vname == v) & (tab.precision == p)]
        for _, r in t.iterrows():
            i, j = widths.index(r.width), depths.index(r.depth)
            m[i, j] = r[col]
            if "edge" in t:
                e[i, j] = r.edge
        return m, e

    for name, tab, col, cmap, fmt, title in (
            ("eta_star_heatmap", opt, "eta_star", DIVERGING, lambda v: f"{v:+.1f}",
             r"$\log_2(\eta^*(D,L)/\eta^*(64,2))$"),
            ("penalty_heatmap", pen, "penalty", SEQUENTIAL, lambda v: f"{v:.3f}",
             r"val-loss penalty of $\eta^*(64, 2)$"),
            ("best_loss_heatmap", opt, "best_grid_loss", SEQUENTIAL, lambda v: f"{v:.3f}", "best val loss")):
        fig, axes = plt.subplots(len(precs), len(vnames), figsize=(3.6 * len(vnames), 3.1 * len(precs)),
                                 squeeze=False, layout="constrained")
        for i, p in enumerate(precs):
            for j, v in enumerate(vnames):
                m, e = grid_of(tab, col, v, p)
                if name == "eta_star_heatmap":
                    s = m[widths.index(SRC[0]), depths.index(SRC[1])]
                    m = np.log2(m / s)
                    norm = TwoSlopeNorm(vcenter=0, vmin=-4, vmax=4)
                elif name == "penalty_heatmap":
                    m = np.where(np.isinf(m), np.nan, m)
                    norm = matplotlib.colors.Normalize(0, max(0.02, np.nanpercentile(pen.penalty.replace(np.inf, np.nan), 95)))
                else:
                    norm = matplotlib.colors.Normalize(np.nanmin(opt.best_grid_loss), np.nanpercentile(opt.best_grid_loss, 95))
                im = _heat(axes[i, j], m, widths, depths, cmap, norm, fmt, e if name == "eta_star_heatmap" else None)
                a, d = v.split("_")
                axes[i, j].set_title(f"{VLABEL[(a, d)]}, {p}", fontsize=9)
                if j == 0:
                    axes[i, j].set_ylabel("width D")
                if i == len(precs) - 1:
                    axes[i, j].set_xlabel("blocks L")
            fig.colorbar(im, ax=axes[i, :].tolist(), shrink=0.85, pad=0.01)
        fig.suptitle(title + ("  (e: optimum at the LR-grid edge)" if name == "eta_star_heatmap" else ""), fontsize=10)
        fig.savefig(os.path.join(OUT, name + ".png"))
        plt.close(fig)


def slopes_and_lines(opt):
    rows = []
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), squeeze=False)
    precs = ["fp32", "fixed4"]
    for i, p in enumerate(precs):
        for j, (a, d) in enumerate(VARIANTS):
            v = f"{a}_{d}"
            o = opt[(opt.vname == v) & (opt.precision == p)]
            if o.empty:
                continue
            ax = axes[i, j]
            depths = sorted(o.depth.unique())
            cols = style.width_colors(depths)
            for L in depths:
                g = o[o.depth == L].sort_values("width")
                ax.plot(g.width, g.eta_star, marker="o", ms=3, color=cols[L], label=f"L={L}")
                ok = ~g.edge
                if ok.sum() >= 3:
                    s = np.polyfit(np.log2(g.width[ok]), np.log2(g.eta_star[ok]), 1)[0]
                    rows.append({"vname": v, "precision": p, "along": "width", "at": L, "slope": s})
            for w in sorted(o.width.unique()):
                g = o[(o.width == w) & ~o.edge].sort_values("depth")
                if len(g) >= 3:
                    s = np.polyfit(np.log2(g.depth), np.log2(g.eta_star), 1)[0]
                    rows.append({"vname": v, "precision": p, "along": "depth", "at": w, "slope": s})
            ax.set_xscale("log", base=2)
            ax.set_yscale("log", base=2)
            ax.set_title(f"{VLABEL[(a, d)]}, {p}", fontsize=9)
            ax.set_xlabel("width D")
            if j == 0:
                ax.set_ylabel(r"$\eta^*$")
    axes[0, -1].legend(fontsize=6.5, title="blocks", title_fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "eta_star_lines.png"))
    plt.close(fig)
    return pd.DataFrame(rows)


def reproduce_phase7(opt):
    """D = 128 cells vs v2_phase7_depth (same configs, other sweep; seeds 0..2 there)."""
    path = "/eos/home-d/dsloot/hyperparameter_transfer/results/v2_phase7_depth.csv"   # main checkout
    if not os.path.exists(path):
        return {"error": "no " + path}
    ref = pd.read_csv(path, low_memory=False)
    bad = ref.diverged.astype(str).isin(["True"]) | ~np.isfinite(ref.final_val_loss.astype(float))
    ref.loc[bad, "final_val_loss"] = np.nan
    ref["vname"] = ref.arm + "_" + ref.depth_scaling.fillna("none")
    ref = ref[ref.seed == 0]
    ro = optimum_table(ref, ["vname", "precision", "width", "depth"])
    m = opt[opt.width == 128].merge(ro, on=["vname", "precision", "width", "depth"], suffixes=("", "_ref"))
    if m.empty:
        return {"n": 0}
    d = np.abs(np.log2(m.eta_star / m.eta_star_ref))
    return {"n": int(len(m)), "max_abs_log2_eta_diff": float(d.max()), "median_abs_log2_eta_diff": float(d.median()),
            "max_abs_loss_diff": float(np.abs(m.best_grid_loss - m.best_grid_loss_ref).max())}


def main():
    style.apply()
    os.makedirs(OUT, exist_ok=True)
    df = load()
    opt = optima(df)
    pen = penalties(df, opt)
    opt.to_csv(os.path.join(OUT, "optima.csv"), index=False)
    pen.to_csv(os.path.join(OUT, "penalties.csv"), index=False)
    heatmaps(opt, pen, df)
    sl = slopes_and_lines(opt)
    sl.to_csv(os.path.join(OUT, "slopes.csv"), index=False)
    summ = {"n_runs": int(len(df)), "n_diverged": int(df.diverged.astype(bool).sum()),
            "edge_fraction": float(opt.edge.mean()), "reproduce_phase7_D128": reproduce_phase7(opt)}
    for (v, p), g in pen.groupby(["vname", "precision"]):
        t = g[(g.width == TGT[0]) & (g.depth == TGT[1])]
        summ[f"penalty_{v}_{p}_at_{TGT}"] = float(t.penalty.iloc[0]) if len(t) else None
        summ[f"max_penalty_{v}_{p}"] = float(g.penalty.replace(np.inf, np.nan).max())
        summ[f"mean_penalty_{v}_{p}"] = float(g.penalty.replace(np.inf, np.nan).mean())
    for (v, p, along), g in sl.groupby(["vname", "precision", "along"]):
        summ[f"slope_{along}_{v}_{p}"] = {int(a): round(float(s), 3) for a, s in zip(g["at"], g.slope)}
    json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
