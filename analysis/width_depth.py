"""Study 4: joint width x depth transfer (wd_grid).

Residual MLP, D = 32..1024 x L = 1..32 blocks; SP and muP without depth scaling, muP + depth-muP
(branch multiplier and block LR x sqrt(L_base/L), L_base = 2); FP32 and fixed4 latent; seed 0.
Question: does eta* tuned at (D, L) = (64, 2) transfer to (1024, 32)?

Reads results/wd_grid (via analyze.collect); as a consistency check also the main checkout's
results/v2_phase7_depth.csv (same configurations at D = 128).

Figures (plots/width_depth/):
  eta_star_heatmap.png     log2(eta*(D, L) / eta*(64, 2)); 'e' marks optima at the LR-grid edge
  penalty_heatmap.png      val loss at the (64, 2)-tuned eta (nearest grid point) - best val loss
  best_loss_heatmap.png    best val loss per cell
  eta_star_lines.png       eta* vs D, one line per L (the slopes along depth are only in slopes.csv)
  slopes.csv, optima.csv, penalties.csv, summary.json
summary.json: max_penalty_* / mean_penalty_* are taken over the cells where the transferred LR did not
diverge; n_diverged_cells_* counts the cells where it did (penalty inf in penalties.csv).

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
# (arm, depth_scaling) variants; their DataFrame key "vname" is "<arm>_<depth_scaling>"
VARIANTS = [("sp", "none"), ("mup", "none"), ("mup", "sqrt")]
VLABEL = {("sp", "none"): "SP", ("mup", "none"): r"$\mu$P", ("mup", "sqrt"): r"$\mu$P + depth-$\mu$P"}
SRC = (64, 2)       # (width, blocks) where eta* is tuned
TGT = (1024, 32)    # (width, blocks) it is transferred to in the headline number
DIVERGING = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#e4e3df", "#eb6834"])
SEQUENTIAL = LinearSegmentedColormap.from_list("seq", ["#f3f6fb", "#86b6ef", "#2a78d6", "#0d366b"])


def load():
    """All wd_grid runs, with the variant key vname = "<arm>_<depth_scaling>"."""
    df = collect("wd_grid")
    df["vname"] = df.arm + "_" + df.depth_scaling.fillna("none")
    return df


def optima(df):
    """optimum_table per (vname, precision, width, depth), plus the LR-grid range (min, max) of the
    cell and "edge" = True if the raw grid argmin is at the smallest or largest LR run (the optimum is
    not bracketed, so eta* is only a bound)."""
    opt = optimum_table(df, ["vname", "precision", "width", "depth"])
    grid = df.groupby(["vname", "precision", "width", "depth"]).eta0.agg(["min", "max"]).reset_index()
    opt = opt.merge(grid, on=["vname", "precision", "width", "depth"])
    # argmin of the raw grid at an end point = optimum not bracketed
    edge = []
    for _, row in opt.iterrows():
        cell_runs = df[(df.vname == row.vname) & (df.precision == row.precision) & (df.width == row.width)
                       & (df.depth == row.depth)]
        loss_by_eta = cell_runs.groupby("eta0").final_val_loss.mean()
        edge.append(bool(loss_by_eta.notna().any()
                         and loss_by_eta.idxmin() in (loss_by_eta.index.min(), loss_by_eta.index.max())))
    opt["edge"] = edge
    return opt


def penalties(df, opt):
    """Transfer penalty of eta*(SRC) in every (width, depth) cell, per (vname, precision).

    The grid LR nearest (in log2) to eta*(SRC) is used; penalty = its seed-mean val loss minus the
    cell's best, or inf if that run diverged (NaN, with eta_used NaN, if eta*(SRC) itself is NaN).
    Columns: vname, precision, width, depth, eta_src, eta_used, loss_transfer, loss_best, penalty.
    """
    rows = []
    for (vname, prec), runs in df.groupby(["vname", "precision"]):
        variant_opt = opt[(opt.vname == vname) & (opt.precision == prec)]
        source = variant_opt[(variant_opt.width == SRC[0]) & (variant_opt.depth == SRC[1])]
        if source.empty:
            continue
        eta_src = float(source.eta_star.iloc[0])
        means = runs.groupby(["width", "depth", "eta0"]).final_val_loss.mean().reset_index()
        for (w, L), cell in means.groupby(["width", "depth"]):
            best = np.nanmin(cell.final_val_loss.values)
            if not np.isfinite(eta_src):   # argmin would silently pick the smallest LR
                rows.append({"vname": vname, "precision": prec, "width": w, "depth": L, "eta_src": eta_src,
                             "eta_used": np.nan, "loss_transfer": np.nan, "loss_best": best, "penalty": np.nan})
                continue
            j = int(np.argmin(np.abs(np.log2(cell.eta0.values) - math.log2(eta_src))))
            loss_transfer = cell.final_val_loss.values[j]
            rows.append({"vname": vname, "precision": prec, "width": w, "depth": L, "eta_src": eta_src,
                         "eta_used": cell.eta0.values[j], "loss_transfer": loss_transfer, "loss_best": best,
                         "penalty": (loss_transfer - best) if np.isfinite(loss_transfer) else np.inf})
    return pd.DataFrame(rows)


def _heat(ax, mat, widths, depths, cmap, norm, fmt, marks=None):
    """Draw one annotated heatmap (rows = widths, columns = depths); NaN cells are labelled "div"
    (diverged), cells with marks[i, j] get an "e" suffix (optimum at the LR-grid edge)."""
    im = ax.imshow(mat, origin="lower", cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(len(depths)), depths)
    ax.set_yticks(range(len(widths)), widths)
    ax.grid(False)
    for i in range(len(widths)):
        for j in range(len(depths)):
            v = mat[i, j]
            if np.isfinite(v):
                txt = fmt(v) + ("e" if marks is not None and marks[i, j] else "")
                # text colour from the cell's luminance, so it stays readable on dark cells
                r, g, b = im.cmap(im.norm(v))[:3]
                lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
                ax.text(j, i, txt, ha="center", va="center", fontsize=6.5,
                        color="#fcfcfb" if lum < 0.45 else "#0b0b0b")
            else:
                ax.text(j, i, "div", ha="center", va="center", fontsize=6, color="#e34948")
    return im


def heatmaps(opt, pen, df):
    """Write eta_star_heatmap.png, penalty_heatmap.png and best_loss_heatmap.png
    (rows = precisions, columns = variants; each panel width x depth)."""
    widths = sorted(df.width.unique())
    depths = sorted(df.depth.unique())
    precs = [p for p in ("fp32", "fixed4") if p in set(df.precision)]
    vnames = [f"{a}_{d}" for a, d in VARIANTS if f"{a}_{d}" in set(df.vname)]

    def grid_of(tab, col, vname, prec):
        """(width x depth) matrix of `col` for one variant / precision, and the matrix of edge flags."""
        matrix = np.full((len(widths), len(depths)), np.nan)
        edge_marks = np.zeros_like(matrix, dtype=bool)
        sel = tab[(tab.vname == vname) & (tab.precision == prec)]
        for _, row in sel.iterrows():
            i, j = widths.index(row.width), depths.index(row.depth)
            matrix[i, j] = row[col]
            if "edge" in sel:
                edge_marks[i, j] = row.edge
        return matrix, edge_marks

    for name, tab, col, cmap, fmt, title in (
            ("eta_star_heatmap", opt, "eta_star", DIVERGING, lambda v: f"{v:+.1f}",
             r"$\log_2(\eta^*(D,L)/\eta^*(64,2))$"),
            ("penalty_heatmap", pen, "penalty", SEQUENTIAL, lambda v: f"{v:.3f}",
             r"val-loss penalty of $\eta^*(64, 2)$"),
            ("best_loss_heatmap", opt, "best_grid_loss", SEQUENTIAL, lambda v: f"{v:.3f}", "best val loss")):
        fig, axes = plt.subplots(len(precs), len(vnames), figsize=(3.6 * len(vnames), 3.1 * len(precs)),
                                 squeeze=False, layout="constrained")
        for i, prec in enumerate(precs):
            for j, vname in enumerate(vnames):
                matrix, edge_marks = grid_of(tab, col, vname, prec)
                if name == "eta_star_heatmap":
                    # octaves relative to the source cell; colour scale symmetric around 0
                    source_eta = matrix[widths.index(SRC[0]), depths.index(SRC[1])]
                    matrix = np.log2(matrix / source_eta)
                    norm = TwoSlopeNorm(vcenter=0, vmin=-4, vmax=4)
                elif name == "penalty_heatmap":
                    # inf (diverged at the transferred LR) is shown as "div"
                    matrix = np.where(np.isinf(matrix), np.nan, matrix)
                    penalty_p95 = np.nanpercentile(pen.penalty.replace(np.inf, np.nan), 95)
                    norm = matplotlib.colors.Normalize(0, max(0.02, penalty_p95))
                else:
                    norm = matplotlib.colors.Normalize(np.nanmin(opt.best_grid_loss),
                                                       np.nanpercentile(opt.best_grid_loss, 95))
                im = _heat(axes[i, j], matrix, widths, depths, cmap, norm, fmt,
                           edge_marks if name == "eta_star_heatmap" else None)
                arm, depth_scaling = vname.split("_")
                axes[i, j].set_title(f"{VLABEL[(arm, depth_scaling)]}, {prec}", fontsize=9)
                if j == 0:
                    axes[i, j].set_ylabel("width D")
                if i == len(precs) - 1:
                    axes[i, j].set_xlabel("blocks L")
            fig.colorbar(im, ax=axes[i, :].tolist(), shrink=0.85, pad=0.01)
        fig.suptitle(title + ("  (e: optimum at the LR-grid edge)" if name == "eta_star_heatmap" else ""),
                     fontsize=10)
        fig.savefig(os.path.join(OUT, name + ".png"))
        plt.close(fig)


def slopes_and_lines(opt):
    """Write eta_star_lines.png and return the log-log slopes of eta* along width (per depth) and along
    depth (per width). Optima at the LR-grid edge are excluded from the fits; at least 3 points needed.
    Columns: vname, precision, along ("width" / "depth"), at (the fixed depth / width), slope."""
    rows = []
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), squeeze=False)
    precs = ["fp32", "fixed4"]
    for i, prec in enumerate(precs):
        for j, (arm, depth_scaling) in enumerate(VARIANTS):
            vname = f"{arm}_{depth_scaling}"
            variant_opt = opt[(opt.vname == vname) & (opt.precision == prec)]
            if variant_opt.empty:
                continue
            ax = axes[i, j]
            depths = sorted(variant_opt.depth.unique())
            colors = style.width_colors(depths)
            for L in depths:
                line = variant_opt[variant_opt.depth == L].sort_values("width")
                ax.plot(line.width, line.eta_star, marker="o", ms=3, color=colors[L], label=f"L={L}")
                bracketed = ~line.edge
                if bracketed.sum() >= 3:
                    slope = np.polyfit(np.log2(line.width[bracketed]), np.log2(line.eta_star[bracketed]),
                                       1)[0]
                    rows.append({"vname": vname, "precision": prec, "along": "width", "at": L,
                                 "slope": slope})
            for w in sorted(variant_opt.width.unique()):
                line = variant_opt[(variant_opt.width == w) & ~variant_opt.edge].sort_values("depth")
                if len(line) >= 3:
                    slope = np.polyfit(np.log2(line.depth), np.log2(line.eta_star), 1)[0]
                    rows.append({"vname": vname, "precision": prec, "along": "depth", "at": w,
                                 "slope": slope})
            ax.set_xscale("log", base=2)
            ax.set_yscale("log", base=2)
            ax.set_title(f"{VLABEL[(arm, depth_scaling)]}, {prec}", fontsize=9)
            ax.set_xlabel("width D")
            if j == 0:
                ax.set_ylabel(r"$\eta^*$")
    axes[0, -1].legend(fontsize=6.5, title="blocks", title_fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "eta_star_lines.png"))
    plt.close(fig)
    return pd.DataFrame(rows)


def reproduce_phase7(opt):
    """D = 128 cells vs v2_phase7_depth (same configs, other sweep; seeds 0..2 there).

    Only seed 0 of the reference is used, so both sides are single-seed. Returns a dict with the
    number of matched cells and the max / median |log2 eta* difference| and max best-loss difference.
    """
    path = "/eos/home-d/dsloot/hyperparameter_transfer/results/v2_phase7_depth.csv"   # main checkout
    if not os.path.exists(path):
        return {"error": "no " + path}
    ref = pd.read_csv(path, low_memory=False)
    # same cleaning as analyze.collect: diverged / non-finite runs get NaN loss
    bad = ref.diverged.astype(str).isin(["True"]) | ~np.isfinite(ref.final_val_loss.astype(float))
    ref.loc[bad, "final_val_loss"] = np.nan
    ref["vname"] = ref.arm + "_" + ref.depth_scaling.fillna("none")
    ref = ref[ref.seed == 0]
    ref_opt = optimum_table(ref, ["vname", "precision", "width", "depth"])
    merged = opt[opt.width == 128].merge(ref_opt, on=["vname", "precision", "width", "depth"],
                                         suffixes=("", "_ref"))
    if merged.empty:
        return {"n": 0}
    abs_log2_diff = np.abs(np.log2(merged.eta_star / merged.eta_star_ref))
    return {"n": int(len(merged)), "max_abs_log2_eta_diff": float(abs_log2_diff.max()),
            "median_abs_log2_eta_diff": float(abs_log2_diff.median()),
            "max_abs_loss_diff": float(np.abs(merged.best_grid_loss - merged.best_grid_loss_ref).max())}


def main():
    style.apply()
    os.makedirs(OUT, exist_ok=True)
    df = load()
    opt = optima(df)
    pen = penalties(df, opt)
    opt.to_csv(os.path.join(OUT, "optima.csv"), index=False)
    pen.to_csv(os.path.join(OUT, "penalties.csv"), index=False)
    heatmaps(opt, pen, df)
    slope_table = slopes_and_lines(opt)
    slope_table.to_csv(os.path.join(OUT, "slopes.csv"), index=False)
    summary = {"n_runs": int(len(df)), "n_diverged": int(df.diverged.astype(bool).sum()),
               "edge_fraction": float(opt.edge.mean()), "reproduce_phase7_D128": reproduce_phase7(opt)}
    for (vname, prec), variant_pen in pen.groupby(["vname", "precision"]):
        target = variant_pen[(variant_pen.width == TGT[0]) & (variant_pen.depth == TGT[1])]
        summary[f"penalty_{vname}_{prec}_at_{TGT}"] = float(target.penalty.iloc[0]) if len(target) else None
        # max / mean over cells ignore cells where the transferred LR diverged (penalty inf); those are
        # counted separately, so that the worst case is not understated
        summary[f"max_penalty_{vname}_{prec}"] = float(variant_pen.penalty.replace(np.inf, np.nan).max())
        summary[f"mean_penalty_{vname}_{prec}"] = float(variant_pen.penalty.replace(np.inf, np.nan).mean())
        summary[f"n_diverged_cells_{vname}_{prec}"] = int(np.isinf(variant_pen.penalty).sum())
    for (vname, prec, along), variant_slopes in slope_table.groupby(["vname", "precision", "along"]):
        summary[f"slope_{along}_{vname}_{prec}"] = {
            int(at): round(float(slope), 3) for at, slope in zip(variant_slopes["at"], variant_slopes.slope)}
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
