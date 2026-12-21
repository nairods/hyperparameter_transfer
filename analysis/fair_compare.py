"""Study 2: does a well-scaled parametrisation buy anything at a fixed budget?

Re-analysis of the existing LR sweeps (no new runs), under three budgets:
  A. tuning budget: simulated LR search. Strategy "tune@D" samples k LRs of the sweep grid at the
     target width; "tune@Dp" samples them at a proxy width Dp (32 / 64) and transfers the choice.
     Cost = summed wall time of the k tuning runs + one run at the target width.
  B. hardware budget: loss vs bit operations (BOPs = sum over layers fan_in * fan_out * b_w * b_a)
     with the LR tuned at each width and with the LR transferred from D=64.
  C. training compute: loss vs training FLOPs (6 * params * samples seen) from the per-epoch
     validation history, and FLOPs needed to reach a loss threshold.

Run cost = median wall time of all runs of the setting at that width (arms differ only by node noise).
Selection-bias control: an LR is always chosen on seed 0 and scored on the mean of the other seeds
at that LR (seed 0 itself only where no other seed was run). Diverged / NaN runs count as chance
level (ln 5). BOPs assumptions: network inputs 16 bit for fixed-point / ternary / binary nets
(hls4ml-like), 8 bit for BitNet (its absmax input quantiser), 32 bit in FP32; activations as the
precision's activation quantiser (fixedN: N bits; ternary / binary / BitNet: 8 bits); ternary
weights count 2 bits; HGQ uses its measured final_bops.

python -m analysis.fair_compare [--targets 256,1024,2048] [--reps 400]
"""
import argparse
import json
import math
import os

import numpy as np
import pandas as pd

from . import style

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULT_ROOTS = [os.path.join(PROJECT_DIR, "results"),
                "/eos/home-d/dsloot/hyperparameter_transfer/results",
                "/eos/home-d/dsloot/hpt_side/results"]
SOURCES = ["v2_phase1_fp32", "std_fp32", "v2_phase2_fixed", "v2_phase3_precision", "v2_phase4_extreme",
           "hgqbit_bitnet", "hgqbit_hgq"]
CACHE_V = 1
CHANCE = math.log(5.0)
ARMS = ["std_lecun", "std_glorot", "std_torch", "sp", "sp_sqrtD", "mup", "umup"]
ARM_COLOR = dict(zip(["sp", "sp_sqrtD", "mup", "umup", "std_lecun", "std_glorot", "std_torch"],
                     style.CATEGORICAL))
SETTINGS = ["fp32", "fixed8_latent", "fixed8_auto", "fixed4_latent", "fixed4_auto", "ternary_latent",
            "ternary_auto", "binary_latent", "binary_auto", "bitnet_bin", "bitnet_tern",
            "hgq_b3e-06_wexp2", "hgq_b3e-07"]
DEFAULT_ETA = 1e-3      # "no tuning" baseline (Adam's usual default), not for u-muP
OUT = os.path.join(PROJECT_DIR, "plots", "fair_compare")


# ---------------------------------------------------------------- loading

def find_dir(sweep):
    for root in RESULT_ROOTS:
        d = os.path.join(root, sweep)
        if os.path.isdir(d):
            return d
    return None


def setting_label(c):
    p = c["precision"]
    if p == "fp32" or p.startswith("bitnet"):
        return p
    if p == "hgq":
        e = c.get("hgq_beta_exp", 0.0) or 0.0
        return f"hgq_b{c.get('hgq_beta', 3e-6):.0e}" + (f"_wexp{e:g}" if e else "")
    return f"{p}_{c['scale_mode']}"


def _w_bits(kq, precision):
    if precision.startswith("bitnet"):
        return 1 if precision.startswith("bitnet_bin") else 2
    if not kq:
        return 32
    return {"fixed": kq.get("bits"), "ternary": 2, "binary": 1}.get(kq.get("kind"))


def _a_bits(precision, first):
    if precision == "fp32":
        return 32
    if precision.startswith("bitnet"):
        return 8
    if first:
        return 16
    if precision.startswith("fixed"):
        return int(precision[5:])
    return 8


def run_row(r, sweep):
    c = r["config"]
    if (c.get("arch", "mlp") != "mlp" or c.get("depth", 3) != 3 or c.get("epochs") != 15
            or c.get("max_steps") or c.get("task", "multiclass") != "multiclass" or c.get("hidden_dims")
            or c.get("norm", "none") != "none" or c.get("weight_decay", 0) or c.get("mup_readout", "base") != "base"):
        return None
    p = c["precision"]
    layers = r["layers"]
    params = sum(l["fan_in"] * l["fan_out"] + l["fan_out"] for l in layers)
    if p == "hgq":
        bops = r.get("final_bops", np.nan)
    else:
        bops = 0.0
        for i, l in enumerate(layers):
            bw = _w_bits(l.get("kernel_quantizer"), p)
            bops += l["fan_in"] * l["fan_out"] * (bw if bw else np.nan) * _a_bits(p, i == 0)
    loss = r.get("final_val_loss")
    if loss is None or not np.isfinite(loss) or r.get("diverged"):
        loss = CHANCE
    hist = [min(v, CHANCE) if v is not None and np.isfinite(v) else CHANCE
            for v in r.get("history", {}).get("val_loss", [])]
    return {"sweep": sweep, "setting": setting_label(c), "arm": c["arm"], "width": c["width"],
            "eta0": float(c["eta0"]), "seed": c["seed"], "loss": min(loss, CHANCE),
            "auc": r.get("final_val_auc", np.nan), "wall": r.get("wall_time_s", np.nan),
            "params": params, "bops": bops, "samples_per_epoch": r["steps_per_epoch"] * c["batch_size"],
            "hist": hist}


def load_sweep(sweep):
    d = find_dir(sweep)
    if d is None:
        print(f"  {sweep}: no raw results found, skipped")
        return pd.DataFrame()
    cache = os.path.join(PROJECT_DIR, "results", "_cache", f"fair_{sweep}.pkl")
    if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(d):
        df = pd.read_pickle(cache)
        if df.attrs.get("v") == CACHE_V and df.attrs.get("src") == d:
            return df
    rows = []
    for f in os.listdir(d):
        if f.endswith(".json"):
            with open(os.path.join(d, f)) as fh:
                row = run_row(json.load(fh), sweep)
            if row is not None:
                rows.append(row)
    df = pd.DataFrame(rows)
    df.attrs.update(v=CACHE_V, src=d)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    df.to_pickle(cache)
    print(f"  {sweep}: {len(df)} runs from {d}")
    return df


def load_all():
    df = pd.concat([load_sweep(s) for s in SOURCES], ignore_index=True)
    df = df[df.width >= 32]
    return df[df.setting.isin(SETTINGS) & df.arm.isin(ARMS)].reset_index(drop=True)


# ---------------------------------------------------------------- per-width LR tables

def lr_tables(df):
    """{(setting, arm, width): DataFrame indexed by eta0 with l0 (seed-0 loss), lev (scoring loss),
    wall, bops, params, samples_per_epoch, hist (mean scoring history)}"""
    out = {}
    # cost of a run: median wall time over all runs of the setting at that width (all arms do the
    # same FLOPs; measured per-run times mostly reflect which condor node a run landed on)
    wall_ref = df.groupby(["setting", "width"])["wall"].median().to_dict()
    for key, g in df.groupby(["setting", "arm", "width"]):
        s0 = g[g.seed == 0].groupby("eta0")
        ev = g[g.seed != 0].groupby("eta0")
        t = pd.DataFrame({"l0": s0["loss"].mean()})
        if t.empty:
            continue
        t["lev"] = ev["loss"].mean().reindex(t.index)
        t["fallback"] = t["lev"].isna()
        t["lev"] = t["lev"].fillna(t["l0"])
        t["wall"] = wall_ref[(key[0], key[2])]    # same cost for every arm / LR at this width
        t["bops"] = g.groupby("eta0")["bops"].mean().reindex(t.index)
        t["params"] = g["params"].iloc[0]
        t["samples_per_epoch"] = g["samples_per_epoch"].iloc[0]
        hists = {}
        for eta in t.index:
            sel = g[(g.eta0 == eta) & (g.seed != 0)]
            if sel.empty:
                sel = g[(g.eta0 == eta) & (g.seed == 0)]
            hh = [h for h in sel["hist"] if len(h)]
            hists[eta] = np.mean(np.array(hh), axis=0) if hh else np.array([])
        t["hist"] = pd.Series(hists)
        out[key] = t.sort_index()
    return out


def nearest(t, eta):
    i = np.argmin(np.abs(np.log2(t.index.values) - math.log2(eta)))
    return t.index.values[i]


def tuned_eta(t):
    return t["l0"].idxmin()


# ---------------------------------------------------------------- A. tuning budget

def simulate(tabs, setting, arm, target, tune_w, ks, reps, rng):
    """Random search with k LRs at tune_w (seed 0), scored at target. Rows: k, cost (s), loss."""
    tt, tw = tabs.get((setting, arm, target)), tabs.get((setting, arm, tune_w))
    if tt is None or tw is None:
        return []
    etas, l0, wall = tw.index.values, tw["l0"].values, tw["wall"].values
    # target loss / wall at the nearest target-grid LR, for every tuning-grid LR
    near = [nearest(tt, e) for e in etas]
    lt = tt.loc[near, "lev"].values
    wt = tt.loc[near, "wall"].values
    rows = []
    n = len(etas)
    for k in ks:
        if k > n:
            continue
        idx = np.argsort(rng.random((reps, n)), axis=1)[:, :k]
        best = idx[np.arange(reps), np.argmin(l0[idx], axis=1)]
        cost = wall[idx].sum(axis=1)
        if tune_w != target:   # proxy tuning: plus one run at the target width (else the best
            cost = cost + wt[best]   # tuning run already is the final model)
        rows.append({"k": k, "cost_s": cost.mean(), "loss": lt[best].mean(),
                     "loss_q90": np.quantile(lt[best], 0.9)})
    return rows


def tuning_budget(tabs, targets, reps, seed=0):
    rng = np.random.default_rng(seed)
    ks = [1, 2, 3, 4, 6, 8, 12, 16, 25]
    rows = []
    for setting in SETTINGS:
        for arm in ARMS:
            for D in targets:
                for strat, tw in (("tune@D", D), ("tune@64", 64), ("tune@32", 32)):
                    for r in simulate(tabs, setting, arm, D, tw, ks, reps, rng):
                        rows.append({"setting": setting, "arm": arm, "target": D, "strategy": strat, **r})
                tt = tabs.get((setting, arm, D))
                if tt is not None and arm != "umup":
                    e = nearest(tt, DEFAULT_ETA)
                    rows.append({"setting": setting, "arm": arm, "target": D, "strategy": "eta=1e-3",
                                 "k": 0, "cost_s": tt.loc[e, "wall"], "loss": tt.loc[e, "lev"],
                                 "loss_q90": tt.loc[e, "lev"]})
    return pd.DataFrame(rows)


def budget_table(tb, mults=(1, 2, 4, 8, 16, 32)):
    """Best mean loss reachable with cost <= m x (mean cost of one target-width run in the setting)."""
    rows = []
    for (setting, D), g in tb.groupby(["setting", "target"]):
        unit = g[(g.strategy == "tune@D") & (g.k == 1)]["cost_s"].mean()
        if not np.isfinite(unit):
            continue
        for arm, ga in g.groupby("arm"):
            for m in mults:
                ok = ga[ga.cost_s <= m * unit]
                if ok.empty:
                    continue
                b = ok.loc[ok.loss.idxmin()]
                rows.append({"setting": setting, "target": D, "arm": arm, "budget_runs": m,
                             "loss": b.loss, "strategy": b.strategy, "k": int(b.k)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- B. hardware / C. compute

def per_width(tabs):
    """Tuned and transferred (from D=64) results per (setting, arm, width)."""
    rows = []
    for (setting, arm, w), t in tabs.items():
        base = tabs.get((setting, arm, 64))
        et = tuned_eta(t)
        rec = {"setting": setting, "arm": arm, "width": w, "params": t["params"].iloc[0],
               "samples_per_epoch": t["samples_per_epoch"].iloc[0],
               "eta_tuned": et, "loss_tuned": t.loc[et, "lev"], "bops_tuned": t.loc[et, "bops"],
               "hist_tuned": t.loc[et, "hist"], "wall_tuned": t.loc[et, "wall"]}
        if base is not None:
            ex = nearest(t, tuned_eta(base))
            rec.update(eta_transfer=ex, loss_transfer=t.loc[ex, "lev"], bops_transfer=t.loc[ex, "bops"],
                       hist_transfer=t.loc[ex, "hist"], wall_transfer=t.loc[ex, "wall"])
        rows.append(rec)
    return pd.DataFrame(rows)


def pareto(x, y):
    """Best y reachable with cost <= x; the front is extended flat to the largest x."""
    o = np.argsort(x)
    xs, ys, best = [], [], np.inf
    for i in o:
        if y[i] < best:
            best = y[i]
            xs.append(x[i])
            ys.append(y[i])
    if len(xs) and x[o[-1]] > xs[-1]:
        xs.append(x[o[-1]])
        ys.append(ys[-1])
    return np.array(xs), np.array(ys)


def bops_table(pw, budgets=(1e5, 1e6, 1e7, 1e8, 1e9)):
    rows = []
    for arm, g in pw.groupby("arm"):
        for kind in ("tuned", "transfer"):
            if f"loss_{kind}" not in g:
                continue
            gg = g.dropna(subset=[f"loss_{kind}", f"bops_{kind}"])
            for b in budgets:
                ok = gg[gg[f"bops_{kind}"] <= b]
                if ok.empty:
                    continue
                r = ok.loc[ok[f"loss_{kind}"].idxmin()]
                rows.append({"arm": arm, "lr": kind, "bops_budget": b, "loss": r[f"loss_{kind}"],
                             "setting": r.setting, "width": int(r.width)})
    return pd.DataFrame(rows)


def compute_points(pw, kind):
    """(setting, arm, width, epoch, flops, loss) at the tuned or transferred LR."""
    rows = []
    for _, r in pw.iterrows():
        h = r.get(f"hist_{kind}")
        if not isinstance(h, np.ndarray) or not len(h):
            continue
        for e, v in enumerate(h, start=1):
            rows.append({"setting": r.setting, "arm": r.arm, "width": r.width, "epoch": e,
                         "flops": 6.0 * r.params * r.samples_per_epoch * e, "loss": v})
    return pd.DataFrame(rows)


def threshold_table(cp_t, cp_x, pw, deltas=(0.005, 0.01, 0.02)):
    rows = []
    for setting, g in pw.groupby("setting"):
        best = g["loss_tuned"].min()
        for d in deltas:
            thr = best + d
            for arm in g.arm.unique():
                rec = {"setting": setting, "arm": arm, "threshold": round(thr, 4), "delta": d}
                for kind, cp in (("tuned", cp_t), ("transfer", cp_x)):
                    if cp.empty:
                        continue
                    sel = cp[(cp.setting == setting) & (cp.arm == arm) & (cp.loss <= thr)]
                    rec[f"flops_{kind}"] = sel.flops.min() if len(sel) else np.inf
                rows.append(rec)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- plots

def _plot_settings(settings):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(settings)
    nc = min(4, n)
    nr = math.ceil(n / nc)
    fig, axes = plt.subplots(nr, nc, figsize=(3.4 * nc, 2.8 * nr), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    return plt, fig, axes.ravel()


def plot_tuning(tb, D, out):
    g = tb[tb.target == D]
    settings = [s for s in SETTINGS if s in set(g.setting)]
    if not settings:
        return
    plt, fig, axes = _plot_settings(settings)
    ls = {"tune@D": "-", "tune@64": "--"}
    for ax, s in zip(axes, settings):
        gs = g[g.setting == s]
        unit = gs[(gs.strategy == "tune@D") & (gs.k == 1)]["cost_s"].mean()
        for arm in ARMS:
            ga = gs[gs.arm == arm]
            for strat, st in ls.items():
                c = ga[ga.strategy == strat].sort_values("k")
                if len(c):
                    ax.plot(c.cost_s / unit, c.loss, ls=st, marker="o", ms=2.5, color=ARM_COLOR[arm],
                            label=f"{style.ARM_LABEL.get(arm, arm)} {strat}")
            d = ga[ga.strategy == "eta=1e-3"]
            if len(d):
                ax.plot(d.cost_s / unit, d.loss, marker="x", ms=6, ls="none", color=ARM_COLOR[arm])
        ax.set_xscale("log", base=2)
        ax.set_title(s)
        ax.set_xlabel("tuning + training cost [target-width runs]")
        ax.set_ylabel("val loss (held-out seeds)")
        lo = gs[gs.strategy != "eta=1e-3"].loss.min()
        ax.set_ylim(lo - 0.005, lo + 0.08)
    axes[0].legend(fontsize=5, loc="upper right")
    fig.suptitle(f"Tuning budget at target width D={D}: solid = tune at D, dashed = tune at D=64 and "
                 f"transfer, x = fixed eta=1e-3", fontsize=9)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print("saved", out)


def plot_bops(pw, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, kind in zip(axes, ("tuned", "transfer")):
        for arm in ARMS:
            g = pw[pw.arm == arm].dropna(subset=[f"loss_{kind}", f"bops_{kind}"])
            if g.empty:
                continue
            ax.scatter(g[f"bops_{kind}"], g[f"loss_{kind}"], s=6, color=ARM_COLOR[arm], alpha=0.35)
            x, y = pareto(g[f"bops_{kind}"].values, g[f"loss_{kind}"].values)
            ax.step(x, y, where="post", color=ARM_COLOR[arm], label=style.ARM_LABEL.get(arm, arm))
        ax.set_xscale("log")
        ax.set_xlabel("BOPs")
        ax.set_title("LR tuned at each width" if kind == "tuned" else "LR transferred from D=64")
    axes[0].set_ylabel("val loss (held-out seeds)")
    axes[0].set_ylim(0.62, 0.80)
    axes[1].legend(fontsize=6)
    fig.suptitle("Hardware budget: Pareto fronts over all precisions and widths (dots: individual models)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print("saved", out)


def plot_compute(cp_t, cp_x, out):
    settings = [s for s in SETTINGS if s in set(cp_t.setting)]
    if not settings:
        return
    plt, fig, axes = _plot_settings(settings)
    for ax, s in zip(axes, settings):
        for cp, st in ((cp_t, "-"), (cp_x, "--")):
            g = cp[cp.setting == s]
            for arm in ARMS:
                ga = g[g.arm == arm]
                if ga.empty:
                    continue
                x, y = pareto(ga.flops.values, ga.loss.values)
                ax.step(x, y, where="post", ls=st, color=ARM_COLOR[arm],
                        label=style.ARM_LABEL.get(arm, arm) if st == "-" else None)
        ax.set_xscale("log")
        ax.set_title(s)
        ax.set_xlabel("training FLOPs")
        lo = cp_t[cp_t.setting == s].loss.min()
        ax.set_ylim(lo - 0.005, lo + 0.1)
    axes[0].set_ylabel("val loss")
    axes[0].legend(fontsize=5)
    fig.suptitle("Training compute: best loss reachable within a FLOP budget (over widths and epochs); "
                 "solid = LR tuned per width, dashed = LR from D=64", fontsize=9)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print("saved", out)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="256,1024,2048")
    ap.add_argument("--reps", type=int, default=400)
    a = ap.parse_args()
    style.apply()
    os.makedirs(OUT, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 300)
    df = load_all()
    print(df.groupby("setting").arm.unique())
    tabs = lr_tables(df)
    fb = np.mean([t["fallback"].mean() for t in tabs.values()])
    print(f"LR tables: {len(tabs)}; fraction of LR points scored on seed 0 only: {fb:.2f}")
    targets = [int(x) for x in a.targets.split(",")]
    summary = {}

    tb = tuning_budget(tabs, targets, a.reps)
    tb.to_csv(os.path.join(OUT, "tuning_budget.csv"), index=False)
    bt = budget_table(tb)
    bt.to_csv(os.path.join(OUT, "tuning_budget_table.csv"), index=False)
    for D in targets:
        plot_tuning(tb, D, os.path.join(OUT, f"tuning_budget_D{D}.png"))
        p = bt[bt.target == D].pivot_table(index=["setting", "budget_runs"], columns="arm", values="loss")
        if len(p):
            print(f"\nA. best held-out loss within m target-width runs of compute, D={D}:\n{p.round(4)}")
            summary[f"tuning_D{D}"] = {f"{s}|{m}": row.dropna().round(4).to_dict() for (s, m), row in p.iterrows()}

    pw = per_width(tabs)
    pw.drop(columns=[c for c in pw.columns if c.startswith("hist")]).to_csv(
        os.path.join(OUT, "per_width.csv"), index=False)
    plot_bops(pw, os.path.join(OUT, "bops_pareto.png"))
    bb = bops_table(pw)
    bb.to_csv(os.path.join(OUT, "bops_budget_table.csv"), index=False)
    p = bb.pivot_table(index=["bops_budget", "lr"], columns="arm", values="loss")
    print(f"\nB. best held-out loss within a BOPs budget (any precision / width):\n{p.round(4)}")
    summary["bops"] = {f"{b:.0e}|{k}": row.dropna().round(4).to_dict() for (b, k), row in p.iterrows()}

    cp_t, cp_x = compute_points(pw, "tuned"), compute_points(pw, "transfer")
    plot_compute(cp_t, cp_x, os.path.join(OUT, "compute_envelope.png"))
    th = threshold_table(cp_t, cp_x, pw)
    th.to_csv(os.path.join(OUT, "time_to_threshold.csv"), index=False)
    p = th[th.delta == 0.01].pivot_table(index="setting", columns="arm", values="flops_transfer",
                                         dropna=False)
    print(f"\nC. training FLOPs to reach (best tuned loss of the setting + 0.01), LR from D=64:\n"
          f"{p.map(lambda v: '' if pd.isna(v) else f'{v:.2e}' if np.isfinite(v) else 'never')}")
    summary["flops_to_best+0.01_transfer"] = {s: {k: (float(v) if np.isfinite(v) else None)
                                                  for k, v in row.dropna().items()} for s, row in p.iterrows()}
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=float)
    print("wrote", os.path.join(OUT, "summary.json"))


if __name__ == "__main__":
    main()
