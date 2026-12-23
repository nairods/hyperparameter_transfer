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

Reads the raw run JSONs of SOURCES from the first of RESULT_ROOTS that has them, cached as
results/_cache/fair_<sweep>.pkl. A sweep without raw JSONs in any root falls back to the summary CSV
<root>/<sweep>.csv (first root that has it, e.g. this checkout's results/ in a fresh clone): the CSV
has the final losses and wall times, so budget A is complete, but not the per-layer quantiser
descriptions (BOPs) or the per-epoch history, so such runs are left out of B and C. RESULT_ROOTS
lists the author's EOS checkouts after this one; adjust them elsewhere. Only the standard benchmark
MLP is used (depth 3, 15 epochs, no norm / weight decay, v2 readout), widths >= 32.

Writes plots/fair_compare/:
  tuning_budget.csv, tuning_budget_table.csv, tuning_budget_D<target>.png    (A)
  per_width.csv, bops_budget_table.csv, bops_pareto.png                      (B)
  time_to_threshold.csv, compute_envelope.png                                (C)
  summary.json                                                               headline numbers of A-C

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
# sweeps re-analysed (raw JSONs needed)
SOURCES = ["v2_phase1_fp32", "std_fp32", "v2_phase2_fixed", "v2_phase3_precision", "v2_phase4_extreme",
           "hgqbit_bitnet", "hgqbit_hgq"]
CACHE_V = 1                 # bump when run_row() output changes
CHANCE = math.log(5.0)      # cross-entropy of a uniform guess over the 5 jet classes
ARMS = ["std_lecun", "std_glorot", "std_torch", "sp", "sp_sqrtD", "mup", "umup"]
ARM_COLOR = dict(zip(["sp", "sp_sqrtD", "mup", "umup", "std_lecun", "std_glorot", "std_torch"],
                     style.CATEGORICAL))
# precision settings (see setting_label), in plotting order
SETTINGS = ["fp32", "fixed8_latent", "fixed8_auto", "fixed4_latent", "fixed4_auto", "ternary_latent",
            "ternary_auto", "binary_latent", "binary_auto", "bitnet_bin", "bitnet_tern",
            "hgq_b3e-06_wexp2", "hgq_b3e-07"]
DEFAULT_ETA = 1e-3      # "no tuning" baseline (Adam's usual default), not for u-muP
OUT = os.path.join(PROJECT_DIR, "plots", "fair_compare")


# ---------------------------------------------------------------- loading

def find_dir(sweep):
    """Raw-result directory of `sweep` in the first RESULT_ROOTS entry that has it, else None."""
    for root in RESULT_ROOTS:
        sweep_dir = os.path.join(root, sweep)
        if os.path.isdir(sweep_dir):
            return sweep_dir
    return None


def find_csv(sweep):
    """Summary CSV <root>/<sweep>.csv of `sweep` in the first RESULT_ROOTS entry that has it, else None."""
    for root in RESULT_ROOTS:
        path = os.path.join(root, f"{sweep}.csv")
        if os.path.exists(path):
            return path
    return None


def setting_label(c):
    """Precision setting of a run config: "fp32", "bitnet_*", "<fixedN|ternary|binary>_<scale_mode>",
    or "hgq_b<beta>[_wexp<exponent>]" for HGQ (beta scaled as (d_base/D)^exponent)."""
    prec = c["precision"]
    if prec == "fp32" or prec.startswith("bitnet"):
        return prec
    if prec == "hgq":
        beta_exp = c.get("hgq_beta_exp", 0.0) or 0.0
        return f"hgq_b{c.get('hgq_beta', 3e-6):.0e}" + (f"_wexp{beta_exp:g}" if beta_exp else "")
    return f"{prec}_{c['scale_mode']}"


def _w_bits(kq, precision):
    """Weight bits of a layer from its kernel-quantiser description `kq` (32 if unquantised)."""
    if precision.startswith("bitnet"):
        return 1 if precision.startswith("bitnet_bin") else 2
    if not kq:
        return 32
    return {"fixed": kq.get("bits"), "ternary": 2, "binary": 1}.get(kq.get("kind"))


def _a_bits(precision, first):
    """Bits of a layer's input activations; `first` = the input layer (it sees the network inputs)."""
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
    """One table row for run JSON `r`, or None if the run is not the standard benchmark MLP.

    Keys: sweep, setting, arm, width, eta0, seed, loss (final val loss; diverged / NaN and anything
    above chance are set to CHANCE), auc, wall (s), params, bops, samples_per_epoch, hist (per-epoch
    val loss, clipped at CHANCE the same way).
    """
    cfg = r["config"]
    if (cfg.get("arch", "mlp") != "mlp" or cfg.get("depth", 3) != 3 or cfg.get("epochs") != 15
            or cfg.get("max_steps") or cfg.get("task", "multiclass") != "multiclass" or cfg.get("hidden_dims")
            or cfg.get("norm", "none") != "none" or cfg.get("weight_decay", 0)
            or cfg.get("mup_readout", "base") != "base"):
        return None
    prec = cfg["precision"]
    layers = r["layers"]
    params = sum(layer["fan_in"] * layer["fan_out"] + layer["fan_out"] for layer in layers)
    if prec == "hgq":
        bops = r.get("final_bops", np.nan)   # HGQ learns per-weight bit widths: use its own count
    else:
        bops = 0.0
        for i, layer in enumerate(layers):
            w_bits = _w_bits(layer.get("kernel_quantizer"), prec)
            bops += (layer["fan_in"] * layer["fan_out"] * (w_bits if w_bits else np.nan)
                     * _a_bits(prec, i == 0))
    loss = r.get("final_val_loss")
    if loss is None or not np.isfinite(loss) or r.get("diverged"):
        loss = CHANCE
    hist = [min(v, CHANCE) if v is not None and np.isfinite(v) else CHANCE
            for v in r.get("history", {}).get("val_loss", [])]
    return {"sweep": sweep, "setting": setting_label(cfg), "arm": cfg["arm"], "width": cfg["width"],
            "eta0": float(cfg["eta0"]), "seed": cfg["seed"], "loss": min(loss, CHANCE),
            "auc": r.get("final_val_auc", np.nan), "wall": r.get("wall_time_s", np.nan),
            "params": params, "bops": bops, "samples_per_epoch": r["steps_per_epoch"] * cfg["batch_size"],
            "hist": hist}


def csv_rows(path, sweep):
    """run_row()-like table from a summary CSV (analyze.collect or std_hgqbit.load format).

    Same run selection and loss clipping as run_row(); params from hpt.parametrization.layer_shapes.
    Not in the CSV, hence NaN / empty: bops (except HGQ's final_bops), samples_per_epoch and hist; the
    raw-only selection keys max_steps (assumed unset) and, for analyze.collect CSVs, task / hidden_dims.
    """
    from hpt.parametrization import layer_shapes
    df = pd.read_csv(path, low_memory=False)

    def col(name, default):
        return df[name].where(df[name].notna(), default) if name in df else pd.Series(default, index=df.index)
    keep = ((col("arch", "mlp") == "mlp") & (col("depth", 3) == 3) & (col("epochs", np.nan) == 15)
            & (col("task", "multiclass") == "multiclass") & (col("hidden_dims", "").astype(str) == "")
            & (col("norm", "none") == "none") & (pd.to_numeric(col("weight_decay", 0), errors="coerce") == 0)
            & (col("mup_readout", "base") == "base"))
    rows = []
    for rec in df[keep].to_dict("records"):
        cfg = {k: v for k, v in rec.items() if not (isinstance(v, float) and math.isnan(v))}
        loss = rec.get("final_val_loss", np.nan)
        diverged = str(rec.get("diverged")) in ("True", "true", "1", "1.0")
        if not np.isfinite(loss) or diverged:
            loss = CHANCE
        width = int(rec["width"])
        rows.append({"sweep": sweep, "setting": setting_label(cfg),
                     # CSV arms carry analyze.arm_label's suffix; run_row() uses the config's arm
                     "arm": "umup" if rec["arm"] == "umup_fo" else rec["arm"],
                     "width": width, "eta0": float(rec["eta0"]), "seed": int(rec["seed"]), "loss": min(loss, CHANCE),
                     "auc": rec.get("final_val_auc", np.nan), "wall": rec.get("wall_time_s", np.nan),
                     "params": sum(fan_in * fan_out + fan_out for _, fan_in, fan_out in layer_shapes(width)),
                     "bops": rec.get("final_bops", np.nan) if cfg["precision"] == "hgq" else np.nan,
                     "samples_per_epoch": np.nan, "hist": []})
    return pd.DataFrame(rows)


def load_sweep(sweep):
    """run_row() table of one sweep; the pickle cache is reused while newer than the raw directory and
    written with the same CACHE_V from the same source directory. Without raw JSONs in any root the
    summary CSV is used (csv_rows); without either the sweep is skipped (empty table)."""
    sweep_dir = find_dir(sweep)
    if sweep_dir is None:
        csv_path = find_csv(sweep)
        if csv_path is None:
            print(f"  {sweep}: no raw results or summary CSV found, skipped")
            return pd.DataFrame()
        df = csv_rows(csv_path, sweep)
        print(f"  {sweep}: {len(df)} runs from the summary CSV {csv_path} (no raw JSONs: no BOPs / per-epoch "
              f"history, budgets B and C skip them)")
        return df
    cache = os.path.join(PROJECT_DIR, "results", "_cache", f"fair_{sweep}.pkl")
    if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(sweep_dir):
        df = pd.read_pickle(cache)
        if df.attrs.get("v") == CACHE_V and df.attrs.get("src") == sweep_dir:
            return df
    rows = []
    for fname in os.listdir(sweep_dir):
        if fname.endswith(".json"):
            with open(os.path.join(sweep_dir, fname)) as fh:
                row = run_row(json.load(fh), sweep)
            if row is not None:
                rows.append(row)
    df = pd.DataFrame(rows)
    df.attrs.update(v=CACHE_V, src=sweep_dir)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    df.to_pickle(cache)
    print(f"  {sweep}: {len(df)} runs from {sweep_dir}")
    return df


def load_all():
    """All SOURCES runs with width >= 32, restricted to SETTINGS and ARMS.

    Raises FileNotFoundError if no sweep of SOURCES has raw JSONs or a summary CSV in RESULT_ROOTS.
    """
    parts = [part for part in (load_sweep(s) for s in SOURCES) if len(part)]
    if not parts:
        raise FileNotFoundError(f"no runs of {', '.join(SOURCES)} found (raw JSONs <root>/<sweep>/ or summary "
                                f"CSVs <root>/<sweep>.csv) in RESULT_ROOTS = {RESULT_ROOTS}")
    df = pd.concat(parts, ignore_index=True)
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
    for key, runs in df.groupby(["setting", "arm", "width"]):
        # selection-bias control: choose on seed 0 (l0), score on the mean of the other seeds (lev)
        seed0 = runs[runs.seed == 0].groupby("eta0")
        other_seeds = runs[runs.seed != 0].groupby("eta0")
        table = pd.DataFrame({"l0": seed0["loss"].mean()})
        if table.empty:
            continue
        table["lev"] = other_seeds["loss"].mean().reindex(table.index)
        table["fallback"] = table["lev"].isna()    # LR run with seed 0 only: scored on seed 0
        table["lev"] = table["lev"].fillna(table["l0"])
        table["wall"] = wall_ref[(key[0], key[2])]    # same cost for every arm / LR at this width
        table["bops"] = runs.groupby("eta0")["bops"].mean().reindex(table.index)
        table["params"] = runs["params"].iloc[0]
        table["samples_per_epoch"] = runs["samples_per_epoch"].iloc[0]
        hists = {}
        for eta in table.index:
            sel = runs[(runs.eta0 == eta) & (runs.seed != 0)]
            if sel.empty:
                sel = runs[(runs.eta0 == eta) & (runs.seed == 0)]
            histories = [h for h in sel["hist"] if len(h)]
            hists[eta] = np.mean(np.array(histories), axis=0) if histories else np.array([])
        table["hist"] = pd.Series(hists)
        out[key] = table.sort_index()
    return out


def nearest(t, eta):
    """Grid LR of table `t` (index = eta0) closest to `eta` in log2."""
    i = np.argmin(np.abs(np.log2(t.index.values) - math.log2(eta)))
    return t.index.values[i]


def tuned_eta(t):
    """LR chosen by tuning on table `t`: the argmin of the seed-0 loss."""
    return t["l0"].idxmin()


# ---------------------------------------------------------------- A. tuning budget

def simulate(tabs, setting, arm, target, tune_w, ks, reps, rng):
    """Random search with k LRs at tune_w (seed 0), scored at target. Rows: k, cost (s), loss.

    Each of `reps` repetitions draws k distinct LRs of the tune_w grid without replacement, keeps the
    one with the lowest seed-0 loss and scores it at the nearest target-grid LR (held-out seeds).
    Returned per k: mean cost, mean loss and the 90% quantile of the loss over repetitions.
    """
    target_table, tune_table = tabs.get((setting, arm, target)), tabs.get((setting, arm, tune_w))
    if target_table is None or tune_table is None:
        return []
    etas, l0, wall = tune_table.index.values, tune_table["l0"].values, tune_table["wall"].values
    # target loss / wall at the nearest target-grid LR, for every tuning-grid LR
    nearest_target_etas = [nearest(target_table, e) for e in etas]
    target_loss = target_table.loc[nearest_target_etas, "lev"].values
    target_wall = target_table.loc[nearest_target_etas, "wall"].values
    rows = []
    n_etas = len(etas)
    for k in ks:
        if k > n_etas:
            continue
        # k random grid indices per repetition (first k of a random permutation)
        sampled = np.argsort(rng.random((reps, n_etas)), axis=1)[:, :k]
        best = sampled[np.arange(reps), np.argmin(l0[sampled], axis=1)]
        cost = wall[sampled].sum(axis=1)
        if tune_w != target:   # proxy tuning: plus one run at the target width (else the best
            cost = cost + target_wall[best]   # tuning run already is the final model)
        rows.append({"k": k, "cost_s": cost.mean(), "loss": target_loss[best].mean(),
                     "loss_q90": np.quantile(target_loss[best], 0.9)})
    return rows


def tuning_budget(tabs, targets, reps, seed=0):
    """simulate() for every setting, arm, target width and strategy (tune@D, tune@64, tune@32), plus
    the untuned baseline eta = DEFAULT_ETA (k = 0; not for u-muP, whose LR scale differs).
    Columns: setting, arm, target, strategy, k, cost_s, loss, loss_q90."""
    rng = np.random.default_rng(seed)
    ks = [1, 2, 3, 4, 6, 8, 12, 16, 25]
    rows = []
    for setting in SETTINGS:
        for arm in ARMS:
            for D in targets:
                for strategy, tune_width in (("tune@D", D), ("tune@64", 64), ("tune@32", 32)):
                    for result in simulate(tabs, setting, arm, D, tune_width, ks, reps, rng):
                        rows.append({"setting": setting, "arm": arm, "target": D, "strategy": strategy,
                                     **result})
                target_table = tabs.get((setting, arm, D))
                if target_table is not None and arm != "umup":
                    eta_default = nearest(target_table, DEFAULT_ETA)
                    rows.append({"setting": setting, "arm": arm, "target": D, "strategy": "eta=1e-3",
                                 "k": 0, "cost_s": target_table.loc[eta_default, "wall"],
                                 "loss": target_table.loc[eta_default, "lev"],
                                 "loss_q90": target_table.loc[eta_default, "lev"]})
    return pd.DataFrame(rows)


def budget_table(tb, mults=(1, 2, 4, 8, 16, 32)):
    """Best mean loss reachable with cost <= m x (mean cost of one target-width run in the setting)."""
    rows = []
    for (setting, D), target_rows in tb.groupby(["setting", "target"]):
        # cost unit: one training run at the target width (= tune@D with k = 1), averaged over arms
        unit = target_rows[(target_rows.strategy == "tune@D") & (target_rows.k == 1)]["cost_s"].mean()
        if not np.isfinite(unit):
            continue
        for arm, arm_rows in target_rows.groupby("arm"):
            for m in mults:
                affordable = arm_rows[arm_rows.cost_s <= m * unit]
                if affordable.empty:
                    continue
                best = affordable.loc[affordable.loss.idxmin()]
                rows.append({"setting": setting, "target": D, "arm": arm, "budget_runs": m,
                             "loss": best.loss, "strategy": best.strategy, "k": int(best.k)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- B. hardware / C. compute

def per_width(tabs):
    """Tuned and transferred (from D=64) results per (setting, arm, width).

    Columns: setting, arm, width, params, samples_per_epoch and, for kind in (tuned, transfer):
    eta_<kind>, loss_<kind> (held-out seeds), bops_<kind>, hist_<kind>, wall_<kind>. The transfer
    columns are missing / NaN when the setting has no D=64 table.
    """
    rows = []
    for (setting, arm, w), table in tabs.items():
        base = tabs.get((setting, arm, 64))
        eta_tuned = tuned_eta(table)
        rec = {"setting": setting, "arm": arm, "width": w, "params": table["params"].iloc[0],
               "samples_per_epoch": table["samples_per_epoch"].iloc[0],
               "eta_tuned": eta_tuned, "loss_tuned": table.loc[eta_tuned, "lev"],
               "bops_tuned": table.loc[eta_tuned, "bops"],
               "hist_tuned": table.loc[eta_tuned, "hist"], "wall_tuned": table.loc[eta_tuned, "wall"]}
        if base is not None:
            eta_transfer = nearest(table, tuned_eta(base))
            rec.update(eta_transfer=eta_transfer, loss_transfer=table.loc[eta_transfer, "lev"],
                       bops_transfer=table.loc[eta_transfer, "bops"],
                       hist_transfer=table.loc[eta_transfer, "hist"],
                       wall_transfer=table.loc[eta_transfer, "wall"])
        rows.append(rec)
    return pd.DataFrame(rows)


def pareto(x, y):
    """Best y reachable with cost <= x; the front is extended flat to the largest x."""
    order = np.argsort(x)
    xs, ys, best = [], [], np.inf
    for i in order:
        if y[i] < best:
            best = y[i]
            xs.append(x[i])
            ys.append(y[i])
    if len(xs) and x[order[-1]] > xs[-1]:
        xs.append(x[order[-1]])
        ys.append(ys[-1])
    return np.array(xs), np.array(ys)


def bops_table(pw, budgets=(1e5, 1e6, 1e7, 1e8, 1e9)):
    """Best held-out loss per arm within each BOPs budget, over all settings and widths, for the tuned
    and the transferred LR. Columns: arm, lr (tuned / transfer), bops_budget, loss, setting, width."""
    rows = []
    for arm, arm_rows in pw.groupby("arm"):
        for kind in ("tuned", "transfer"):
            if f"loss_{kind}" not in arm_rows:
                continue
            valid = arm_rows.dropna(subset=[f"loss_{kind}", f"bops_{kind}"])
            for budget in budgets:
                affordable = valid[valid[f"bops_{kind}"] <= budget]
                if affordable.empty:
                    continue
                best = affordable.loc[affordable[f"loss_{kind}"].idxmin()]
                rows.append({"arm": arm, "lr": kind, "bops_budget": budget, "loss": best[f"loss_{kind}"],
                             "setting": best.setting, "width": int(best.width)})
    return pd.DataFrame(rows)


def compute_points(pw, kind):
    """(setting, arm, width, epoch, flops, loss) at the tuned or transferred LR.

    Training FLOPs after `epoch` epochs are estimated as 6 * params * samples seen (forward + backward).
    """
    rows = []
    for _, row in pw.iterrows():
        hist = row.get(f"hist_{kind}")
        if not isinstance(hist, np.ndarray) or not len(hist):
            continue
        for epoch, loss in enumerate(hist, start=1):
            rows.append({"setting": row.setting, "arm": row.arm, "width": row.width, "epoch": epoch,
                         "flops": 6.0 * row.params * row.samples_per_epoch * epoch, "loss": loss})
    return pd.DataFrame(rows, columns=["setting", "arm", "width", "epoch", "flops", "loss"])


def threshold_table(cp_t, cp_x, pw, deltas=(0.005, 0.01, 0.02)):
    """Fewest training FLOPs (over widths and epochs) at which each arm reaches loss <= threshold, with
    threshold = best tuned loss of the setting (any arm / width) + delta; inf if never reached.
    `cp_t` / `cp_x` are compute_points() at the tuned / transferred LR.
    Columns: setting, arm, threshold, delta, flops_tuned, flops_transfer."""
    rows = []
    for setting, setting_rows in pw.groupby("setting"):
        best = setting_rows["loss_tuned"].min()
        for delta in deltas:
            threshold = best + delta
            for arm in setting_rows.arm.unique():
                rec = {"setting": setting, "arm": arm, "threshold": round(threshold, 4), "delta": delta}
                for kind, cp in (("tuned", cp_t), ("transfer", cp_x)):
                    if cp.empty:
                        continue
                    sel = cp[(cp.setting == setting) & (cp.arm == arm) & (cp.loss <= threshold)]
                    rec[f"flops_{kind}"] = sel.flops.min() if len(sel) else np.inf
                rows.append(rec)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- plots

def _plot_settings(settings):
    """Figure with one panel per setting (at most 4 columns); unused panels are hidden.
    Returns (pyplot module, figure, flat array of axes)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n_panels = len(settings)
    n_cols = min(4, n_panels)
    n_rows = math.ceil(n_panels / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.4 * n_cols, 2.8 * n_rows), squeeze=False)
    for ax in axes.ravel()[n_panels:]:
        ax.axis("off")
    return plt, fig, axes.ravel()


def plot_tuning(tb, D, out):
    """tuning_budget_D<D>.png: held-out loss vs tuning + training cost, one panel per setting."""
    at_target = tb[tb.target == D]
    settings = [s for s in SETTINGS if s in set(at_target.setting)]
    if not settings:
        return
    plt, fig, axes = _plot_settings(settings)
    linestyles = {"tune@D": "-", "tune@64": "--"}
    for ax, setting in zip(axes, settings):
        setting_rows = at_target[at_target.setting == setting]
        unit = setting_rows[(setting_rows.strategy == "tune@D") & (setting_rows.k == 1)]["cost_s"].mean()
        for arm in ARMS:
            arm_rows = setting_rows[setting_rows.arm == arm]
            for strategy, linestyle in linestyles.items():
                curve = arm_rows[arm_rows.strategy == strategy].sort_values("k")
                if len(curve):
                    ax.plot(curve.cost_s / unit, curve.loss, ls=linestyle, marker="o", ms=2.5,
                            color=ARM_COLOR[arm], label=f"{style.ARM_LABEL.get(arm, arm)} {strategy}")
            default_lr = arm_rows[arm_rows.strategy == "eta=1e-3"]
            if len(default_lr):
                ax.plot(default_lr.cost_s / unit, default_lr.loss, marker="x", ms=6, ls="none",
                        color=ARM_COLOR[arm])
        ax.set_xscale("log", base=2)
        ax.set_title(setting)
        ax.set_xlabel("tuning + training cost [target-width runs]")
        ax.set_ylabel("val loss (held-out seeds)")
        best_loss = setting_rows[setting_rows.strategy != "eta=1e-3"].loss.min()
        ax.set_ylim(best_loss - 0.005, best_loss + 0.08)
    axes[0].legend(fontsize=5, loc="upper right")
    fig.suptitle(f"Tuning budget at target width D={D}: solid = tune at D, dashed = tune at D=64 and "
                 f"transfer, x = fixed eta=1e-3", fontsize=9)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print("saved", out)


def plot_bops(pw, out):
    """bops_pareto.png: loss vs BOPs of all models (dots) and each arm's Pareto front (steps)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, kind in zip(axes, ("tuned", "transfer")):
        for arm in ARMS:
            arm_rows = pw[pw.arm == arm].dropna(subset=[f"loss_{kind}", f"bops_{kind}"])
            if arm_rows.empty:
                continue
            ax.scatter(arm_rows[f"bops_{kind}"], arm_rows[f"loss_{kind}"], s=6, color=ARM_COLOR[arm],
                       alpha=0.35)
            x, y = pareto(arm_rows[f"bops_{kind}"].values, arm_rows[f"loss_{kind}"].values)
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
    """compute_envelope.png: best loss reachable within a FLOP budget per setting (tuned / transferred)."""
    settings = [s for s in SETTINGS if s in set(cp_t.setting)]
    if not settings:
        return
    plt, fig, axes = _plot_settings(settings)
    for ax, setting in zip(axes, settings):
        for cp, linestyle in ((cp_t, "-"), (cp_x, "--")):
            setting_rows = cp[cp.setting == setting]
            for arm in ARMS:
                arm_rows = setting_rows[setting_rows.arm == arm]
                if arm_rows.empty:
                    continue
                x, y = pareto(arm_rows.flops.values, arm_rows.loss.values)
                ax.step(x, y, where="post", ls=linestyle, color=ARM_COLOR[arm],
                        label=style.ARM_LABEL.get(arm, arm) if linestyle == "-" else None)
        ax.set_xscale("log")
        ax.set_title(setting)
        ax.set_xlabel("training FLOPs")
        best_loss = cp_t[cp_t.setting == setting].loss.min()
        ax.set_ylim(best_loss - 0.005, best_loss + 0.1)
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
    fallback_frac = np.mean([t["fallback"].mean() for t in tabs.values()])
    print(f"LR tables: {len(tabs)}; fraction of LR points scored on seed 0 only: {fallback_frac:.2f}")
    targets = [int(x) for x in a.targets.split(",")]
    summary = {}

    # A. tuning budget
    tuning = tuning_budget(tabs, targets, a.reps)
    tuning.to_csv(os.path.join(OUT, "tuning_budget.csv"), index=False)
    budget = budget_table(tuning)
    budget.to_csv(os.path.join(OUT, "tuning_budget_table.csv"), index=False)
    for D in targets:
        plot_tuning(tuning, D, os.path.join(OUT, f"tuning_budget_D{D}.png"))
        pivot = budget[budget.target == D].pivot_table(index=["setting", "budget_runs"], columns="arm",
                                                       values="loss")
        if len(pivot):
            print(f"\nA. best held-out loss within m target-width runs of compute, D={D}:\n{pivot.round(4)}")
            summary[f"tuning_D{D}"] = {f"{s}|{m}": row.dropna().round(4).to_dict()
                                       for (s, m), row in pivot.iterrows()}

    # B. hardware budget
    width_results = per_width(tabs)
    width_results.drop(columns=[c for c in width_results.columns if c.startswith("hist")]).to_csv(
        os.path.join(OUT, "per_width.csv"), index=False)
    plot_bops(width_results, os.path.join(OUT, "bops_pareto.png"))
    bops_budget = bops_table(width_results)
    bops_budget.to_csv(os.path.join(OUT, "bops_budget_table.csv"), index=False)
    if len(bops_budget):
        pivot = bops_budget.pivot_table(index=["bops_budget", "lr"], columns="arm", values="loss")
        print(f"\nB. best held-out loss within a BOPs budget (any precision / width):\n{pivot.round(4)}")
        summary["bops"] = {f"{b:.0e}|{k}": row.dropna().round(4).to_dict() for (b, k), row in pivot.iterrows()}
    else:
        print("\nB. no BOPs (they need the raw run JSONs)")

    # C. training compute
    compute_tuned = compute_points(width_results, "tuned")
    compute_transfer = compute_points(width_results, "transfer")
    plot_compute(compute_tuned, compute_transfer, os.path.join(OUT, "compute_envelope.png"))
    thresholds = threshold_table(compute_tuned, compute_transfer, width_results)
    thresholds.to_csv(os.path.join(OUT, "time_to_threshold.csv"), index=False)
    if "flops_transfer" in thresholds:
        pivot = thresholds[thresholds.delta == 0.01].pivot_table(index="setting", columns="arm",
                                                                 values="flops_transfer", dropna=False)
        print(f"\nC. training FLOPs to reach (best tuned loss of the setting + 0.01), LR from D=64:\n"
              f"{pivot.map(lambda v: '' if pd.isna(v) else f'{v:.2e}' if np.isfinite(v) else 'never')}")
        summary["flops_to_best+0.01_transfer"] = {s: {k: (float(v) if np.isfinite(v) else None)
                                                      for k, v in row.dropna().items()}
                                                  for s, row in pivot.iterrows()}
    else:
        print("\nC. no per-epoch histories with the LR from D=64 (they need the raw run JSONs)")
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=float)
    print("wrote", os.path.join(OUT, "summary.json"))


if __name__ == "__main__":
    main()
