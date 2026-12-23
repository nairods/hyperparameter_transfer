# `analysis/`: from run results to plots and tables

Every training run (`python -m hpt.train ...`) writes one JSON to `results/<sweep>/`. The modules in
this package read those JSONs (or the cached per-sweep summary `results/<sweep>.csv`), fit the
optimal learning rate, and write figures and tables to `plots/<name>/`. Each module is a script:

```bash
python -m analysis.<module> [options]      # run from the repository root
```

See the top-level [README](../README.md) for the study context (SP / μP / u-μP, QKeras QAT, BitNet,
HGQ) and the results. The docstring at the top of each module lists its inputs and outputs in full.

## Modules

| module | sweep(s) read | question | output folder | command |
|---|---|---|---|---|
| `analyze` | any sweep (comma-separated sweeps are merged) | Generic: loss vs η0 curves, η0\* vs width, cost of reusing η0\*(d_base) at other widths | `plots/<sweep>/` | `python -m analysis.analyze phase1_fp32` (`--facet precision --curve width`, `--d-base 64`) |
| `phase2_summary` | `phase2_fixed` + `phase1_fp32` (FP32 reference); any via `--sweep` / `--fp32` | Q2: does η0\* stay flat in width at fixed precision? How often do quantised hidden weights flip? | `plots/<sweep>/` or `plots/<name>/` | `python -m analysis.phase2_summary` |
| `precision` | `phase1_fp32,phase2_fixed,phase3_precision` | Q1: how far is the FP32 η0\* from the QAT optimum at fixed width, and what does reusing it cost? | `plots/q1/` (`--tag`) | `python -m analysis.precision` |
| `transfer_eval` | `transfer_eval` / `v2_transfer_eval` (raw JSONs) | Test accuracy / AUC and time-to-threshold when η0\* tuned at D=32 is reused vs re-tuned per width | `plots/<sweep>/` | `python -m analysis.transfer_eval [--sweep v2_transfer_eval]` |
| `finite_width` | v1 phases 1–6 (`--sweeps` for v2) | Below which width does LR transfer break down (D_c, D_η)? Source → target penalty heatmaps | `plots/finite_width/` (`--name`) | `python -m analysis.finite_width` |
| `umup_fanout` | v1: phases 1, 2, 5, 6 + `scale_stats`; v2: `v2_phase1_fp32`, `v2_phase2_fixed`, `v2_phase6_umup_fanout` + `v2_scale_stats` | Does the u-μP paper's input LR η/√fan_out keep u-μP at unit scale and reduce its quantisation penalty? | `plots/umup_fanout/`, `plots/v2_umup_fanout/` | `python -m analysis.umup_fanout [--version v2]` |
| `depth` | `phase7_depth` (`--sweep v2_phase7_depth`) | Does η0\* transfer across 1–32 residual blocks, and is depth-μP needed? | `plots/depth/` (`--name`) | `python -m analysis.depth` |
| `compare_versions` | v1 and v2 phases 1, 2, 5; `v2_ablation_fp32` | Do the v1 conclusions survive the corrected μP readout and Adam ε (v2)? Which correction matters? | `plots/v2_comparison/` | `python -m analysis.compare_versions` |
| `umup_mechanism` | `v2_phase1_fp32,v2_phase2_fixed,v2_swap,v2_prereq` | Why does μP beat u-μP under quantisation: unit-scale storage or per-layer constants? | `plots/umup_mechanism/` | `python -m analysis.umup_mechanism` |
| `latent_repick` | `v2_phase2_fixed`, `v2_latent_repick`, `v2_phase1_fp32`; `calib/v2/` | Do frozen-grid deficits disappear when the fixed-point format is re-picked per width? | `plots/v2_latent_repick/` | `python -m analysis.latent_repick` |
| `std_hgqbit` | `std_fp32`, `std_benchproto`, `hgqbit_bitnet`, `hgqbit_hgq` (+ FP32 references) | Side project: do framework-default inits transfer? LR / β transfer for BitNet and HGQ | `plots/<sweep>/` | `python -m analysis.std_hgqbit hgqbit_bitnet` |
| `fair_compare` | `v2_phase1_fp32`, `std_fp32`, `v2_phase2_fixed`, `v2_phase3_precision`, `v2_phase4_extreme`, `hgqbit_bitnet`, `hgqbit_hgq` (raw JSONs; summary CSVs as fallback, budget A only) | Study 2: does a well-scaled parametrisation pay off at a fixed tuning, hardware (BOPs) or training-compute budget? | `plots/fair_compare/` | `python -m analysis.fair_compare [--targets 256,1024,2048] [--reps 400]` |
| `auto_scale` | `auto_lrexp` or `auto_scale`; references `v2_phase2_fixed`, `hgqbit_bitnet` | Study 1: with auto-scaled quantisers, does a different hidden-LR exponent γ or scale variant restore width transfer? | `plots/auto_lrexp/`, `plots/auto_scale/` | `python -m analysis.auto_scale auto_lrexp` |
| `grad_scaling` | `grad_scaling` (runs with `--diag`, raw JSONs) | Study 3: do gradients, updates, activations and quantiser scales scale with width as predicted? | `plots/grad_scaling/` | `python -m analysis.grad_scaling [--sweep grad_scaling]` |
| `width_depth` | `wd_grid` (+ main checkout's `v2_phase7_depth.csv` as a check) | Study 4: does η0\* tuned at (D, L) = (64, 2) transfer jointly to (1024, 32)? | `plots/width_depth/` | `python -m analysis.width_depth` |
| `bitnet_ablation` | `bitnet_ablate` + `auto_lrexp` (BitNet rows) + `hgqbit_bitnet` (baseline; side-project worktree, or main checkout's `hgqbit_bitnet.csv`) | Why do SP / PyTorch-default BitNet nets transfer η0\* across width better than μP / u-μP? Ablates the activation absmax, the dynamic β, the Q1.7 clamp and the μP hidden-LR exponent γ | `plots/bitnet_ablation/` | `python -m analysis.bitnet_ablation` |
| `hls_degradation` | `results/hls_eval/<sweep>/` (`hls_width,hls_bench_lr,hls_bench`) | Study 6: how much does the bit-accurate hls4ml model deviate from the Python model, per parametrisation and QAT workflow? Leaves out dead models and `hls_bench` models at a superseded η\*(64) (listed in `models.csv`); `headline.csv` holds the README table's numbers | `plots/hls_degradation/` | `python -m analysis.hls_degradation` |
| `rules_table` | none (reads `hpt.parametrization`) | Keeps the per-arm parametrisation table in `docs/derivations.md` in sync with the code | `docs/derivations.md` | `python -m analysis.rules_table [--check]` |

Shared modules without a CLI of their own: `analyze` (helpers below; it also has the generic CLI
above) and `style`.

## Shared helpers in `analyze.py`

Most modules import these, so their behaviour defines the numbers in all figures.

- **`collect(sweep)`**: loads all run JSONs of a sweep into a DataFrame with one row per run:
  the run configuration (`CFG_COLS`, with `arm` replaced by `arm_label()`, e.g. `umup_fo`,
  `mup+norm`), final / best validation and test metrics, `diverged`, wall time, and optional
  diagnostics (transition rates `tr@...`, end-of-training scale statistics `pre_rms_<i>`, ...).
  Diverged or non-finite runs keep their row with NaN loss, so the divergence edge of the LR grid
  stays visible. Comma-separated sweep names are merged.
  - **Cache:** the DataFrame is saved as `results/<sweep>.csv`. It is reused while it is newer
    than `results/<sweep>/` and was written with the current `CACHE_VERSION`. Bump `CACHE_VERSION`
    whenever the columns of `collect()` change, so that stale caches are rebuilt.
  - **Fresh clone:** the raw per-run JSONs are not tracked in git, only `results/<sweep>.csv`. If
    `results/<sweep>/` does not exist, the CSV is used as is, so every CSV-based analysis can be
    rerun from a clone. A CSV with an older `CACHE_VERSION` cannot be rebuilt without the JSONs: it
    is used anyway, with a warning on stderr, and the `CFG_COLS` it lacks are added (`arch`,
    `depth_scaling`, `umup_input_lr`, `mup_readout`, `tag` with `collect`'s defaults, the others NaN).
  - `transfer_eval`, `grad_scaling`, `bitnet_ablation` and `hls_degradation` need data that is
    only in the raw JSONs (half-epoch checkpoints, per-step diagnostics, the ablation runs, HLS
    emulation results), so they cannot run from a fresh clone. `transfer_eval`, `grad_scaling` and
    `bitnet_ablation` then stop with a message saying so (`bitnet_ablation` points to its committed
    `plots/bitnet_ablation/*.csv`). `grad_scaling` and
    `fair_compare` keep their own pickle caches in `results/_cache/`; `grad_scaling` uses its cache
    when the raw JSONs are absent. `fair_compare` falls back to `results/<sweep>.csv` for a sweep
    without raw JSONs: budget A (tuning) is then complete, but those runs have no BOPs and no
    per-epoch history, so they are missing from budgets B and C.
  - `std_hgqbit.load` is a separate loader (same CSV-cache scheme, its own version `side1`) with
    extra side-project columns. Without raw JSONs it accepts its own CSVs and `collect`'s (current
    `CACHE_VERSION`) silently, others with a warning; with neither a CSV nor raw JSONs it raises
    `FileNotFoundError`. `std_hgqbit.load_ref` (FP32 references) uses `load`, and `--ref-root`
    only if this checkout lacks the sweep. It never writes a cache there, and accepts an up-to-date
    CSV of either loader there.
- **`fit_optimum(etas, losses)`**: the optimal LR η\*. The grid is coarse (2^0.5 steps), so a
  quadratic in log2(η) is fitted through the grid argmin and two neighbours on each side; its vertex
  is η\*. If the parabola opens downwards or its vertex lies outside the fitted window (the optimum is
  at the grid edge), the raw grid argmin is returned instead. NaN (diverged) points are ignored.
- **`optimum_table(df, group_cols)`**: one row per group with `eta_star`, `loss_star` (fitted
  optimum of the seed-mean loss), `log2_eta_star_std`, `best_grid_loss` and `n_seeds`. The
  uncertainty `log2_eta_star_std` is the standard deviation of log2 η\* over 200 bootstrap resamples
  of the seeds (in octaves; NaN for a single seed). LR points with more seeds than others (extra
  seeds were run near the optimum) are averaged over the seeds that exist.
- **`transfer_degradation(df, opt, group_cols, d_base)`**: the **transfer penalty**, i.e. the
  seed-mean loss at width D when using the η\* tuned at `d_base` (the grid LR nearest to it in log2),
  minus the best seed-mean loss at D. Columns `eta_transfer`, `loss_transfer`, `loss_best`,
  `degradation`. Other modules compute the same quantity for depth, precision or (width, depth) cells.
- **`plot_curves(df, facet, curve, metric, title, out, opt=None)`**: metric vs η0 on a log2 axis,
  one panel per `facet` value (e.g. arm), one line per `curve` value (e.g. width), seed mean with a
  min–max band, η\* as dotted lines if `opt` is given.
- **`plot_optimum(opt, facet, out, title)`**: η\* vs width (log-log) with bootstrap error bars and
  the fitted slope of log2 η\* vs log2 D in the legend (0 = the LR transfers across width unchanged).
- `PROJECT_DIR` (repository root), `CFG_COLS`, `arm_label(cfg)`.

## `style.py`

One place for colours, labels and orderings, so that an arm or precision looks the same in every
figure.

- `apply()`: shared matplotlib rcParams (light background, no top / right spines, light grid,
  200 dpi output).
- `WIDTH_RAMP` and `width_colors(widths)`: an ordinal blue ramp, light = narrow, dark = wide.
- `CATEGORICAL`: 9 distinct hues for arms / precisions. `arm_color(arm)` gives an arm the colour
  `CATEGORICAL[ARM_ORDER.index(arm) % 9]`, and `precision_colors()` does the same with the position in
  `PRECISION_ORDER`. Arms from position 9 of `ARM_ORDER` on (`mup+norm+wd`, `umup+norm+wd`, the
  `std_*` arms) therefore reuse the colours of the first arms.
- `ARM_ORDER`, `PRECISION_ORDER`: the canonical order of arms and precisions in legends and panels.
  Append new entries at the end so that existing colours do not change.
- `ARM_LABEL`: LaTeX display names of the arms (e.g. `mup` → μP); arms without an entry are
  shown by their raw name.

## Conventions used across modules

- **η\* / eta_star**: the fitted optimal base LR η0 of a group (see `fit_optimum`); slopes are
  least-squares fits of log2 η\* vs log2 D (or log2 L).
- **Transfer penalty**: loss at the target with the transferred LR (nearest grid point) minus the
  best loss at the target; ≥ 0, in validation-loss units. NaN when the transferred η\* itself is NaN
  (no finite loss at the source). In `width_depth` a cell whose transferred LR diverged has penalty
  inf; `summary.json` takes `max_penalty_*` / `mean_penalty_*` over the other cells and counts the
  diverged ones in `n_diverged_cells_*`.
- **Grid-edge flag**: an optimum whose raw argmin is the smallest or largest LR run is not
  bracketed. `width_depth` marks such cells with "e" and excludes them from slope fits.
- **Settings**: a precision setting is `fp32`, `<precision>_<scale_mode>` for QKeras (`latent` =
  frozen grid chosen at init, `auto` = QKeras `auto_po2`), `bitnet_bin` / `bitnet_tern`, or an HGQ
  β variant.
- Modules that read results from outside this checkout (`fair_compare.RESULT_ROOTS`,
  `width_depth.reproduce_phase7`, `std_hgqbit --ref-root`, `bitnet_ablation.SOURCES` /
  `BASELINE_CSV`) use absolute paths of the author's EOS checkouts (`fair_compare` and `std_hgqbit`
  look in this checkout first). Adjust them when running elsewhere.
- **FP32 references**: FP32 runs carry a `scale_mode` too (normally `latent`). Modules that take an
  FP32 best loss or η\* as a reference select `precision == "fp32"` (`phase2_summary --fp32`) and,
  where they index it by width, `scale_mode == "latent"` (`umup_fanout`, `umup_mechanism`).
