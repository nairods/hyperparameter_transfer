# Sweep configs

Each JSON file here declares one sweep: a grid of `hpt.train` configurations, usually crossed with
a geometric grid of Adam learning rates. `sweeps/make_sweep.py` expands a config into the list of
runs that still have to be done and packs them into HTCondor jobs (see [`../sweeps/README.md`](../sweeps/README.md)):

```bash
python -m sweeps.make_sweep configs/v2_phase1_fp32.json   # -> sweeps/v2_phase1_fp32.args
condor/submit.sh sweeps/v2_phase1_fp32.args
```

Results land in `results/<sweep>/<run_id>.json`, one file per run.

## Schema

```jsonc
{
  "sweep": "v2_phase1_fp32",            // name: results/<sweep>/, sweeps/<sweep>.args, condor batch name
  "_comment": "free text",             // optional, ignored by the code
  "grid": {                             // Cartesian product of all lists
    "arm": ["sp", "mup", "umup"],      // required key: selects the eta0 grid below
    "width": [32, 64, 128],             // required key
    "precision": ["fp32"],
    "scale_mode": ["latent"],
    "seed": [0, 1, 2]
    // ... any other hpt.train option (depth, arch, hidden_lr_exp, hgq_beta, ...)
  },
  "eta0": {                             // LR grid per arm: eta0 = center * 2^(k * step), k = k_min..k_max
    "sp":   {"center": 0.0078125, "k_min": -10, "k_max": 10, "step": 0.5},
    "mup":  {"center": 0.0078125, "k_min": -10, "k_max": 10, "step": 0.5},
    "umup": {"center": 0.125,     "k_min": -10, "k_max": 10, "step": 0.5}
  },
  "fixed": {"epochs": 15},              // optional: options applied to every run of every block
  "max_width_per_arm": {"sp": 1024},    // optional: drop grid points wider than this for an arm
  "extra_grids": [                      // optional: more blocks with their own grid / eta0
    {"grid": {...}, "eta0": {...}}
  ]
}
```

Keys of `grid` and `fixed` are `hpt.train` options with `_` instead of `-` (`scale_mode` ->
`--scale-mode`). Booleans become bare flags (`"no_bias": [true]` -> `--no-bias`); `null` values are
omitted. Run `python -m hpt.train --help` for the full list.

### How a config expands

1. The main block (`grid` + `eta0`) and every entry of `extra_grids` are expanded independently.
2. For one block, every combination of its grid lists is formed (`itertools.product` in key order).
   Combinations with `width > max_width_per_arm[arm]` are dropped.
3. Each combination is crossed with the eta0 grid of its arm:
   `eta0 = center * 2^(k * step)` for integer `k` from `k_min` to `k_max` (`step` defaults to 0.5),
   rounded to 6 significant digits. `k_min` / `k_max` count grid steps and must be integers (the
   generator stops with an error otherwise); change `step` for a finer or coarser grid. With `step: 0.5` neighbouring LRs differ by a factor sqrt(2);
   `k_min = -10 .. k_max = 10` spans 21 points, +-5 octaves around `center`. A single fixed LR is
   `{"center": x, "k_min": 0, "k_max": 0}`.
4. `fixed` is merged into every run; a key that is also in the block's grid takes the grid value.
5. Every run gets `--sweep <sweep>`. Its run id (hash of the full configuration, `hpt.train.run_id`)
   is computed; duplicates are dropped and runs whose `results/<sweep>/<run_id>.json` exists are
   skipped.

Example: `v2_phase1_fp32` = 4 arms x 7 widths x 3 seeds x 21 LRs (main block) + 4 arms x 3 widths x
5 seeds x 25 LRs (extra block) = 1764 + 1500 = 3264 runs.

**v1 vs v2 settings.** Configs without the `v2_` prefix from the original study (`phase*`) pin the
v1 training settings in `fixed` (`"adam_eps": 1e-8, "mup_readout": "legacy"`); everything else
uses the current defaults (Adam eps 1e-14, corrected muP readout). Different settings give
different run ids, so v1 and v2 results never mix.

**Editing configs.** Adding grid values or extra blocks to an existing config is safe: finished
runs keep their run ids and are skipped. Changing a value that enters the run id (any `hpt.train`
option) creates new runs instead of reusing the old ones.

## Configs by study

Run counts are the number of distinct runs the config expands to (extra seeds added later with
`sweeps/make_extra_seeds.py` are not included). Text in quotes paraphrases the config's
`_comment` where it has one.

### Original study, v1 settings (Adam eps 1e-8, legacy muP readout)

| config | content | runs |
|---|---|---|
| `phase0_pilot` | FP32, SP / SP-sqrtD / muP / u-muP, D in {64, 1024}, coarse LR grid (octave steps), seed 0 | 136 |
| `phase1_fp32` | Q2 in FP32: 4 arms, D = 32..2048, 21 LRs, 3 seeds | 1764 |
| `phase2_pilot` | fixed8/4 x latent/auto, SP / muP / u-muP, D in {64, 1024}, coarse | 408 |
| `phase2_fixed` | Q2 at fixed precision: fixed8/4 x latent/auto, D = 32..2048, 21 LRs, 2 seeds | 3528 |
| `phase3_precision` | Q1: fixed6/2, ternary, binary x latent/auto, D in {64, 512}, 2 seeds | 2016 |
| `phase4_extreme` | ternary/binary x latent/auto across width, D = 4..2048 (64/512 are in phase3) | 5220 |
| `phase5_small_width` | finite-width effects: D in {4, 8, 16}, FP32 (5 seeds) and fixed8/4 (3 seeds), 25 LRs | 4200 |
| `phase6_umup_fanout` | u-muP with the paper's input-LR rule (`umup_input_lr: fan_out`), FP32 + fixed8/4, D = 4..2048 | 2750 |
| `phase7_depth` | residual MLP, D = 128, L = 1..32 blocks; SP, muP, muP / u-muP + depth-muP; FP32 + fixed4 | 2040 |

### v2 settings (corrected muP readout, Adam eps 1e-14)

| config | content | runs |
|---|---|---|
| `v2_phase1_fp32` | as phase1 + phase5 FP32: 4 arms, D = 32..2048 (21 LRs, 3 seeds) and D = 4..16 (25 LRs, 5 seeds) | 3264 |
| `v2_phase2_fixed` | as phase2 + phase5 quantised: fixed8/4 x latent/auto, D = 4..2048 | 6228 |
| `v2_phase3_precision` | as phase3 | 2016 |
| `v2_phase4_extreme` | as phase4 | 5220 |
| `v2_phase6_umup_fanout` | as phase6 | 2750 |
| `v2_phase7_depth` | as phase7 | 2040 |
| `v2_ablation_fp32` | muP FP32 with one v2 correction at a time (readout fix only, eps fix only), D = 4..2048 | 1632 |
| `v2_latent_repick` | fixed8/4 latent with the format re-picked per width from trained FP32 models (`range_mode: calib`, rules mse / max; needs `calib/v2`, see `sweeps/make_calib.py`) | 3528 |
| `v2_swap` | mechanism study: abc-symmetric twins `mup_u` (muP stored at unit scale) and `umup_m` (u-muP stored like muP), FP32 + fixed8/4 | 3234 |
| `v2_pilot_prereq` | mechanism study pilot: muP / u-muP with RMS norm, no bias, weight decay in {0, 2^-15, 2^-13, 2^-11}, D in {64, 512} | 208 |
| `v2_prereq` | mechanism study: muP / u-muP with the u-muP paper's prerequisites (RMS norm, no biases), FP32 + fixed8/4 x latent/auto, plus fixed4 latent with weight decay 2^-13 | 4550 |

### Side project: standard initialisations, BitNet, HGQ

| config | content | runs |
|---|---|---|
| `std_fp32` | "framework-default init arms (Keras lecun / Keras-HGQ glorot / PyTorch default), global LR, hpt protocol; same grid as v2_phase1_fp32" | 1323 |
| `std_benchproto` | "benchmark protocol (fastml_large_benchmark 20-epoch profile): 64-32-32 scaled by width/64, Adam constant LR, framework Adam eps, q/g vs W/Z/top"; FP32 and fixed7 | 2268 |
| `hgqbit_pilot` | "timing pilot for the side project (BitNet, legacy HGQ, benchmark protocol)" and check that condor jobs run the worktree's code | 22 |
| `hgqbit_bitnet` | "BitNet binary / 1.58-bit (TF port of the benchmark's BitLinear, Q1.7 beta) under std_torch / SP / muP / u-muP"; seeds 0-2 | 3600 |
| `hgqbit_hgq` | "legacy HGQ 0.2.6 under std_glorot / SP / muP / u-muP"; beta in {3e-7, 3e-6, 3e-5} and 3e-6 x (64/D)^2 | 4032 |

### Follow-up studies

| config | study | content | runs |
|---|---|---|---|
| `auto_lrexp` | 1a | "muP with hidden-layer LR multiplier (d_base/fan_in)^gamma, gamma in {0.5, 0.75}, for weight quantisers whose scale follows \|W\| (QKeras auto_po2, BitNet absmean)" | 2016 |
| `auto_scale` | 1b | "auto-scale variants at 4 bits: auto_float, auto_tensor, auto_epoch"; SP and muP | 1512 |
| `bitnet_ablate` | BitNet | "why do SP/std BitNet transfer better than muP?" Ablations: no input quantiser (`_noact`), beta frozen at init (`_frozen`), float beta (`_float`), muP hidden LR exponent gamma in {0, 0.25} | 2430 |
| `grad_scaling` | 3 | "gradient / update / quantiser-scale / activation sizes vs width (`--diag`)", each arm at a fixed eta0 = its eta*(D=64); 2 seeds | 284 |
| `wd_pilot` | 4 | "timing pilot: residual MLP, muP + depth-muP" (calibrates `est_cost` for resmlp) | 12 |
| `wd_grid` | 4 | "joint width x depth: residual MLP, D 32..1024 x L 1..32 blocks; SP, muP, muP + depth-muP; FP32 and fixed4 latent"; does eta* tuned at (D=64, L=2) transfer to (D=1024, L=32)? | 2376 |

Sweeps that are not defined by a config file are generated by scripts in `sweeps/`:
`transfer_eval` / `v2_transfer_eval` (`make_transfer_eval.py`), `scale_stats` (`make_scale_stats.py`),
`v2_calib` (`make_calib.py`), the hls4ml sweeps of study 6 (`make_hls.py`, `make_hls_eval.py`) and
extra seeds near the optimum (`make_extra_seeds.py`, written into the existing sweep).
