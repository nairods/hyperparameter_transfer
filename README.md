# Hyperparameter transfer across width and numerical precision

**Does the optimal learning rate (LR) found on a small network carry over to wider networks and to
quantised (QAT) versions of the same network?** This repo compares the standard parametrisation (SP)
with μP and u-μP on the hls4ml jet-tagging dataset. Networks run in full precision (FP32) and with QKeras
quantisation-aware training (fixed-point 8/6/4/2 bit, ternary, binary). The optimiser is Adam throughout.

- **Q1, transfer across precision:** tune the LR in FP32, then train the QAT version. Does the optimum stay put?
- **Q2, transfer across width:** tune a small (quantised) network, then scale the width up. Do the
  μP / u-μP scaling rules still hold under (extreme) quantisation?
- **Finite-width effects:** μP guarantees transfer only in the infinite-width limit. Below which width
  does it break down?

Motivation: hyperparameter optimisation is expensive, especially when scanning many architectures and
quantisation schemes, e.g. for FPGA deployment with hls4ml. If the LR transfers, it can be tuned once on
a small FP32 proxy.

### Key findings
These hold for both the original (v1) and the corrected (v2) settings; see the v2 section below.
- **μP transfers the LR across width, also when quantised.**
  - η0* is flat in width in FP32, at 8 and 4 bits, in both quantiser scale modes.
  - Tuning at D=32 and training at D=2048 is within 0.05% test accuracy of re-tuning at every width (v2: ≤ 0.04%), and wider is always better.
  - Ternary/binary: roughly flat above D ≈ 64. With binary weights on the frozen grid, η0* drifts by about 1 octave between D=16–128 and D ≥ 256.
- **Transfer across precision (FP32 → QAT) works for μP down to 4 bits, ternary and binary**, within about 0.5–1.4× of the FP32 η0*, which is roughly the noise level. It fails for W2A2 (`fixed2`).
  - The main effect of quantisation is that the divergence edge moves about one octave lower, so a safety factor of about 0.7× on the FP32 LR is advisable.
- **SP does not transfer** (η0* ∝ D^−0.4 in FP32, D^−0.5…−0.8 quantised). Reusing a small-width LR costs up to 0.9% (v1) / 1.4% (v2) test accuracy at D=2048 when quantised.
- **u-μP transfers in FP32 but not under fixed-point quantisation.**
  - Its η0* rises with width (up to D^+0.5), and its optimum moves down with fewer bits.
  - Its unit scale is lost during training: there are no normalisation layers and no weight decay to hold it, and the input-layer weights and biases get a large LR.
  - The u-μP paper's input-LR rule halves the drift in FP32 but makes width transfer worse.
  - **This is not an implementation error** (see "Why μP beats u-μP under quantisation here"). μP stored at unit scale is exactly equivalent to μP, and it is the best variant on the 4-bit frozen grid.
  - **The cause is u-μP's per-layer constants:** its input layer and biases get 5.6× and 22× μP's effective LR.
  - **Normalisation fixes the activations but inflates the weights**, which saturates a frozen fixed-point grid.
- **Finite width:** μP transfers down to D = 4 in FP32 and at 8 bits. At 4 bits and ternary/binary, targets below D ≈ 32–256 deviate.
- **Depth needs depth-μP:** with branch multiplier and block LR × √(L_base/L), η0* is stable for 1–32 residual blocks. Without it, deep networks degrade and have no stable optimum.
- **Practical recipe for hls4ml/QKeras models:**
  - use μP;
  - tune the LR once on a small FP32 proxy (D ≈ 32–64);
  - use about 0.7× that value for ≤ 4-bit;
  - re-tune for 2-bit and for very narrow targets;
  - add depth-μP scaling for deep residual models.

### v2: corrected μP readout and Adam ε
After review, two settings were corrected. All core studies were rerun with them (sweeps `v2_*`); the earlier results are kept as **v1**.
1. **μP readout initialisation.**
   - v1 used stored std 1/√D together with the readout multiplier d_base/D. The effective readout weights then scale as D^(−3/2), while μP prescribes 1/D.
   - v2 uses std 1/√d_base, constant in width, so the effective weights scale ∝ 1/D. This is still identical to SP at D = d_base, and the frozen quantisation grid is unchanged.
   - `--mup-readout legacy` reproduces v1.
2. **Adam ε:** 1e-8 → **1e-14**, which is negligible. μP/u-μP gradients reach 1e-4…1e-6 at D=2048.

**Effect: none on the conclusions for D ≥ 16; a gain at tiny widths.**

**Slope of log₂ η0* vs log₂ D (D = 32…2048), v1 → v2** (`plots/v2_comparison/`):

| | SP | μP | u-μP |
|---|---|---|---|
| FP32 | −0.41 → −0.41 | −0.07 → −0.06 | 0.00 → −0.01 |
| fixed8, frozen grid | −0.62 → −0.64 | −0.01 → 0.00 | +0.11 → +0.12 |
| fixed8, auto | −0.61 → −0.60 | −0.04 → −0.04 | 0.00 → −0.03 |
| fixed4, frozen grid | −0.78 → −0.80 | −0.04 → −0.01 | +0.25 → +0.26 |
| fixed4, auto | −0.54 → −0.59 | +0.11 → +0.12 | +0.33 → +0.33 |

![](plots/v2_comparison/eta_star_v1_vs_v2.png)

**FP32 μP ablation** (`v2_ablation_fp32`, `plots/v2_comparison/ablation_mup_fp32.png`) changes one correction at a time:

| | v1 | readout fix only | ε fix only | v2 (both) |
|---|---|---|---|---|
| η0* deviation from η0*(∞), D=32 | +0.47 oct | +0.36 | +0.24 | +0.42 |
| best val loss, D=2048 | 0.6257 | 0.6258 | 0.6259 | 0.6259 |
| best val loss, D=4 | 0.788 | 0.754 | 0.785 | 0.762 |
| penalty of η0*(D=32) at D=4 | 0.058 | 0.022 | 0.027 | 0.019 |

- **For D ≥ 16 all four variants transfer equally well:** the penalty of using η0*(D=32) is ≤ 0.0007, apart from one 0.003 point (readout fix only, D=8).
- **The readout fix improves the tiniest networks** (D = 4–8).
- **ε has no measurable effect on its own.**
- **Coordinate check** (`plots/coord_check_v2/`): μP's output layer is now flat in width from step 2 on. The remaining step-1 decline is smaller than in v1 (about 3.5× vs 6.5× from D=4 to 2048).
- **SP's FP32 results are unchanged** (its readout is unaffected), which confirms that the ε change alone does not shift results.

**v2 headline results:**
- **Test accuracy at D=2048** (`plots/v2_transfer_eval/`), η0* transferred from D=32 / each width's own η0*:

  | | SP | μP | u-μP |
  |---|---|---|---|
  | FP32 | 77.19 / 77.34 | **77.37 / 77.38** | 77.30 / 77.31 |
  | fixed8, frozen grid | 76.49 / 77.33 | **77.38 / 77.37** | 77.09 / 77.10 |
  | fixed8, auto | 75.94 / 77.29 | **77.37 / 77.40** | 77.27 / 77.25 |
  | fixed4, frozen grid | 76.64 / 77.07 | **77.28 / 77.24** | 76.90 / 77.05 |
  | fixed4, auto | 76.51 / 77.16 | **77.24 / 77.26** | 77.09 / 77.15 |

- **Epochs to reach 76.9% validation accuracy at D=2048** (η0* from D=32):
  - μP: 4.5–7;
  - u-μP: 6–10.5;
  - SP: 9 in FP32, and never within 15 epochs when quantised.
- **Breakdown widths D_c (D_η)** (`plots/v2_finite_width/`):

  | | SP | μP | u-μP |
  |---|---|---|---|
  | FP32 | 128 (256) | **4 (4)** | 4 (4) |
  | fixed8, frozen grid | 512 (512) | **16 (4)** | 32 (32) |
  | fixed8, auto | 256 (512) | **8 (4)** | 16 (16) |
  | fixed4, frozen grid | 1024 (512) | **64 (32)** | 32 (32) |
  | fixed4, auto | 1024 (> 2048) | **128 (16)** | 128 (128) |

  Between v1 and v2 these move by factors 2–4 in both directions, which is consistent with seed noise.
- **Other v2 plots:** `plots/v2_phase1_fp32/` (FP32 transfer curves) and `plots/v2_phase2_fixed/` (η0* and transition rates vs width at 8/4 bits).

**The remaining studies were also rerun with v2 settings** (`v2_phase3_precision`, `v2_phase4_extreme`, `v2_phase6_umup_fanout`, `v2_phase7_depth`, `v2_scale_stats`). All reproduce their v1 conclusions:
- **Precision transfer** (`plots/v2_phase3_precision/`):
  - μP's FP32 η0* carries over to fixed8/6/4, ternary and binary: within 0.84–1.28× at D=512, and 0.6–1.5× at D=64.
  - u-μP's optimum drops with fewer bits (D=64, auto scale: 0.80 → 0.41 → 0.18 for 8 → 6 → 4 bits).
  - fixed2 (W2A2) fails for all parametrisations.
- **Ternary/binary across width** (`plots/v2_phase4_extreme/`). Slopes of η0* over D = 4…2048:
  - μP −0.03…+0.40 (v1: +0.05…+0.51);
  - u-μP +0.28…+0.58 (v1: +0.25…+0.53);
  - SP −0.12…−0.50.
- **u-μP input rule η/√fan_out** (`plots/v2_umup_fanout/`):
  - width transfer is still worse (η0* slopes +0.35…+0.48);
  - in FP32 it still only halves u-μP's scale drift (hidden RMS 5–15 vs 13–19; μP 3–4.5).
- **Depth** (`plots/v2_depth/`). Cost of reusing η0*(L=2) at L=32 blocks:
  - with depth-μP: ≤ 0.0012 (FP32) and ≤ 0.0013 (4-bit μP);
  - without depth scaling: 0.047 (μP) and 0.056 (SP) in FP32, 0.073 (μP) at 4 bits.
- **Breakdown widths for ternary/binary** (`plots/v2_finite_width/`): D_c is about 16–256 for μP and u-μP, and ≥ 256 for SP. This agrees with v1 within the factor-2–4 noise.

The detailed sections under **Results** below show the v1 runs. They are reproduced by the v2 runs within noise for D ≥ 16.

### Why μP beats u-μP under quantisation here (mechanism study)
`analysis/umup_mechanism.py`, `plots/umup_mechanism/`. Sweeps: `v2_swap`, `v2_pilot_prereq`, `v2_prereq`.

**1. Our u-μP matches the paper** (Blake et al. 2024, Table 2):

| | paper | ours |
|---|---|---|
| hidden | mult 1/√fan_in, std 1, LR η/√fan_in | same |
| output | mult 1/fan_in, std 1, LR η | same |
| input | embedding lookup: mult 1, LR η/√fan_out | dense layer: unit-scaling mult 1/√16, LR η (paper rule: `--umup-input-lr fan_out`) |
| nonlinearity | unit-scaled | ReLU's √2 gain folded into the next multiplier |
| backward scaling, unit-scaled loss | yes | no (they only rescale gradients; Adam is invariant to that) |
| biases / norm layers / weight decay | none / non-trainable norms / independent AdamW (stated prerequisites) | biases / none / none (as in hls4ml models) |

**2. The change of reference is exact in our code.** Two twin arms are built with the abc-symmetry (A←Aθ, B←B/θ, C←C/θ per tensor):
- `mup_u`: μP training stored at unit scale;
- `umup_m`: u-μP training stored like μP.

They track `mup` / `umup` to float rounding (~1e-6 after one step; later divergence grows exactly like a 1e-7 perturbation of the same model). In the FP32 sweeps they give the same best loss (0.6259 vs 0.6257; 0.6289 vs 0.6288).

**3. But u-μP ≠ μP: it fixes the O(1) constants differently.** Both have the same width exponents, so both transfer in FP32. At their own FP32 optima (η0* ratio ≈ 22), u-μP's per-step updates relative to μP's are:

| layer | input | hidden | output | biases |
|---|---|---|---|---|
| u-μP / μP | **5.6×** | 0.49× | 0.35× | **22×** |

**4. Storage vs constants decomposition** (D=2048; quant penalty = best loss quantised − best loss FP32):

| | μP | μP stored at unit scale (`mup_u`) | u-μP constants, μP storage (`umup_m`) | u-μP |
|---|---|---|---|---|
| quant penalty, fixed8 frozen grid | 0.0006 | 0.0009 | 0.0066 | 0.0069 |
| quant penalty, fixed4 frozen grid | 0.0049 | **0.0040** | 0.0084 | 0.0090 |
| best loss, fixed4 frozen grid | 0.6308 | **0.6298** | 0.6374 | 0.6377 |
| max \|bias\| at η* (fixed4 latent) | 1.3 | 1.3 | 40 | 41 |
| activations clipped (fixed4 latent) | 2.8% | 2.9% | 15.7% | 15.8% |

- **The constants cause u-μP's deficit:** the input-layer and bias LRs are 5.6× and 22× μP's. Biases drift to ±25–55, activations to RMS 5–18, and about 15% of activations are clipped.
- **The unit-scale storage itself is neutral to slightly helpful.** With μP's constants, unit storage is the best variant on the 4-bit frozen grid. The original intuition holds, but the effect is small.
- **Under `auto` the storage makes no difference** (the grid follows the weights).
- **Correction to the intuition:** u-μP standardises weights, not updates. In any μP-family parametrisation a hidden weight's relative update must shrink as 1/√D.

**5. The paper's prerequisites** (non-trainable RMS norm on every hidden pre-activation, no biases, optional independent weight decay):
- **Activations are fixed:** pre-activation RMS is exactly 1 and nothing is clipped. In FP32 and with the `auto` scale, u-μP+norm is then as good as μP (fixed4 auto quant penalty 0.0035 vs μP 0.0046).
- **Weights are not fixed:** normalisation makes the forward pass blind to the weight scale, so u-μP's large Adam steps on unit-scale weights inflate the stored weights. Max weight RMS at η* reaches 20 (FP32), 31–35 (auto) and **270–460 (frozen grid)**.
- **A frozen fixed-point grid saturates:** u-μP+norm collapses on the frozen grid (best loss 0.674 at fixed4, 0.662 at fixed8). Weight decay λ = 2⁻¹³ does not prevent it.
- **μP+norm keeps weight RMS < 1.4** and is fine everywhere. It is slightly worse than μP with biases (FP32 0.6267 vs 0.6259).

**Bottom line:**
- **Not an implementation error.** μP and u-μP are the same up to per-layer O(1) constants.
- **Those constants decide fixed-point robustness.** u-μP's unit constants give the width-independent parameters (input layer, biases) large steps.
- **The paper's FP8 success relies on what our setting lacks:** normalisation, weight decay, no biases, and a *floating-point* format that tolerates scale drift.
- **For fixed point,** μP (or μP stored at unit scale) is the robust choice.

### Re-picking the fixed-point format per width (`v2_latent_repick`)
`analysis/latent_repick.py`, `plots/v2_latent_repick/`. Calibration models: `sweeps/make_calib.py` → `calib/v2/`.

The `latent` results above freeze each layer's format at the D=64 choice for every width, as a stress test. A practitioner would instead pick the format per model. This study does that:
- **Calibration:** train the FP32 model at each width (at its η0*) and save its weights.
- **Re-pick:** choose each layer's weight format (integer bits = log₂ s) from those trained weights, with one of two rules:
  - **MSE:** the power of two that minimises rounding + clipping error;
  - **no overflow:** the smallest power of two covering max |w|, as in hls4ml profiling.
- **QAT:** run it with that fixed format, `--range-mode calib --calib-width -1 --calib-what weights`. Activation and bias ranges are unchanged.
- **Grid:** SP/μP/u-μP, fixed8/4, D = 32…2048, 21 LRs, 2 seeds; 3,528 runs.

Best val loss at D=2048 (frozen / re-picked MSE / re-picked no-overflow / auto):

| | frozen at D=64 | re-picked (MSE) | re-picked (no overflow) | auto |
|---|---|---|---|---|
| SP, fixed4 | 0.6371 | **0.6342** | 0.6696 | 0.6349 |
| μP, fixed4 | 0.6308 | 0.6302 | 0.6331 | 0.6305 |
| u-μP, fixed4 | 0.6377 | 0.6344 | 1.609 (no learning) | **0.6328** |
| u-μP, fixed8 | 0.6357 | **0.6293** | 0.6297 | 0.6290 |

- **Re-picking (MSE) removes most of the frozen-format deficits:**
  - **u-μP at 8 bits:** it covers u-μP's drifted weights. The quant penalty goes 0.0069 → 0.0005 (as good as `auto`), and the η0* slope goes +0.12 → −0.03.
  - **SP at 4 bits:** width transfer improves (penalty of η0*(D=32) at D=2048: 0.013 → 0.003).
- **μP barely changes:** its frozen format was already fine. At small widths the frozen, init-based format is even slightly better (D=64 fixed4: 0.6552 frozen vs 0.6601 re-picked).
- **"No overflow" is a poor rule at 4 bits:** covering the single largest weight wastes the few bits on outliers.
  - For u-μP the trained input weights reach |w| ≈ 44, so the rule picks a range of ±64 with a step of 8. Freshly initialised weights (std 1) all round to 0 and the network never starts learning.
- **Chosen formats** (`chosen_formats.png`):
  - μP hidden layers need 3–4 fewer integer bits at D=2048 than at D=64 (their weights shrink ∝ 1/√D).
  - u-μP keeps nearly the same hidden format at all widths, but its input and output layers need 4–7 integer bits because of drift.
- **Caveat:** the format is chosen from the *trained* FP32 weights, but QAT starts from a *fresh random initialisation*. A warm start from the FP32 weights, the usual practice, would match format and weights. That would likely help the no-overflow rule and the MSE rule at small widths; it is not tested here.

---

## Contents
1. [Setup](#setup)
2. [Method](#method)
3. [Running](#running)
4. [Results](#results)
5. [Baseline: published performance on this dataset](#baseline-published-performance-on-this-dataset)
6. [Caveats](#caveats)
7. [Repository layout](#repository-layout)
8. [References](#references)

---

The maths behind every parametrisation and quantisation strategy used here (with predicted vs measured η* slopes) is in [`docs/derivations.md`](docs/derivations.md).

## Setup

```bash
conda env create -f environment.yml      # python 3.10, TF 2.14, QKeras 0.9.0 (CPU is enough)
conda activate hpt
python -m hpt.data                        # downloads OpenML 42468 -> data/jets_hlf.npz
pytest tests                              # unit tests (parametrisation rules, quantisers, LR groups, AUC)
python -m hpt.train --arm mup --width 256 --eta0 0.008 --precision fixed4 --sweep debug
```

**Data.** [hls4ml_lhc_jets_hlf](https://www.openml.org/search?type=data&id=42468) (OpenML 42468):
- 830k jets, 16 high-level jet-substructure features, 5 classes (gluon, light quark, top, W, Z).
- Stratified 70/10/20 train/val/test split (seed 42); features standardised on the train split.
- LR selection uses the validation set; the test set is only used for the final performance plots.

---

## Method

### Architecture
```
16 inputs -> [D] -> [D] -> [D] -> 5 logits      (ReLU, softmax cross-entropy, no BN/dropout)
```
- All three hidden layers share the same width D. The depth is fixed; only D is scaled.
- Widths range over D = 4 … 2048, i.e. 2.8k (D=32) to 8.4M (D=2048) parameters.
- Base width d_base = 64, the hls4ml reference width. At D = 64, SP, SP-√D and μP are the identical network.

### Parametrisations (`hpt/parametrization.py`)
Each layer computes `y = multiplier · (x @ Q(W)) + b`, with `W ~ N(0, std²)` and Adam LR = `η0 · lr_mult`:

| arm | input (16→D) | hidden (D→D) | output (D→5) |
|---|---|---|---|
| `sp` (standard) | std 1/√16, LR η0 | std √2/√D, LR η0 | std 1/√D, LR η0 |
| `sp_sqrtD` | as SP, all LRs × √(d_base/D) | | |
| `mup` (μP, Tensor Programs V) | as SP | std √2/√D, **LR η0·d_base/D** | std 1/√d_base (v1: 1/√D), **mult d_base/D**, LR η0 |
| `umup` (u-μP, Blake et al.) | std 1, mult 1/√16, LR η0 | std 1, **mult √2/√D, LR η0/√D** | std 1, **mult 1/D**, LR η0 |

- Biases are zero-initialised with LR η0 (× √(d_base/D) in `sp_sqrtD`).
- `sp_sqrtD` tests the simple hypothesis η ∝ 1/√D.
- Ablation flags: `--readout-zero-init`, and `--umup-input-lr fan_out` (the u-μP paper's input rule).

### Quantisation (`hpt/quant.py`, QKeras)
Weights are quantised as `W_q = s · Q(W/s)`, where `Q` is a unit-format QKeras quantiser (`quantized_bits(b,0)`, `ternary`, `binary`) with straight-through gradients.
- **`--scale-mode latent`** ("frozen grid"): s is a power of two, chosen once and kept for all widths and all of training. It is the value that is MSE-optimal for that layer's initial weights at the base width D=64.
  - **What it models:** one fixed `ap_fixed<b,i>` format per layer, decided in advance. This is what writing `quantized_bits(b, i)` and deploying with hls4ml gives.
  - **Purpose:** the hardware view. Does the LR still transfer when the number format cannot adapt?
  - **Effect on each parametrisation:** under SP/μP the stored weights shrink like 1/√D, so the grid becomes relatively coarse at large D. Under u-μP the weights stay at unit scale and the grid fits, but its per-step updates shrink relative to the grid step.
- **`--scale-mode auto`**: QKeras `alpha="auto_po2"` (fixed point) or `alpha="auto"` (ternary/binary). A power-of-two scale is recomputed for every output neuron at every step, from the current weights.
  - **Deployment:** after training the scales are frozen and become per-neuron bit shifts.
  - **Purpose:** standard QKeras practice, and approximately scale-invariant. It removes the grid-mismatch effect, leaving the parametrisation's own behaviour.
- **Where each mode is used:** every quantised setting (fixed8/6/4/2, ternary, binary) is run in both modes, which separates parametrisation effects from grid effects.
  - Only the *weight* grid differs between the two modes; activations and biases use fixed ranges in both.
  - For ternary/binary, the 8-bit input/output layers use the same mode.
- **Activations:** `quantized_relu(b)` with a fixed power-of-two range.
- **Biases:** at least 8 bits.
- **`ternary`/`binary` precisions:** only the hidden layers are ternary/binary. The input/output layers and activations are 8-bit. `fixed2` means 2-bit weights *and* 2-bit activations.
- **`--range-mode calib`** takes ranges from a trained FP32 model (ablation). It is worse at 4 bits.

### Training protocol
- Adam (β = 0.9/0.999, ε = 1e-14; v1 runs used 1e-8), batch 1024, 15 epochs (8505 steps).
- Schedule: 5% linear warm-up, then cosine decay to 10%.
- No weight decay and no early stopping. All widths use identical conditions.
- One Adam instance per LR group.

### Measurements
- Final validation cross-entropy is the primary metric. It is more sensitive than accuracy, which saturates around 77%.
- Optimal LR η0*: a parabola is fitted in log₂ η0 through the 5 grid points around the minimum of the seed-averaged loss. Its uncertainty is estimated by bootstrapping over seeds.
- Transition rate: the fraction of quantised weights that change level per step (Lee et al., ICCV'25).
- Test accuracy and macro one-vs-rest ROC AUC.
- Coordinate checks of the forward and backward pass.

---

## Running

### Single run / local
```bash
python -m hpt.train --arm umup --width 512 --precision fixed4 --scale-mode latent --eta0 0.2 \
    --seed 0 --epochs 15 --evals-per-epoch 2 --eval-test --sweep mysweep
# -> results/mysweep/<run_id>.json   (config, curves, final metrics, AUC, transition rates)
python -m hpt.coord_check --precision fp32           # forward + backward coordinate checks
```

### Sweeps on HTCondor (lxplus)
```bash
python sweeps/make_sweep.py configs/phase1_fp32.json   # LR x width x seed grid -> sweeps/phase1_fp32.args
condor/submit.sh sweeps/phase1_fp32.args               # one job per ~5 h chunk of runs
python sweeps/make_transfer_eval.py                     # performance runs at transferred / own eta*
```
- **Re-runnable:** sweep generation skips runs whose result JSON already exists, so re-running `make_sweep` + `submit.sh` fills in failed runs.
- **Chunk size and slot class:** set with `HPT_CHUNK_H` and `HPT_FLAVOUR`.
- **Site settings:** copy `condor/site.env.example` to `condor/site.env` and set the project path, the xrootd URL and the env tarball.
- **lxplus specifics:**
  - Standard schedds refuse `/eos` paths in submit files, so `submit.sh` copies the launcher and job list to `$HPT_LOGDIR` on AFS.
  - About 100 jobs importing TensorFlow from a conda env on EOS at once fail with `EIO`. The environment is therefore packed with `conda-pack` into `env/*.tar.gz`, and each job copies it (and the dataset) to local scratch with `xrdcp`.

  To build the tarball:
  ```bash
  pip install --target /tmp/cpack conda-pack
  PYTHONPATH=/tmp/cpack python -c "import sys; from conda_pack.cli import main; \
    sys.argv=['conda-pack','-n','hpt','-o','env/hpt-env.tar.gz']; main()"
  ```
- **Timing on 4-core slots, 15 epochs:** D=64 ≈ 1 min, D=1024 ≈ 15 min, D=2048 ≈ 1 h; quantised runs are about 1.3× slower.

### Analysis
```bash
python -m analysis.analyze phase1_fp32          # transfer curves, eta* vs width, transfer degradation
python -m analysis.phase2_summary               # Q2 summary: eta* vs width per precision, transition rates
python -m analysis.precision                    # Q1: FP32 -> QAT at D = 64, 512
python -m analysis.transfer_eval                # test acc / AUC vs width, time-to-threshold
python -m analysis.finite_width                 # finite-width breakdown, source->target heatmaps
python -m analysis.umup_fanout                  # u-muP input-LR rule: loss, quantisation penalty, scale drift
python -m analysis.depth                        # depth transfer (residual MLP, depth-muP)
python -m analysis.compare_versions             # v1 vs v2 (corrected muP readout, Adam eps) + FP32 muP ablation
python -m analysis.phase2_summary --sweep phase3_precision,phase4_extreme,phase5_small_width \
    --precisions ternary,binary --fp32 phase1_fp32,phase5_small_width --name phase4_extreme
```
Per-sweep summary tables are in `results/<sweep>.csv` (one row per run); the raw JSONs are not in git.

| sweep | content | runs |
|---|---|---|
| `phase0_pilot` | FP32, 4 arms, D ∈ {64, 1024}, coarse LR grid | 136 |
| `phase1_fp32` | FP32, 4 arms, D = 32…2048, 21 LRs (2^0.5 steps), 3 seeds | 1764 |
| `phase2_pilot` | fixed8/4 × latent/auto, SP/μP/u-μP, D ∈ {64, 1024}, coarse | 408 |
| `phase2_fixed` | fixed8/4 × latent/auto, SP/μP/u-μP, D = 32…2048, 21 LRs, 2 seeds | 3528 |
| `phase3_precision` | fixed6/2, ternary, binary × latent/auto, D ∈ {64, 512}, 2 seeds | 2016 |
| `phase5_small_width` | D ∈ {4, 8, 16}, FP32 (5 seeds) and fixed8/4 (3 seeds), 25 LRs | 4200 |
| `transfer_eval` | η* tuned at D=32 vs own η*, D = 4…2048, test acc/AUC, half-epoch checkpoints | 912 |
| `phase4_extreme` | ternary/binary × latent/auto, SP/μP/u-μP, D = 4…2048 (64/512 in phase3), 2–3 seeds | 5220 |
| `phase6_umup_fanout` | u-μP with input LR η/√fan_out, FP32 (3 seeds) + fixed8/4 × latent/auto (2 seeds), D = 4…2048 | 2750 |
| `phase7_depth` | residual MLP, D=128, L = 1…32 blocks; SP, μP, μP + depth-μP, u-μP + depth-μP; FP32 + fixed4 | 2040 |
| `scale_stats` | μP / u-μP at their η* (D = 16…1024), logging end-of-training scale statistics | 32 |
| extra seeds | 2 more seeds within ±2 octaves of each η* for phase2 (+1506), phase3 (+860), phase5 quantised (+644) | 3010 |
| `v2_phase1_fp32` | **v2 settings.** FP32, 4 arms. D = 32…2048: 21 LRs, 3 seeds. D = 4, 8, 16: 25 LRs, 5 seeds | 3264 |
| `v2_phase2_fixed` | **v2.** fixed8/4 × latent/auto, SP/μP/u-μP, D = 4…2048, 2–3 seeds, +2 seeds near each η* | 8059 |
| `v2_ablation_fp32` | **v2.** μP FP32, one correction at a time (readout fix only, ε fix only), D = 4…2048 | 1632 |
| `v2_transfer_eval` | **v2.** η* tuned at D=32 vs own η*, D = 4…2048, test acc/AUC, half-epoch checkpoints | 912 |

---

## Results
*Detailed results with the **v1** settings. See "v2: corrected μP readout and Adam ε" above for the corrected runs, which reproduce these for D ≥ 16.*

### Coordinate checks (forward and backward pass)
These record per-layer RMS quantities during the first 10 Adam steps against width, at a fixed η0 (`plots/coord_check/`). A parametrisation that transfers should give curves that are **flat in D**.

| | |
|---|---|
| ![](plots/coord_check/fwd_dz_fp32.png) | ![](plots/coord_check/own_dz_fp32.png) |
| Forward: change of pre-activations since init. | Backward: change of each layer's output caused by its **own** weight update; the dashed line is the theory (SP ∝ D, μP/u-μP flat). |

- **SP:** hidden-layer and logit updates grow ∝ D, which is why its optimal LR drifts down with width.
- **SP-√D:** halves the slopes but over-corrects the input layer.
- **μP and u-μP:** flat.
- **4-bit frozen grid (`*_fixed4_latent.png`):** u-μP hidden-layer updates fall off at large D. Its weight step shrinks as η0/√D while the grid step is fixed, so fewer weights change level.
- **Backward pass:**
  - The effective weight update (`upd_rms_*`) is flat in D for SP, but ∝ 1/D for μP and u-μP hidden layers, as their LR rules intend. This also holds at 4 bits.
  - Gradients and the backward signal ∂L/∂z (`grad_rms_*`, `bwd_signal_*`) shrink with width under μP and u-μP. Adam normalises this away, and the gradients stay far above Adam's ε even at D=2048.
- **Finite-width signs at D ≤ 16:** μP's curves bend away from flat, and u-μP at D=8 with η0=1 kills the network (gradients exactly 0 by step 5).
- **Files:** each quantity is plotted for `fp32`, `fixed8_latent`, `fixed4_latent` and `fixed4_auto`, at D = 4…2048.

### Q2 in FP32: width transfer (Phase 1)
![](plots/phase1_fp32/curves_final_val_loss_all.png)

Each panel is a parametrisation and each curve a width (light = narrow, dark = wide). The dotted lines mark the fitted optimum. Transfer means the valleys line up.

![](plots/phase1_fp32/eta_star_vs_width_all.png)

| | slope of log₂ η0* vs log₂ D | best val loss at D=2048 |
|---|---|---|
| SP | −0.41 | 0.6279 |
| SP-√D | +0.02 (drifts up at D ≥ 1024) | 0.6279 |
| μP | −0.07 | **0.6257** |
| u-μP | 0.00 | 0.6289 |

- **SP's optimum drifts** roughly as 1/√D, and its divergence edge moves to smaller LR.
- **μP and u-μP transfer.** Under μP, "wider is better" at every LR. SP and SP-√D stop improving beyond D ≈ 256.
- **The basins are flat:** the loss penalty for a mistuned LR is small (≤ 0.002) on this dataset.

### Q2 at fixed precision (Phase 2)
![](plots/phase2_fixed/summary_eta_star_vs_width.png)

| slope of η0* vs D | SP | μP | u-μP |
|---|---|---|---|
| FP32 | −0.41 | −0.07 | 0.00 |
| fixed8, frozen grid | −0.62 | −0.01 | +0.11 |
| fixed8, auto | −0.61 | −0.04 | 0.00 |
| fixed4, frozen grid | −0.78 | −0.04 | +0.25 |
| fixed4, auto | −0.54 | +0.11 (flat from D ≥ 128) | +0.33 |

(D = 32…2048, with 4 seeds near each optimum.)

- **μP keeps transferring at 8 and 4 bits** (e.g. `plots/phase2_fixed/curves_final_val_loss_fixed4_latent.png`).
- **SP's drift gets worse under quantisation.** Using the D=64 LR at D=2048 costs up to 0.025 in loss (fixed4, frozen grid).
- **u-μP's optimum rises with width at low precision**, roughly as D^+0.25. Small quantised u-μP networks need a smaller LR.
- **Transition rate:** the fraction of weights changing level per step falls roughly as 1/√D … 1/D for *all* parametrisations (`summary_transition_rate_vs_width.png`), including μP, which still transfers. So "keep the transition rate width-invariant" is not the right scaling rule.

### Q1: FP32 → QAT at fixed width (Phase 3)
![](plots/phase3_precision/eta_ratio_vs_precision.png)

The plot shows η0*(precision) / η0*(FP32) at D = 64 (solid) and 512 (dashed).
- **μP:** the FP32 LR transfers to fixed8/6/4, ternary and binary within about 1.5×. At D=512 using it costs ≤ 0.0002 in loss.
- **u-μP and SP (auto scale):** the optimum drops with the bit width. For u-μP at D=64 the ratio goes 0.80 → 0.45 → 0.15 for 8 → 6 → 4 bits; for SP at D=512 it goes 0.65 → 0.60 → 0.40. These need a precision-dependent correction.
- **Quantisation mainly moves the divergence edge to smaller LR, about one octave** (`curves_D512_auto.png`), rather than moving the optimum.
- **fixed2 (W2A2)** transfers for no parametrisation.

### Performance vs width with the LR tuned at D=32 (`transfer_eval`)
The η0* fitted at D=32 is used unchanged at every width D = 4…2048 (solid lines). Each width's own η0* is the reference (dashed). Each run trains for 15 epochs with 3 seeds and is evaluated on the **test set**; dotted lines mark literature baselines.

![](plots/transfer_eval/perf_test_acc.png)
![](plots/transfer_eval/perf_test_auc.png)

Test accuracy at D=2048 (transferred η*₃₂ / own η*):

| | SP | μP | u-μP |
|---|---|---|---|
| FP32 | 77.22 / 77.32 | **77.37 / 77.38** | 77.30 / 77.30 |
| fixed8, frozen grid | 76.70 / 77.29 | **77.37 / 77.37** | 77.06 / 77.12 |
| fixed8, auto | 76.93 / 77.30 | **77.35 / 77.37** | 77.23 / 77.25 |
| fixed4, frozen grid | 76.20 / 77.05 | **77.21 / 77.26** | 76.93 / 77.08 |
| fixed4, auto | 76.95 / 77.14 | **77.20 / 77.25** | 77.03 / 77.15 |

(SP-√D in FP32: 77.31 / 77.32. Macro AUC behaves the same way: μP 0.945–0.946 at every precision, SP with the transferred LR down to 0.9415 at fixed4.)

- **μP:** tuning at D=32 is as good as tuning at every width (difference ≤ 0.05%), and accuracy keeps rising with width at every precision.
- **SP:** with the transferred LR, accuracy *drops* at large width under quantisation, by 0.85% at fixed4 with the frozen grid. That is the cost of not re-tuning.
- **u-μP** loses 0.05–0.15%.
- **All parametrisations:** below D ≈ 16, accuracy falls steeply; models with D ≤ 8 are capacity-limited.

**Time to reach the literature baselines** (epochs until the validation metric first crosses the threshold, LR transferred from D=32, median over 3 seeds):

![](plots/transfer_eval/time_to_acc_0.769.png)

| epochs to 76.9% val acc, D=2048 | SP | μP | u-μP |
|---|---|---|---|
| FP32 | 8.0 | **4.5** | 6.0 |
| fixed8, frozen grid | not reached | **4.5** | 8.0 |
| fixed8, auto | 12.5 | **5.0** | 6.0 |
| fixed4, frozen grid | not reached | **7.0** | 10.5 |
| fixed4, auto | 11.5 | **5.5** | 7.5 |

- **76.0% val acc** (`time_to_acc_0.76.png`): every parametrisation reaches it within about 1.5–3 epochs for D ≥ 128. At D ≤ 16 it is reached late or not at all in 4-bit.
- **Wide μP networks reach the stretch baseline fastest.** In FP32 that's 4.5 epochs at D=2048 vs 6 epochs at D=256 and 11.5 epochs at D=32.
- **Wide SP networks get *slower* under quantisation** with the transferred LR.
- **AUC 0.940** is shown in `time_to_auc_0.94.png`.
- **The checkpoints are half-epoch.** Times are measured inside the fixed 15-epoch cosine schedule.

### Finite-width effects: where does transfer break down? (`phase5_small_width`)
LR grids at D = 4, 8, 16 extend the sweeps down to tiny networks: FP32 with 5 seeds, quantised with 3–5 seeds, ternary/binary from `phase4_extreme`. η0*(∞) is the geometric mean of η0* at D ≥ 512.

![](plots/finite_width/eta_ratio_vs_width.png)

The y-axis is log₂(η0*(D) / η0*(∞)) in octaves; the grey band is ±0.5 octave (measurement noise).

Two widths are defined per parametrisation and precision. Each is the smallest width from which every larger width passes:
- **D_c (practical breakdown width):** below D_c, using the large-width η0*(∞) costs more than max(0.002, 2 × seed standard error) in val loss.
- **D_η:** below D_η, η0* deviates from η0*(∞) by more than 0.5 octave + 2σ.

| D_c (D_η) | SP | SP-√D | μP | u-μP | u-μP, input η/√fan_out |
|---|---|---|---|---|---|
| FP32 | 128 (256) | 4 (8) | **4 (4)** | 32 (4) | 8 (8) |
| fixed8, frozen grid | 512 (512) | – | **4 (4)** | 16 (32) | 256 (512) |
| fixed8, auto | 512 (512) | – | **4 (4)** | 4 (4) | 128 (64) |
| fixed4, frozen grid | > 2048 | – | **128 (4)** | 64 (64) | 256 (64) |
| fixed4, auto | 512 (512) | – | **32 (8)** | 128 (128) | 256 (128) |
| ternary, frozen grid | 512 (> 2048) | – | **32** (> 2048) | 32 (128) | – |
| ternary, auto | 256 (256) | – | **128 (64)** | 128 (128) | – |
| binary, frozen grid | > 2048 | – | **256 (256)** | 256 (256) | – |
| binary, auto | 128 (512) | – | **64 (128)** | 128 (128) | – |

"> 2048" means even the widest pair fails the criterion. For μP ternary on the frozen grid, D_η fails only because D=2048 is 0.64 octave off; it costs < 0.002.

- **μP transfers down to D = 4 in FP32 and at 8 bits.** Here "transfers" means the large-width η0* costs < 0.002 loss.
- **There is a finite-width effect even in FP32, but it shows up as stability rather than as a moved optimum.** At D ≤ 8 the divergence edge moves to within about one octave of η0* (`plots/finite_width/curves_fp32.png`). Using η0*₃₂ at D=4 therefore costs 0.058 in loss, while η0* itself moves by less than 0.5 octave.
- **At 4 bits and below, the breakdown width rises to D ≈ 32–256.** Below that, the optimal LR moves by up to 1–3 octaves (downwards for u-μP). Finite-width and finite-precision corrections compound: a low-precision *target* must be wider than an FP32 one for transfer to hold.
- **D_c is noise-sensitive** with 2–5 seeds: adding seeds moved μP fixed4-auto from 128 to 32, and u-μP fixed8-auto from 256 to 4. Read the table as a rough scale, not as exact values.
- **SP never transfers:** its η0* drifts continuously, so the breakdown width is essentially the largest width.

![](plots/finite_width/transfer_heatmap_fixed4_latent.png)

The heatmaps (`transfer_heatmap_*.png`) show the val-loss penalty (×10⁻³) for tuning at width s and training at width t. They answer "how small can the tuning proxy be?". For 4-bit μP, any proxy with s ≥ 8 transfers to targets t ≥ 32 within 0.002, and only the tiny targets (t = 4–16) pay. Tuning u-μP on a small proxy (s = 4–32) costs 0.003–0.011 at large widths.

### Ternary and binary weights across width (`phase4_extreme`)
![](plots/phase4_extreme/summary_eta_star_vs_width.png)

Hidden layers are ternary/binary; input/output layers and activations are 8-bit. Slopes are fitted over D = 4…2048, so they are dominated by the small widths.
- **μP:** roughly flat above D ≈ 64. With the auto scale it matches the FP32 optimum from D ≈ 128 on. Binary on the frozen grid needs about 1 octave higher η0* at D=16–128 than at D ≥ 256.
- **u-μP:** η0* rises steeply up to D ≈ 256, then flattens (slope +0.25…+0.5).
- **SP:** drifts down as in FP32.

### u-μP with the paper's input-LR rule (`phase6_umup_fanout`)
Here the input layer uses LR η/√fan_out (u-μP paper) instead of a width-independent LR.

![](plots/umup_fanout/summary_eta_star_vs_width.png)

| slope of η0* vs D (D = 4…2048) | μP | u-μP | u-μP, input η/√fan_out |
|---|---|---|---|
| fixed8, frozen grid | +0.01 | +0.22 | +0.34 |
| fixed8, auto | 0.00 | +0.09 | +0.22 |
| fixed4, frozen grid | +0.11 | +0.36 | +0.36 |
| fixed4, auto | +0.15 | +0.32 | +0.31 |

- **Width transfer gets worse.** The input layer's LR now shrinks with width, so wide networks need a larger η0 (η0* drifts up even in FP32).
- **Quantisation penalty is slightly lower at large width** (`quant_penalty_vs_width.png`), with differences < 0.01 for D ≥ 64.
- **Scale drift at the optimum** (`scale_stats_vs_width.png`):

  | | hidden pre-activation RMS (FP32) | max \|bias\| (FP32) | activations clipped (fixed4) |
  |---|---|---|---|
  | μP | 3–4 | 1.4–2 | 2–5% |
  | u-μP | 14–18 | 9–28 | 11–17% |
  | u-μP, input η/√fan_out | 7–10 | 5–26 | 10–15% |

  The rule halves the drift in FP32 but not under 4-bit, where biases grow even larger. The remaining causes are the full-η0 bias LR and the absence of normalisation / weight decay, which the u-μP paper lists as prerequisites.

### Depth (`phase7_depth`)
Residual MLP at width 128: `16 → D`, then L blocks `h ← h + a·W φ(h)`, then readout from φ(h). Variants:
- **SP and μP without depth scaling** (a = 1);
- **μP and u-μP with depth-μP:** a and the block LR both × √(L_base/L), with L_base = 2.

![](plots/depth/curves_fp32.png)
![](plots/depth/best_loss_vs_depth.png)

| penalty using η0*(L=2) at L=32 | SP | μP | μP + depth-μP | u-μP + depth-μP |
|---|---|---|---|---|
| FP32 | 0.058 | 0.047 | **0.000** | 0.0002 |
| fixed4, frozen grid | 0.047 | 0.021 | 0.0006 | **0.000** |

- **Without depth scaling,** 16–32-block networks get worse (best val loss 0.629 → 0.658 in FP32), and the LR curves lose their optimum.
- **With depth-μP,** η0* is constant from 1 to 32 blocks (μP: 0.0074–0.0096 in FP32), and depth never hurts.
- **At 4 bits,** u-μP + depth-μP is the most stable variant (penalty ≤ 0.0015 at every depth).

### Side project: standard initialisations, BitNet and HGQ (`std_*`, `hgqbit_*`)
Analysis: `python -m analysis.std_hgqbit <sweep>`. Penalty = loss at width D with the LR tuned at D=64, minus the best loss at D (3 seeds unless noted).

**Standard initialisations** (no width-dependent rules: Keras' LeCun-uniform / Glorot-uniform, PyTorch's default `nn.Linear` init with a uniform bias). These are "SP" in the μP sense: the init std follows 1/√fan_in, but nothing else depends on width.
- **This repo's protocol** (`std_fp32`, 3×D MLP, 20 epochs, warmup + cosine):

  | | Glorot | PyTorch | LeCun | SP | μP | u-μP |
  |---|---|---|---|---|---|---|
  | slope of log2 η* vs log2 D | −0.76 | −0.64 | −0.53 | −0.41 | −0.06 | −0.01 |
  | penalty at D=2048 | 0.0059 | 0.0040 | 0.0015 | 0.0011 | 0.000 | 0.0004 |

  ![](plots/std_fp32/eta_star_vs_width_fp32_std_vs_sp_mup_umup.png)
- **The benchmark's own protocol** (`std_benchproto`: 64-32-32 tapered net scaled so the first layer is D, constant LR, 20 epochs, q/g vs W/Z/t): η* also falls with width (slopes −0.55 / −0.72 / −0.58 in FP32 for LeCun / PyTorch / SP; −0.44 / −0.56 / −0.49 at 7 fractional bits). At D=64, η* ≈ 3–6·10⁻³. The benchmark's fixed 10⁻³ costs 0.0006–0.0009 AUC there, and the penalty grows to about 0.0015–0.0018 in loss at D=1024.
- **Takeaway:** standard inits are not width-transferable. The optimal LR roughly halves per 2–4× width, which costs little at moderate widths and grows with width. μP / u-μP remove the drift.

**BitNet** (`hgqbit_bitnet`, TF port of the benchmark's `BitLinear` / `BitLinear158b`, Q1.7 β, 8-bit absmax inputs; widths 32–1024, 25 LRs, all optima inside the grid):

| penalty of η*(64), max over D | std PyTorch | SP | μP | u-μP |
|---|---|---|---|---|
| binary | 0.011 | 0.021 | **0.051** | 0.016 |
| ternary (1.58 bit) | 0.010 | 0.003 | 0.017 | 0.008 |
| slope of log2 η*, binary / ternary | −0.09 / −0.37 | +0.20 / −0.26 | **+0.95 / +0.78** | +0.15 / +0.43 |

- **μP's η* rises almost ∝ D** with BitNet: at D=32 it is 30× below the FP32 optimum, and at D=1024 it is close to it. This is the auto-scale drift seen with QKeras `auto_po2` scales, only stronger. The absmean β follows |W| ∝ 1/√D, so μP's 1/D hidden-layer Adam step flips fewer signs at large width. Testing a √(d_base/D) hidden LR for this is the next study (`--hidden-lr-exp`).
- SP and the PyTorch init transfer better here than μP, and u-μP is worse in absolute loss (0.719 vs 0.644 at D=1024, binary).

![](plots/hgqbit_bitnet/eta_star_vs_width_bitnet_bin.png)

**HGQ** (`hgqbit_hgq`, legacy HGQ 0.2.6 `HDense` with learned per-weight bit-widths and a BOPs penalty β·BOPs):

| penalty of η*(64), max over D | SP | μP | Glorot | u-μP | BOPs at D=32 → 1024 (μP) |
|---|---|---|---|---|---|
| β = 3·10⁻⁵ (seed 0) | 0.13 | 0.070 | 0.127 | 0.75 | collapses at D ≥ 512 |
| β = 3·10⁻⁶ (seed 0) | 0.006 | 0.012 | 0.109 | 0.033 | 10k → 5.8k |
| β = 3·10⁻⁷ | 0.004 | 0.007 | 0.002 | 0.014 | 28k → 22k |
| β·(64/D)², β₆₄ = 3·10⁻⁶ | **0.001** | 0.007 | 0.009 (D=32 only) | 0.010 | 3.2k → 72k |

- **A fixed β means a fixed hardware budget.** The penalty is per BOP, so at constant β the trained BOPs stay roughly constant as D grows (about 6k at β=3·10⁻⁶). The mean kernel bit-width falls ∝ 1/D (0.75 → 0.01), and the loss stops improving with width. At β=3·10⁻⁵, large widths collapse to the pruned state, and the LR optimum moves to the edge of the grid.
- **β·(64/D)²** (BOPs of a D×D layer grow ∝ D²) keeps the per-weight trade-off constant: bit-widths stay at 0.1–0.4, the loss improves with width (0.676 → 0.639), and the LR transfers within 0.001 (SP) to 0.01 (u-μP).
- So the LR transfers for every parametrisation once β is scaled. **β itself transfers only in the (64/D)² form.** Which form is right depends on whether you compare models at a fixed or a growing hardware budget.

### Fair comparison at a fixed budget (`analysis/fair_compare.py`)
Does a well-scaled parametrisation buy anything once tuning, hardware or training compute is held fixed? This reanalyses the existing sweeps (FP32, fixed8/4, ternary/binary, BitNet, HGQ; ~28k runs) with no new runs. Each LR is chosen on seed 0 and scored on the mean of the other seeds.

**A. Tuning budget.** Random LR search with k trials:
- either at the target width ("tune@D");
- or at D=64, transferring the choice and then training once at the target width ("tune@64").

Cost is measured in target-width runs. Each run costs the median wall time of its (precision, width) cell, so node noise cancels out.

Results at D=1024, best held-out val loss:

| precision | budget | Glorot | PyTorch | SP | μP | u-μP |
|---|---|---|---|---|---|---|
| FP32 | 2 runs / 32 runs | **0.6256** / 0.6256 | 0.6265 / 0.6265 | 0.6280 / 0.6279 | 0.6261 / 0.6261 | 0.6288 / 0.6288 |
| fixed8, frozen grid | 2 / 32 | | | 0.6282 / 0.6282 | **0.6267** / 0.6267 | 0.6363 / 0.6360 |
| fixed4, frozen grid | 2 / 32 | | | 0.6383 / 0.6383 | **0.6324** / 0.6324 | 0.6392 / 0.6387 |
| fixed4, auto scale | 2 / 32 | | | 0.6368 / 0.6368 | **0.6332** / 0.6325 | 0.6367 / 0.6343 |
| ternary, frozen grid | 2 / 32 | | | 0.6313 / 0.6298 | **0.6284** / 0.6281 | 0.6375 / 0.6375 |
| binary, frozen grid | 2 / 32 | | | 0.6360 / 0.6334 | **0.6300** / 0.6298 | 0.6410 / 0.6377 |
| BitNet binary | 2 / 32 | | **0.6514** / 0.6448 | 0.6521 / 0.6444 | 0.6804 / 0.6605 | 0.7234 / 0.7234 |
| BitNet ternary | 2 / 32 | | 0.6404 / 0.6404 | **0.6378** / 0.6378 | 0.6541 / 0.6467 | 0.7057 / 0.7020 |
| HGQ, β·(64/D)² | 2 / 32 | **0.6395** / 0.6393 | | **0.6395** / 0.6380 | 0.6420 / 0.6399 | 0.6534 / 0.6420 |

- With 2 runs of compute (tune at D=64 for free, then one D=1024 run), **μP is best or within 0.0005 for every QKeras precision.** It wins by 0.0015 (fixed8) to 0.006 (fixed4 frozen grid, binary) over SP, and it reaches its fully tuned loss at that budget.
- **With a 32-run budget** (the whole LR grid at D=1024), μP's lead over SP largely remains at 4 bits and below. So there the gain is a better model, not only cheaper tuning.
- **FP32:** all inits end within 0.003. Glorot with Adam's default η=10⁻³ is the best single run, because the standard init's η* happens to fall to ~10⁻³ at D≈1024 (slope −0.76).
- **BitNet:** μP loses because its η* rises ∝ D (see the side-project section). u-μP is the worst arm in every quantised setting.

![](plots/fair_compare/tuning_budget_D1024.png)

**B. Hardware budget.** Analytic BOPs = Σ fan_in·fan_out·b_w·b_a, with 16-bit inputs for fixed-point / ternary / binary nets, 8-bit inputs for BitNet, and HGQ's measured BOPs. The Pareto front is taken over all precisions and widths:

| best val loss within | SP | μP | u-μP | Glorot | PyTorch |
|---|---|---|---|---|---|
| 10⁵ BOPs (LR transferred from D=64) | 0.6390 | 0.6394 | 0.6476 | 0.6443 | 0.771 |
| 10⁶ | 0.6335 | 0.6335 | 0.6374 | 0.6393 | 0.679 |
| 10⁷ | 0.6300 | **0.6284** | 0.6318 | 0.6322 | 0.6325 |
| 10⁹ | 0.6289 | **0.6261** | 0.6291 | 0.6298 | 0.6290 |

- Below about 10⁶ BOPs (small, very-low-precision or HGQ models), SP and μP are equal.
- Above that, μP leads by 0.0016–0.003, and more clearly so when the LR is transferred instead of retuned.
- Glorot and PyTorch only have FP32 plus HGQ / BitNet models, so their fronts are not like-for-like with the other three arms.

![](plots/fair_compare/bops_pareto.png)

**C. Training compute.** Plotted: val loss vs training FLOPs (6 × params × samples), over all widths and epochs.
- In FP32, every arm reaches "best tuned loss + 0.01" at the same ~4·10¹¹ FLOPs.
- With the LR transferred from D=64:
  - fixed4 frozen grid: μP 6·10¹², u-μP 3·10¹³, SP never.
  - BitNet binary: SP 3·10¹³, μP never.
- Caveat: intermediate epochs of a 15-epoch cosine schedule overstate what a shorter schedule would reach.

![](plots/fair_compare/compute_envelope.png)

**Answer to "does a well-scaled parametrisation buy you something?"**
- In FP32, hardly: 0.001–0.002, and a good default LR does as well.
- For QKeras quantisation (≤ 8 bits), yes: 0.002–0.006 at 2–32 runs of tuning budget and at hardware budgets above ~10⁶ BOPs, from a single D=64 sweep.
- For BitNet, no: plain SP / PyTorch init is better until the auto-scale LR rule (`auto_lrexp`) fixes μP.
- hls4ml resource / latency estimates for selected Pareto points are a separate stage, not run yet.

### Auto-scale quantisation: LR exponent and scale variants (`auto_lrexp`, `auto_scale`)
**Question.** QKeras `auto_po2` and BitNet recompute the weight scale from |W|. Theory (docs/derivations.md §4) predicts that μP's hidden LR ∝ 1/D is then too small, and that a hidden LR ∝ (64/D)^γ with γ = 0.5 keeps the code-flip rate width-independent. Does it?

**`auto_lrexp`:** μP with the hidden-layer Adam LR multiplier (64/fan_in)^γ, γ ∈ {0.5, 0.75} (γ = 1 is μP), 2 seeds, D = 32–1024.

| setting | η* slope vs D (γ = 1 / 0.75 / 0.5) | worst transfer penalty (γ = 1 / 0.75 / 0.5) |
|---|---|---|
| fixed8, auto_po2 | −0.05 / −0.20 / −0.33 | **0.0010** / 0.0018 / 0.0031 |
| fixed4, auto_po2 | 0.14 / 0.02 / −0.04 | 0.0028 / 0.0046 / **0.0006** |
| BitNet binary | 0.95 / 0.71 / 0.33 | 0.050 / 0.035 / **0.021** |
| BitNet ternary | 0.78 / 0.64 / 0.12 | 0.016 / 0.031 / **0.013** |

The penalty is the val-loss cost of using η*(D=64) at width D (worst over D).
- **At 8 bits plain μP is best:** the scale is fine enough that its jumps don't matter.
- **At 4 bits γ = 0.5 halves to quarters the penalty.**
- **For BitNet γ = 0.5 helps a lot, but even smaller γ is better;** see the BitNet ablation below.

**`auto_scale`:** fixed4, SP and μP, with the scale variants
- `latent`: frozen power-of-two grid;
- `auto`: QKeras auto_po2, per channel, every step;
- `auto_float`: float per-channel scale;
- `auto_tensor`: one power-of-two scale per tensor;
- `auto_epoch`: auto_po2 refreshed once per epoch.

| | latent | auto | auto_float | auto_tensor | auto_epoch |
|---|---|---|---|---|---|
| μP η* slope | 0.06 | 0.14 | −0.01 | 0.31 | 0.36 |
| μP worst penalty | 0.0050 | 0.0028 | 0.0050 | 0.0038 | 0.0047 |
| SP η* slope | −0.74 | −0.53 | −0.53 | −0.11 | −0.52 |
| SP worst penalty | 0.0052 | 0.0061 | 0.0085 | 0.024 | 0.0047 |

- Under μP every scale variant transfers within 0.005. η* is flattest for the frozen grid and the float auto scale; per-tensor and per-epoch scales drift upward.
- Under SP every variant drifts down (∝ D^-0.5), as in FP32.

![](plots/auto_lrexp/eta_star_vs_width_fixed4_auto.png)

### Gradient, update and activation sizes vs width (`grad_scaling`)
**Question.** Do the measured per-tensor sizes follow the scaling the parametrisations are derived from, and how do quantiser scales and code changes behave?

**Setup.** Each arm is trained at the fixed η*(D=64), D = 32–2048, with `--diag`. Settings: FP32, fixed4 (frozen grid and auto), BitNet binary / ternary, HGQ.

Measured slopes d log(quantity) / d log D, hidden layer 1, first 10 steps:

| quantity | μP | SP | PyTorch default | u-μP | theory (μP / SP) |
|---|---|---|---|---|---|
| kernel gradient RMS (FP32) | −1.06 | −0.74 | −0.59 | −1.50 | −1 / −½ |
| Adam update RMS (FP32) | −1.00 | −0.11 | −0.03 | −0.50 | −1 / 0 |
| relative update \|ΔW\|/\|W\| (FP32) | −0.50 | +0.39 | +0.46 | −0.50 | −½ / +½ |
| hidden activation RMS (FP32, epoch 5) | 0.01 | −0.23 | −0.27 | 0.02 | 0 / – |
| codes changed per step (fixed4 frozen grid) | −0.96 | −0.13 | | −0.51 | |
| codes changed per step (BitNet ternary) | −0.61 | +0.37 | +0.38 | −0.58 | |
| BitNet scale β (ternary) | −0.49 | −0.49 | −0.49 | 0 (clamped at 0.992) | |

- **The measurements match the theory.** μP keeps activations width-independent with relative updates ∝ D^-½. SP's relative update grows ∝ D^+½, and its activations shrink as η*(64) becomes too large at large D.
- **Biases:** the bias relative update is width-independent for SP, μP and u-μP. Only the PyTorch default (bias init ∝ 1/√fan_in) grows.
- **Code changes:** under μP the fraction of quantised codes that change per step falls ∝ D^-1, in the 4-bit frozen grid and in BitNet alike.
  - The 4-bit frozen grid still transfers, because each code change carries the right size.
  - BitNet does not; see the ablation below.
- **u-μP's BitNet β is pinned at the Q1.7 maximum at every width:** the first sign of the clamp problem.

Plots: `plots/grad_scaling/<setting>/{weights_vs_biases,activations,quantiser}_{early,epoch5}.png`; slopes in `plots/grad_scaling/slopes.csv`.

![](plots/grad_scaling/bitnet_tern/quantiser_epoch5.png)

### Width × depth jointly (`wd_grid`)
**Question.** Does η* tuned at (D, L) = (64, 2) transfer to (1024, 32) when width and depth grow together?

**Setup.** Residual MLP with D = 32–1024 and L = 1–32 residual blocks. Variants: SP and μP without depth scaling, and μP + depth-μP (branch multiplier and block LR × √(2/L)). FP32 and fixed4 frozen grid, seed 0, 2376 runs.

| variant | worst penalty, FP32 | at (1024, 32), FP32 | worst penalty, fixed4 | at (1024, 32), fixed4 |
|---|---|---|---|---|
| μP + depth-μP | **0.002** | **0.0008** | **0.009** | **0.0002** |
| μP, no depth scaling | 0.056 | 0.032 | 0.074 | 0.003 |
| SP | 0.080 | 0.009 | 0.99 | 0.98 |

- **μP + depth-μP transfers over the whole 6 × 6 grid** with a single LR tuned on the smallest model.
- **μP without depth scaling** works across width but breaks at L = 32. Its FP32 optimum at L ≥ 16 lies above the LR grid (≥ 0.031), flagged "e" in the heatmap.
- **SP:** FP32 holds until L = 32. At fixed4, deep wide SP nets fail at η*(64, 2): penalty 0.1–0.3 at L = 16 and ≈ 1 (divergence) at L = 32, for D ≥ 512.
- **Cross-check with `v2_phase7_depth`:** the D = 128 cells give identical losses wherever the two LR grids overlap. The large η* differences come from grid-edge cells (the earlier sweep extended to η = 0.125) or from flat seed-0 curves.

![](plots/width_depth/penalty_heatmap.png)

### Why BitNet transfers worse under μP: ablation (`bitnet_ablate`)
**Question.** In BitNet, SP and the PyTorch default keep η* roughly flat across width, while μP's η* grows ∝ D^0.8–0.95 and u-μP reaches a much worse loss (side-project section). Why?

**Setup.** `bitnet_ablate`: 2430 runs on the same LR grid as `hgqbit_bitnet`. Seed 0 at all widths, seed 1 at D ≤ 128. New precisions in `hpt/bitnet.py`:
- `_noact`: no per-sample absmax activation quantiser;
- `_frozen`: β frozen at its expected initial value E|W|.

`_float` (float β / bias) already existed. The sweep also adds the μP hidden-LR exponent γ ∈ {0, 0.25}.

| hypothesis | test | binary | ternary | verdict |
|---|---|---|---|---|
| the activation absmax causes μP's drift | μP `_noact` | η* slope 0.95 → 0.79, penalty at 1024 0.050 → 0.052 | slope 0.78 → 0.73 | **no** |
| u-μP fails at the Q1.7 clamp of β / bias | u-μP `_float` | loss at 1024: 0.719 → 0.678 | 0.702 → **0.643** (SP 0.638) | **yes**; without the clamp u-μP then drifts like μP (slope 0.75) |
| SP / PyTorch are stable because β = mean\|W\| grows with the weights | `_frozen` | PyTorch default now drifts down (slope −0.67, penalty 0.009 → 0.060) | SP / PyTorch unchanged | **for binary** |
| μP's hidden LR ∝ 1/D is too small for codes that flip on relative updates | μP, hidden LR ∝ (64/D)^γ | γ = 1: penalty at 1024 0.050, loss 0.660; γ = 0.25: 0.008, 0.644; **γ = 0: 0.004, 0.641** | γ = 1: 0.016, 0.643; **γ = 0: 0.0008, 0.638** (worst over D 0.005) | **yes** |

Float β / bias leaves μP unchanged, so Q1.7 rounding only matters for u-μP.

**Mechanism.** β = mean|W| makes a BitNet layer invariant to the scale of its latent weights. Codes change when a latent weight crosses a threshold at a fixed fraction of β, so what moves the network is the *relative* update.
- μP's hidden LR ∝ 1/D (derived for float weights) makes that relative update shrink ∝ D^-½. Wide μP BitNet nets hardly train their hidden layers at the transferred LR, and η* has to grow with width.
- SP-type hidden LRs give the right size of relative update. During training, β grows with the latent weights and caps the effective step, which is the stabiliser the `_frozen` ablation removes.
- u-μP's unit-scale latents put β ≈ 0.8 against the Q1.7 maximum 0.992, so β and the biases saturate from the start.

**Recommendation for BitNet.** Keep μP's init and readout, but give the hidden layers SP's width-independent Adam LR: `--arm mup --hidden-lr-exp 0`.
- Ternary: it transfers as well as SP and the PyTorch default (worst penalty 0.005 vs 0.003 / 0.010).
- Binary: penalty at D = 1024 is 0.004 vs 0.020 / 0.009 (γ = 0.25 has the lower worst case over all widths).
- It reaches the best D = 1024 loss of any arm (binary 0.641 vs 0.645).

For u-μP, apply the Q1.7 rounding to the effective scale (multiplier × β) instead of β.

![](plots/bitnet_ablation/eta_star.png)

### Python vs HLS: does the parametrisation change deployment? (study 6, `hls_*`)
**Question.** A model trained with μP or u-μP has different weight and activation ranges than an SP / QKeras model. Does it survive conversion to fixed-point HLS as well? And does that depend on width, or on using the tuned vs the transferred LR?

**Setup.** Pipeline and policies: [docs/hls_pipeline.md](docs/hls_pipeline.md); analysis: `python -m analysis.hls_degradation`.
- **Models:** 1257 trained models from three sweeps. 13032 (model, policy) evaluations, 2–3 seeds per configuration.
  - `hls_width`: the project MLP at D = 32–1024, each arm at its tuned η\*(D) and at the transferred η\*(64);
  - `hls_bench_lr`: the fastml benchmark architecture, with an LR scan at D = 64;
  - `hls_bench`: the benchmark architecture at D = 32 / 128, trained at η\*(64).
- **Conversion:** each model was converted with hls4ml 1.2 and run bit-accurately (emulator checked against hls4ml's compiled C++). Python and HLS logits are compared on the same test events.
- **Metrics:**
  - disagreement = 1 − class agreement;
  - ΔAUC = AUC(HLS) − AUC(Python);
  - the benchmark's **physics gate**: |ΔAUC| ≤ 0.005 and agreement ≥ 0.99.
- **Precision policies:**
  - `standard`: the benchmark's QKeras workflow (exact weight types, hls4ml-inferred accumulators, 24-bit results);
  - `auto`: hls4ml's default, with 16-bit results;
  - `default16`: the naive `fixed<16,6>` everywhere;
  - `scan<W>`: per-layer accumulators of W bits, sized from the profiled range.
- **Excluded models** (both are listed in `models.csv`):
  - 18 `hls_bench` u-μP models trained at the first, superseded η\*(64) = 0.016, which was at the edge of the LR grid;
  - the two seeds of the QKeras workflow at fixed4, D = 1024. They trained into a constant predictor (loss ln 5), so Python and HLS trivially agree.

**The export itself is exact.**
- Under the `exact` policy (64-bit types) every FP32, fixed4 and fixed8 model gives identical Python and HLS predictions.
- BitNet differs by 0.4–0.5% on average (max 1.4%), even under `exact`. That is the cost of dropping the per-sample absmax input quantiser, as the benchmark's BitNet export does. It is the floor for every BitNet number below.

Disagreement (%) at D = 64 → D = 1024, `hls_width`, weights rounded to the layer type, seed mean over both LR choices; **bold** = fails the gate in at least one seed:

| precision | arm | `standard` | `auto` | `default16` |
|---|---|---|---|---|
| FP32 | SP | 0.11 → 0.15 | 0.20 → 0.57 | 1.1 → **23** |
| FP32 | μP | 0.11 → 0.31 | 0.20 → **1.1** | 1.1 → **7.9** |
| FP32 | u-μP | 0.11 → 0.33 | **8.0 → 9.0** | **53 → 54** |
| fixed8 | SP / μP | 0.17 → 0.16 / 0.12 | same as `standard` | 0.74 → **3.4** / **1.8** |
| fixed8 | u-μP | 0.16 → 0.09 | same as `standard` | 0.47 → **2.9** |
| fixed4 | SP / μP | 0.21 → 0.34 / 0.28 | same as `standard` | **1.1 → 8.0** / **1.1** → 0.74 |
| fixed4 | u-μP | **1.2** → 0.47 | same as `standard` | **1.7 → 1.9** |
| BitNet ternary | SP / PyTorch / μP | 0.39 → 0.63 / 0.58 / 0.48 | same as `standard` | 0.5 → **3.3** / **4.5** / **3.1** |
| BitNet ternary | u-μP | 0.28 → 0.31 | **20 → 47** | **15 → 49** |
| BitNet binary | SP / PyTorch / μP | 0.43 → 0.60 / 0.60 / 0.49 | 0.43 → 0.66 / 0.71 / **1.2** | 0.7 → **4.6** / **8.4** / **7.1** |
| BitNet binary | u-μP | 0.26 → 0.29 | **26 → 66** | **21 → 36** |

Notes on the table:
- For fixed4 and fixed8 (and BitNet ternary), `auto` and `standard` produce identical hardware.
- The fixed4 auto_po2 variant behaves like fixed4: `standard` 0.19 → 0.34%, and u-μP fails at D = 64 with 1.6%.
- The QKeras workflow matches SP: fixed8 0.14 → 0.11% under `standard`, **3.5%** under `default16`.

![](plots/hls_degradation/width_disagreement_default16.png)

**Findings**
- **With the benchmark's workflow (`standard`), μP and SP deploy as well as the QKeras workflow at every width.** All SP, μP and PyTorch-default models pass the gate, at both the tuned and the transferred LR. Disagreement grows only mildly with width, e.g. FP32 μP 0.11% → 0.31%.
  - On the benchmark architecture (`hls_bench`, D = 32 / 128) every SP and μP model passes, at ≤ 0.1% disagreement.
  - So choosing μP for LR transfer costs nothing at deployment.
- **u-μP is the exception, for two separate reasons:**
  1. **Range (FP32, BitNet).** Trained u-μP networks have 3–6× larger hidden pre-activations than the other arms.
     - Largest |z|, FP32: 245–436 vs 54–150. BitNet: up to 544 vs ≤ 114.
     - `fixed<16,6>` holds ±32. Under `default16`, 22–35% of u-μP's values at D = 1024 wrap around (largest out-of-range fraction of any layer).
     - Other arms: 0–3% in BitNet, 1–7% for SP / μP in fixed4 / fixed8, 12–19% for QKeras and for FP32 SP.
     - hls4ml's own `auto` policy also fails u-μP in FP32 (8–9%) and in BitNet (20–66%).
     - On the benchmark architecture, u-μP FP32 fails `auto` with 4–8% and `default16` with 32–48%.
  2. **Irrational multipliers (fixed4).** u-μP's hidden multiplier √(2/fan_in) is not a power of two when fan_in = 4^k (D = 64, 256, 1024). Folding it into 4-bit weights forces a rounding.
     - The effect is 1.2–1.6% disagreement at D = 64, against 0.2% when the folded weights are kept in 32 bits (`umup_fixed_vs_float.png`).
     - It passes at 1024 only because more weights average the error out.
     - HGQ shows the same pattern. The HGQ proxy folds the multiplier approximately into the kernel, and u-μP disagrees by 6–8% at exactly D = 64, 256 and 1024, against ≈ 0.01% at the other widths and for every other arm.
  - In `standard`, u-μP passes elsewhere because the result types are wide enough. It is still the arm needing the most care.
- **The naive `default16` workflow fails for every arm at large width (D ≥ 512), and in FP32 already at D ≥ 128.** Accumulators overflow, and for FP32 the weights are additionally post-training-quantised.
  - The transferred SP LR makes this worse: FP32 SP at D = 1024 gives 36% at η\*(64) vs 9% at η\*(1024), because larger LRs grow the weights.
  - μP's transferred LR changes nothing.
  - At fixed4, μP is the only arm passing `default16` reliably at D = 1024 (0.7%; SP 8%).
- **Accumulator bits needed grow with width** (`min_accum_bits.png`, smallest `scan<W>` that passes):
  - FP32 and BitNet: 16 bits at D = 32, 20–24 at D = 1024.
  - QAT fixed4: flat at 18 bits.
  - FP32 μP and u-μP at D = 1024 fail even at 24 bits. FP32 μP passes only under `standard` (0.31%), whose 24-bit result types `scan<W>` doesn't have; its range is no larger than SP's.
  - For wide models, size accumulators from the profiled range rather than using a fixed default.

**Recommendation.** For hls4ml deployment:
- Use the benchmark's `standard` workflow (hls4ml-inferred accumulators, wide result types). With it, μP-trained and transferred-LR models are as safe as the QKeras workflow.
- Prefer μP over u-μP when the target is fixed-point.
- If u-μP is used:
  - profile ranges and size the result types from them;
  - for 4-bit weights, round the multiplier to a power of two (or use fan_in ≠ 4^k).
- Neither u-μP fix has been tested here.

---

## Baseline: published performance on this dataset
Our wide FP32 models reach 77.3–77.5% validation accuracy, at or slightly above the best published number for the OpenML version.

| paper | model / precision | accuracy | AUC | data version |
|---|---|---|---|---|
| Duarte et al. 2018 (1804.06913) | 16-64-32-32-5, FP / ⟨16,6⟩ | ~75% | g .938, q .904, W .946, Z .939, t .958 | Zenodo |
| Coelho et al. 2021, QKeras (2006.10159) | 16-64-32-32-5 + BN, 6-bit QAT | 74.8% | t .96, g .94 | Zenodo |
| Hawks et al. 2021, Ps&Qs (2102.11289) | FP32 / 6-bit QAT | 76.98% / 76.74% | mean .943 / .942 | Zenodo |
| Andronic & Constantinides 2025 (2504.00592) | float FC reference | 77.0% (OpenML), 76.0% (CERNBox) | – | both |
| Sun et al., HGQ (2405.00645 v3) / da4ml (2507.04535) | mixed precision 16-64-32-32-5 | 76.9% | – | OpenML |
| Di Guglielmo et al. 2020 (2003.06308) | best binary / ternary | 72% | – | Zenodo |

The OpenML version reaches about 1 point higher accuracy than the Zenodo/CERNBox version.

Thresholds used for the time-to-threshold study:
- **76.0%** (6-bit QAT / CERNBox-float level);
- **76.9%** (best published 16-64-32-32-5);
- **macro AUC 0.940**.

---

## Caveats
- **η0* noise is about ±0.5 octave**, partly from basins being flat on this dataset. At D=64, SP and μP are the identical network, but multi-threaded TF is not bit-reproducible, and their quantised η0* differ by up to 0.5 octave. Smaller shifts are not significant.
- **u-μP leaves unit scale during training.** At η0* ≈ 0.2 (D=64) the hidden pre-activation RMS is about 13–17, biases reach about ±20 and input weights reach RMS about 7. Fixed-range quantisers therefore cost u-μP more than μP. The paper's input-LR rule (`phase6_umup_fanout`) only halves this in FP32. The u-μP results assume no normalisation layers and no weight decay; with those, u-μP may behave differently.
- **The v1 coordinate-check plots (`plots/coord_check/`) used Keras' default Adam ε = 1e-7**, not the 1e-8 of the v1 training runs. The v2 plots (`plots/coord_check_v2/`) use 1e-14.
- **Only the LR is transferred.** Initialisation scale, multipliers, weight decay, batch size and schedule are fixed. The study uses one dataset, small MLPs/ResMLPs and Adam.
- **`fixed2` is W2A2; `ternary`/`binary` are weight-only with 8-bit activations.** They are different regimes, not a bit-width ranking.
- **Time-to-threshold** is measured inside the fixed 15-epoch cosine schedule.

---

## Repository layout
Each directory has its own README with details; start with the one for the part you need.
```
hpt/            core package (README: hpt/README.md)
  data.py             download / split / standardise OpenML 42468
  parametrization.py  per-tensor init / multiplier / LR rules (SP, SP-√D, μP, u-μP, standard inits)
  layers.py           ScaledQDense: dense layer with multiplier and kernel / bias / input quantisers
  model.py            MLP and residual-MLP builders
  quant.py            QKeras-style quantisers (frozen latent grid / auto scales), transition-rate codes
  bitnet.py           BitNet weight / input quantisers (TF port of the benchmark's BitLinear) + ablations
  hgq_layers.py       HGQ 0.2.6 HDense with parametrisation multipliers, BOPs-penalised MLP
  train.py            one training run -> result JSON (CLI: python -m hpt.train)
  diagnostics.py      per-step gradient / update / scale / activation sizes (--diag)
  coord_check.py      forward / backward coordinate checks
  hls_export.py       trained model -> Keras twin -> hls4ml project with precision policies
  fixed_emu.py        bit-accurate NumPy + C emulator of the hls4ml fixed-point arithmetic
  hls_eval.py         Python-vs-HLS comparison of one trained model (CLI)
sweeps/         configs -> condor job lists (README: sweeps/README.md)
configs/        sweep definitions, one JSON per sweep (README: configs/README.md)
condor/         HTCondor launcher for lxplus (README: condor/README.md)
analysis/       result JSONs / CSVs -> plots and tables (README: analysis/README.md)
docs/           derivations.md (maths of every parametrisation and QAT method),
                hls_pipeline.md (study 6: export, emulation, precision policies)
results/        per-sweep summary CSVs (raw per-run JSONs are not tracked; analysis reads the CSVs)
plots/          all figures
tests/          pytest unit tests (README: tests/README.md)
```

---

## References
- G. Yang et al., *Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer* (μP), arXiv:2203.03466.
- C. Blake et al., *u-μP: The Unit-Scaled Maximal Update Parametrization*, arXiv:2407.17465.
- S. Narayan et al., *μnit Scaling: Simple and Scalable FP8 LLM Training*, ICML 2025.
- J. Lee et al., *Scheduling Weight Transitions for Quantization-Aware Training*, ICCV 2025.
- Vlassis et al., *Beyond Outliers: A Study of Optimizers Under Quantization*, arXiv:2509.23500.
- Panferov et al., *Unified Scaling Laws for Compressed Representations*, NeurIPS 2025.
- Volkova et al., *Towards Robust Scaling Laws for Optimizers*, arXiv:2602.07712.
- J. Duarte et al., *Fast inference of deep neural networks in FPGAs for particle physics*, arXiv:1804.06913.
- C. Coelho et al., *Automatic heterogeneous quantization of deep neural networks…* (QKeras), arXiv:2006.10159.
