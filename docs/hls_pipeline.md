# Study 6 pipeline: Python vs HLS degradation (hls4ml 1.2.0)

This page explains how study 6 measures how much a trained model changes when it is deployed with
hls4ml: the same network, run in Python (float, with the QAT quantisers) and in the fixed-point
arithmetic of the generated HLS code. For the arithmetic background (ranges, resolution, why
multipliers matter) see [derivations.md, section 6](derivations.md#6-fixed-point--hls-arithmetic).

Code involved:

| step | file | role |
|---|---|---|
| training sweeps | `sweeps/make_hls.py` | job lists of models trained with `--save-model auto` |
| export | `hpt/hls_export.py` | rebuild the trained model, build a plain Keras twin, hls4ml configs per precision policy |
| emulation | `hpt/fixed_emu.py` | bit-accurate NumPy + C emulator of hls4ml's `dense_latency` / ReLU |
| evaluation | `hpt/hls_eval.py` | one trained model: all policies, metrics, emulator cross-check, JSON output |
| evaluation sweeps | `sweeps/make_hls_eval.py` | one `hpt.hls_eval` condor job line per saved model |
| analysis | `analysis/hls_degradation.py` | plots and CSV tables over all evaluated models |

## Overview

```mermaid
flowchart TD
    A["sweeps/make_hls.py<br/>hls_width, hls_bench_lr, hls_bench"] -->|condor: hpt.train --save-model auto| B["results/&lt;sweep&gt;/&lt;run&gt;.json<br/>+ models/&lt;run&gt;.h5"]
    B --> C["sweeps/make_hls_eval.py<br/>sweeps/hls_eval_&lt;sweep&gt;.args"]
    C -->|condor: hpt.hls_eval| D
    subgraph D [hpt.hls_eval, one model]
        D1[load_trained] --> D2[effective_layers]
        D2 --> D3[keras_twin]
        D3 --> D4["hls_config(policy, weight_mode)"]
        D4 --> D5["hls4ml convert"]
        D5 --> D6["fixed_emu.emulate<br/>(all test events)"]
        D5 --> D7["hls4ml compile + predict<br/>(subsample: exact, HGQ, cross-check)"]
        D6 --> D8["compare: agreement, ΔAUC, gate"]
        D7 --> D8
    end
    D --> E["results/hls_eval/&lt;sweep&gt;/&lt;run&gt;.json"]
    E --> F["analysis/hls_degradation.py<br/>plots/hls_degradation/*.png, summary.csv, models.csv"]
```

The same in ASCII:

```
make_hls.py --(condor, hpt.train --save-model auto)--> results/<sweep>/<run>.json + .h5
    |
make_hls_eval.py --(condor, hpt.hls_eval per model)-->
    load_trained -> effective_layers -> keras_twin -> hls_config(policy) -> hls4ml convert
        -> fixed_emu.emulate (whole test set)  +  hls4ml predict (subsamples)
        -> compare (agreement, dAUC, gate) -> results/hls_eval/<sweep>/<run>.json
    |
analysis/hls_degradation.py --> plots/hls_degradation/
```

## 1. Training with saved models (`sweeps/make_hls.py`)

Study 6 needs the trained weights, which the earlier sweeps did not keep. `make_hls.py` re-runs selected
configurations with `--save-model auto` (weights written to `results/<sweep>/models/<run id>.h5`, path
stored as `model_saved` in the result JSON):

- **hls_width**: project MLP (3 x D, 5 classes), D = 32 .. 1024, for every arm at its tuned LR
  η\*(D) and at the transferred LR η\*(64); η\* is read from the existing sweeps (seed-mean final
  validation loss, diverged runs counted as loss 5). Plus the standard QKeras workflow (LeCun init,
  unit-range quantisers, Adam 1e-3).
- **hls_bench_lr**: the fastml benchmark protocol (64-32-32, q/g vs W/Z/t, constant LR) with an LR scan
  at D = 64, and the benchmark workflows at η = 1e-3.
- **hls_bench** (`--bench`, after hls_bench_lr): D = 32 / 128 at η\*(64) of hls_bench_lr.

`python -m sweeps.make_hls --dry` prints the η\* tables and a consistency check (the η\* run rebuilt from
the generator's config must have the run id of an existing result): it must report `problems: none`.

## 2. Rebuilding the model (`hls_export.load_trained`)

The result JSON holds the full run config. `load_trained` turns it back into an argparse namespace,
rebuilds the model with `hpt.train.build_model` and loads the saved weights. Only `range_mode init`
runs can be exported (calibrated ranges are not stored).

## 3. What the forward pass really computes (`effective_layers`)

hpt layers compute `m * (x @ Q(W)) + Q(b)` with a parametrisation multiplier `m` and quantisers `Q`.
hls4ml only has plain Dense layers, so `effective_layers` folds the multiplier into the kernel,
`W_eff = m * Q(W)`, and records the quantised ReLU after each layer (bits and range `s`).

The quantised weights come out of the straight-through estimator `w + (q - w)` with ~1e-8 float noise.
`exact_grid` snaps them back onto their power-of-two grid: it searches the smallest `fixed<W,I>`
holding every value exactly, starting at the coarsest LSB on which the smallest nonzero |value| has an
integer code >= 1 (a coarser grid would round small weights to zero; this was a real bug once:
`fixed<1,17>` zeroed a readout layer).

BitNet layers are exported as the benchmark does: the per-sample absmax input quantiser is dropped
and the folded weights β·m·{-1, 0, +1} run on fixed-point inputs.

## 4. The Keras twin (`keras_twin`)

A plain `tf.keras` model `x_in -> dense_0 -> relu_0 -> ... -> dense_<n-1>` holding the effective weights.
In float it reproduces the Python model up to float error (the quantised ReLUs are reintroduced as
hls4ml types in the next step). The input is named `x_in` because hls4ml reserves the layer name
`input`. Layer names matter: `hls_config` addresses every tensor by name.

## 5. Precision policies (`hls_config`)

hls4ml type strings are `fixed<W,I>` / `ufixed<W,I>` (ap_fixed / ap_ufixed: W bits in total, I integer
bits including the sign bit for `fixed`), optionally followed by a quantisation mode and an overflow
mode, e.g. `fixed<19,9,RND,SAT>`. Defaults are `TRN` (floor) and `WRAP` (keep the low W bits).

Weights, biases and quantised ReLUs are typed **exactly** in every policy where possible (the
quantiser grid is a power-of-two grid; the ReLU becomes `ufixed<b, log2 s, RND_CONV, SAT>`, matching
QKeras' round-half-to-even and saturation; hpt's ReLU ranges are always powers of two, and `_act_type`
raises `ValueError` for any other `s`, which no `ufixed` type could represent). The policy decides the
data path (input, accumulators, layer results, float activations):

| policy | input | accum / result | untyped tensors (model default) | meaning |
|---|---|---|---|---|
| `exact` | fixed<64,32> | fixed<64,32> | fixed<64,32> | validates the export: must reproduce Python |
| `auto` | fixed<16,6> | `auto` (inferred by hls4ml) | fixed<16,6> | hls4ml 1.2 default workflow |
| `standard` | fixed<16,6> | `auto` | fixed<24,12> | the benchmark's QKeras workflow |
| `default16` | fixed<16,6> | fixed<16,6> | fixed<16,6> | naive workflow (TRN, WRAP everywhere) |
| `scan<W>` | fixed<16,6> | fixed<W, I_l> | fixed<16,6> | I_l from the profiled max \|z\| of layer l (one bit of headroom) |

BitNet under `standard` follows the benchmark: input `fixed<19,9,RND,SAT>`, accumulators / results with
18 fractional bits and integer bits from the profile. FP32 models get the model default for their
weights (post-training quantisation).

**Weight modes.** Some weights are not on a power-of-two grid: u-μP's hidden multiplier √(2/fan_in) is
irrational for fan_in = 4^k (64, 256, 1024), and float auto scales. These are exported twice:
`fixed` (rounded to the layer's weight bits + 1, `RND_CONV, SAT`) and `float` (31 significant bits, the
upper bound). `notes["nonexact_weights"]` lists the affected tensors; when it is empty, `float` would
be identical and is skipped.

**HGQ** models are exported through HGQ's proxy model, whose types come from the learned bit-widths.
HGQ's converter only knows `HDense` (no multiplier), so `hgq_proxy` folds power-of-two multipliers
exactly into the kernel (kernel *= m, fractional bits -= log2 m) and presents the layers as `HDense`.
Non-power-of-two multipliers (u-μP's hidden √(2/fan_in) at fan_in = 4^k) are folded the same way with
fractional bits -= round(log2 m), which is only **approximate** (the folded kernel is re-quantised on a
grid 2^round(log2 m) · LSB instead of m · LSB). The study-6 HGQ results were produced this way, so the
behaviour is kept; the layers are listed in `notes["nonpo2_multiplier"]` (stored in the evaluation
JSON) and a `UserWarning` names each layer and its multiplier.
This modifies the model in place, so the Python predictions are taken first.

## 6. Conversion and emulation (`convert`, `hpt/fixed_emu.py`)

`convert` produces the hls4ml `ModelGraph` (Vivado backend, `io_parallel`, Latency strategy, the
benchmark's part and 5 ns clock). Compiling and calling hls4ml's `predict` runs the generated C++ with
`ap_fixed`, but only at ~5e7 MAC/s (1.5e7 on batch nodes): far too slow for 166k test events x 10
policies at width 1024.

`fixed_emu.emulate` reproduces the same arithmetic with integer NumPy, reading every type from the
converted (uncompiled) graph:

- **Representation**: a tensor is an int64 array `k` plus its number of fractional bits `f`
  (value = k·2^-f). A cast to type `t` shifts to `t.f` fractional bits with `t`'s quantisation mode,
  then applies its overflow mode.
- **Rounding modes**: `TRN` floor, `TRN_ZERO`, `RND` (half up), `RND_ZERO`, `RND_MIN_INF`, `RND_INF`,
  `RND_CONV` (half to even), applied to the dropped bits. `WRAP` keeps the low W bits (bit mask, then
  sign extension for signed types); `SAT`, `SAT_SYM`, `SAT_ZERO` clip.
- **Weights as the C++ sees them**: hls4ml's `WriteWeightsTxt` prints each value with as many decimals
  as the type has fractional bits, and the C++ compiler parses that text into `weight_t`. Values on the
  type's grid survive exactly (2^-f has exactly f decimals); others are rounded by the printing and
  again by `weight_t`'s mode. `weight_values` replays exactly that.
- **Dense layers** (`nnet_dense_latency.h`): every product `x*w` is cast to `accum_t` before the sum,
  the bias is cast to `accum_t`, and the sum is cast to the result type.
  - *Fast path*: if `accum_t` has at least as many fractional bits as `x*w`, every product is exact and
    the sum is a float64 matmul (BLAS). It is exact while the largest possible partial sum fits the
    53-bit mantissa (checked; otherwise an int64 matmul). Because `WRAP` is modular, summing first and
    wrapping once is identical to wrapping every addition.
  - *Slow path*: otherwise every product must be rounded to the accumulator LSB individually; a small C
    kernel (compiled once with g++, cached in `$TMPDIR` under a hash of its source) does that.
    Saturating accumulators are not supported (they make the result depend on summation order).
  - *int64 guard*: before any event is computed, `_plan` bounds every Dense layer from its types: the
    largest |x| of the input type times the largest |w| of the weight type must stay below 2^63 (one
    product), and fan_in such products (rounded right by the slow path's shift, or shifted left onto
    the accumulator grid on the fast path) below 2^62, so adding the bias (|b| < 2^61, accumulators
    have at most 62 bits) cannot overflow either. Roughly W_x + W_w + log2 fan_in <= 62 bits on the
    fast path; otherwise `OverflowError` names the layer. The policies used here stay below: at most
    2^57 for widths up to 1024 (FP32 models under `standard`, whose hidden layers get hls4ml-inferred
    wide ReLU types; quantised models, including the 32-bit `float` weights, need <= 2^49).
    `dense_round` repeats the check from the largest values present when called directly.
  - The graph must start with its Input layer (`ValueError` otherwise, also in `truncating_products`).
- **Inputs**: floats are mapped onto a grid 24 bits finer than the input type with a sticky bit, so
  ties are detected exactly, then rounded by the input type's mode.

The emulator also records, per accumulator / result / activation, the fraction of values outside the
type's range (what the hardware would wrap or saturate): `ev["overflow"]`.

**Validation**: `hls_eval` compares the emulator with hls4ml's compiled `predict` on a subsample for
the policies in `--check-policies` (default `default16,scan12`): `emu_vs_hls4ml_rel` must be 0 up to
hls4ml's float32 output rounding (< 1e-6; `analysis/hls_degradation.py` warns otherwise). The `exact`
policy (64-bit types, which the int64 emulator refuses) and HGQ proxies run through hls4ml itself on
time-budgeted subsamples. The unit tests (`tests/test_hpt.py -k "hls or fixed_emu or exact_grid"`)
check rounding modes, the C kernel against NumPy, the emulator against hls4ml on a toy model, and the
guards above (int64 bounds, Input-first graphs, power-of-two ReLU ranges, the HGQ multiplier warning).

## 7. Metrics and the physics gate (`hls_eval.compare`)

On the same events (every subsample is the head of one fixed permutation of the test set), Python
logits are compared with HLS logits using the fastml benchmark's metrics: macro AUC, accuracy, loss,
binary signal efficiency at 10 kHz, and

- **class agreement**: fraction of events whose predicted class is the same;
- **ΔAUC** = AUC(HLS) - AUC(Python);
- **physics gate** (`gate_pass`): |ΔAUC| <= 0.005 **and** agreement >= 0.99.

The output JSON (`results/hls_eval/<sweep>/<run id>.json`) holds, besides the run config, the
profiled max / rms pre-activation per layer, and one entry in `evals` per (policy, weight mode) with
these metrics, the hls4ml types used, overflow fractions and timing. Policies whose config is
identical to an earlier one are recorded as `same_as`.

## 8. Evaluation on condor (`sweeps/make_hls_eval.py`)

One `hpt.hls_eval` line per trained model with `model_saved` (diverged runs have none; models with
an existing output are skipped). Lines are packed into chunks by estimated cost (first-fit decreasing,
`HPT_CHUNK_H` hours per job) and written to `sweeps/hls_eval_<sweep>.args`; `condor/run.sh` runs a
chunk line starting with `--module hpt.hls_eval` as that module.

## 9. Analysis (`analysis/hls_degradation.py`)

Reads all evaluations and writes to `plots/hls_degradation/`:

- `width_disagreement_<policy>.png`, `width_dauc_<policy>.png` (policy `standard`, `default16`):
  1 - agreement and ΔAUC vs width, rows precision, columns tuned / transferred LR, one band per arm;
- `min_accum_bits.png`: smallest `scan<W>` accumulator width passing the gate (32 = none);
- `ranges.png`: largest |pre-activation| of the hidden (D x D) layers vs width (hypothesis H1);
- `umup_fixed_vs_float.png`: u-μP with rounded vs 32-bit weights (hypothesis H2);
- `bench_lr.png`: benchmark architecture at D = 64, disagreement vs LR;
- `summary.csv` (seed means per configuration and policy), `headline.csv` (`hls_width`, rounded weights:
  disagreement, worst |ΔAUC| and gate fraction per policy, precision, arm and width) and `models.csv`
  (per-model ranges, with `dead` / `superseded` flags).

Two kinds of models are left out of everything but `models.csv`: `hls_bench` models trained at an
η\*(64) that a later, extended `hls_bench_lr` scan replaced (u-μP's first scan ended at its optimum, so
18 models at η = 0.016 were retrained), and dead models (all hidden pre-activations 0, a constant
predictor: Python and HLS agree trivially). The script prints the run ids it leaves out.

## Commands

```bash
python=/eos/user/d/dsloot/.local/lib/miniconda3/envs/fb-keras2/bin/python

# 1. training jobs (check first)
$python -m sweeps.make_hls --dry          # must print "problems: none"
$python -m sweeps.make_hls                # writes sweeps/hls_width.args, sweeps/hls_bench_lr.args
condor/submit.sh sweeps/hls_width.args

# 2. evaluation jobs, once the models exist
$python -m sweeps.make_hls_eval hls_width hls_bench_lr
condor/submit.sh sweeps/hls_eval_hls_width.args

# one model by hand (a quick look: three policies, 20k events, keep the hls4ml projects)
$python -m hpt.hls_eval --result results/hls_width/<run id>.json \
    --policies exact,default16,scan16 --n-test 20000 --out-dir /tmp/hls_eval_test --keep-projects

# 3. analysis
$python -m analysis.hls_degradation --sweeps hls_width,hls_bench_lr,hls_bench
```
