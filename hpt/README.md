# `hpt` — the core package

`hpt` trains small MLPs on the hls4ml jet-tagging dataset under different width parametrisations
(SP, μP, u-μP, framework defaults) and quantisation schemes (QKeras fixed point / ternary / binary,
BitNet, HGQ). One call of `python -m hpt.train` is one training run and writes one result JSON.
Sweeps (`sweeps/`, `condor/`) launch many such runs; `analysis/` reads the JSONs.

The maths behind every rule (why a learning rate scales as $1/D$, what a frozen grid does under μP,
…) is in [`docs/derivations.md`](../docs/derivations.md). The fixed-point / HLS export pipeline is
described in [`docs/hls_pipeline.md`](../docs/hls_pipeline.md).

## Modules

**`parametrization.py`** — pure-Python scaling rules. `get_tensor_rule(arm, role, fan_in, fan_out,
width, d_base)` returns a `TensorRule(init_std, multiplier, lr_mult, bias_lr_mult, dist,
bias_init_std)` for one dense layer: the init std of the stored kernel, the constant forward
multiplier, and the Adam LR multiplier. It covers the arms `sp`, `sp_sqrtD`, `mup`, `umup`, their
abc-shifted twins `mup_u` / `umup_m`, and the framework defaults `std_lecun` / `std_glorot` /
`std_torch`. `layer_shapes`, `tapered_shapes` and `scaled_hidden_dims` list the
`(role, fan_in, fan_out)` of uniform and tapered (e.g. 64-32-32) networks.

**`layers.py`** — `ScaledQDense`, the dense layer of every non-HGQ model:
`y = multiplier * (Q_in(x) @ Q_k(W)) + Q_b(b)`. It initialises from the rule and tags its kernel and
bias variables with a `lr_mult` attribute, which the trainer reads to build the per-tensor LR groups.

**`model.py`** — model builders. `layer_plan` combines the parametrisation with the architecture (and
also returns each layer's rule at the base width, `ref_rule`, which fixes the frozen quantiser grid).
`build_mlp` (plain / tapered MLP, `MLP`) and `build_resmlp` (pre-activation residual MLP with optional
depth-μP, `ResMLP`) return `(model, layer_info)`. `model(x, return_hidden=True)` also returns every
layer's pre-activations, and `model.layer_inputs(x, hidden)` the true input of every dense layer
(for `ResMLP` the activation of the residual stream). `build_resmlp` does not implement calibrated
ranges, `--norm rms`, `--no-bias` or `--hidden-dims`; `hpt.train` rejects these with `--arch resmlp`
(and `--precision hgq`, which only builds plain MLPs). Depth-μP (`--depth-scaling sqrt`) only rescales
the block LRs and keeps the arm's init distribution and bias init; `auto_epoch` scales are computed
at build in both builders, before the compiled train step is traced. With `--norm rms`,
`model(x, return_hidden=True, return_dense_outputs=True)` also returns the raw dense outputs (before
the norm).

**`quant.py`** — quantiser configuration. `layer_quantizers(precision, role, scale_mode, sigma_ref,
…)` returns the kernel and bias quantisers of one layer, `act_quantizer` the quantised ReLU,
`input_quantizer` the BitNet input quantiser. `WeightQuantizer` wraps a unit-format QKeras quantiser
as `s * Q(W / s)` with a frozen power-of-two scale (`scale_mode latent`) or QKeras auto scales
(`auto`, and the side-study variants `auto_float`, `auto_tensor`, `auto_epoch`), and extracts integer
codes for transition rates.

**`bitnet.py`** — TensorFlow port of the benchmark's PyTorch `BitLinear` / `BitLinear158b`: binary or
ternary weights with scale β = mean|W| (Q1.7-rounded, at least one step 2⁻⁷), a per-sample 8-bit
absmax input quantiser, and the ablations `*_float`, `*_noact`, `*_frozen`. Called through `quant.py`.

**`hgq_layers.py`** — HGQ 0.2.6 (`--precision hgq`). `ScaledHDense` is HGQ's `HDense` with the rule's
init and forward multiplier; `build_hgq_mlp` builds the functional HGQ model with a width-scaled BOPs
penalty β·(d_base/D)^e and wraps it in `HGQMLP`, which mimics the `MLP` interface.

**`data.py`** — downloads OpenML 42468 (830k jets, 16 features, 5 classes), makes the stratified
70/10/20 split, standardises with train-split statistics and saves `data/jets_hlf.npz`
(`python -m hpt.data`). `load(path)` returns a dict of arrays.

**`train.py`** — the CLI for one run (see below). Also exports `CONFIG_KEYS`, `parse_args`, `run_id`
and `build_model`, which the sweep generators, analysis scripts and HLS tools import.

**`diagnostics.py`** — `--diag`: an eager training step that additionally records per-variable
gradient / update sizes and per-layer activation sizes (of the true layer inputs, also for
`--arch resmlp`), quantiser scales and code-flip fractions at a few diagnostic steps (stored in
`history["diag"]`). Gradients dL/dz are taken at the raw dense output, so with `--norm rms` they
include the norm's Jacobian.

**`coord_check.py`** — coordinate checks (`python -m hpt.coord_check`): per-layer RMS of Δz, ΔW and
gradients vs width over the first Adam steps, one figure per metric in `plots/coord_check_v2/`.
`--depth` sets the number of hidden layers (default 3); arms other than `sp`, `sp_sqrtD`, `mup`,
`umup` need an explicit LR (`--eta0 arm=value,...`).

HLS / fixed-point modules (documented in `docs/hls_pipeline.md`):

- **`hls_export.py`** — rebuilds a trained model and exports it to Keras / hls4ml.
- **`fixed_emu.py`** — bit-accurate NumPy/C fixed-point emulator of the exported network.
- **`hls_eval.py`** — CLI that compares the Python model with its HLS / fixed-point emulation.

## Data flow of one run

```
python -m hpt.train --arm mup --width 256 --precision fixed4 --eta0 0.008 ...
  │
  ├─ parse_args → cfg = {k: args.k for k in CONFIG_KEYS} → run_id(cfg)
  │     (skip if results/<sweep>/<run_id>.json exists, unless --force)
  ├─ data.load(--data)                         standardised train / val / test arrays
  ├─ build_model(args)
  │     model.layer_plan → parametrization.get_tensor_rule   one TensorRule (+ ref_rule) per layer
  │     model.build_mlp / build_resmlp                         ScaledQDense(rule, quantisers from quant.py)
  │     (or hgq_layers.build_hgq_mlp for --precision hgq)
  ├─ group variables by v.lr_mult → one Adam per group, LR = eta0 * lr_mult * lr_factor(step)
  │     (5 % linear warm-up, cosine decay to 10 % by default; Adam ε = 1e-14)
  ├─ train: per epoch shuffle, compiled train_step (or diagnostics.make_diag_step at --diag steps),
  │     validation loss / accuracy / AUC at each epoch end, transition rates in short windows
  └─ write results/<sweep>/<run_id>.json   (config, layer rules, history, final / best metrics,
        transition rates, final scale statistics, optional test metrics), atomically via a temp file
```

## Run ids

A run is identified by the values of the arguments in `train.CONFIG_KEYS`. `run_id(cfg)` returns a
readable prefix plus a hash:

```
mup_D256_L3_fixed4_latent_lr0.008_s0_<sha1[:8]>
```

- The prefix contains arm, width (`D`), depth (`L`; for `--arch resmlp` it is `R<depth><depth_scaling>`),
  precision, scale mode, `eta0` (`%.4g`) and seed.
- The hash is the first 8 hex digits of SHA-1 of the JSON-serialised config (sorted keys).
- Keys listed in `train.HASH_OMIT_DEFAULTS` are dropped from the hashed dict when they have their
  default value (or `None`). Options added later therefore do not change the ids of earlier runs.
  Note that the omitted default of `mup_readout` is `"legacy"` (the v1 behaviour), while the CLI
  default is `"base"`, so every v2 run hashes `mup_readout`.
- Changing `CONFIG_KEYS`, `HASH_OMIT_DEFAULTS` or a CLI default changes run ids and breaks the link
  to existing results (sweep generation skips runs whose JSON already exists).

## Key CLI options of `python -m hpt.train`

| topic | options |
|---|---|
| model / width | `--arm` (required; see `parametrization.ARMS`), `--width` (required), `--depth` (3), `--arch mlp\|resmlp`, `--hidden-dims "64,32,32"` (tapered net scaled to `--width`), `--d-base` (64), `--no-bias`, `--norm none\|rms` (`--hidden-dims`, `--no-bias`, `--norm rms`: MLP only) |
| parametrisation ablations | `--mup-readout base\|legacy`, `--umup-input-lr const\|fan_out`, `--readout-zero-init`, `--hidden-lr-exp` (μP hidden LR exponent), `--depth-scaling none\|sqrt`, `--depth-base` |
| precision | `--precision fp32\|fixed8\|fixed6\|fixed4\|fixed3\|fixed2\|ternary\|binary\|bitnet_*\|hgq`, `--scale-mode latent\|auto\|auto_float\|auto_tensor\|auto_epoch`, `--latent-scale init\|unit` |
| calibrated ranges | `--range-mode init\|calib`, `--calib-file`, `--calib-dir`, `--calib-width`, `--calib-what all\|weights`, `--calib-rule mse\|max`, `--save-calib` (MLP only) |
| HGQ | `--hgq-beta` (3e-6), `--hgq-beta-exp`, `--hgq-bw-lr-mult` |
| optimiser / schedule | `--eta0` (required), `--adam-eps` (1e-14), `--epochs` (15), `--max-steps`, `--batch-size` (1024), `--schedule warmup_cosine\|constant\|cosine`, `--warmup-frac` (0.05), `--final-lr-frac` (0.1), `--weight-decay` |
| task / data | `--task multiclass\|qg_vs_wzt`, `--data`, `--seed` |
| measurements | `--evals-per-epoch`, `--eval-test`, `--tr-window` (20; a shorter run has one window from step 0), `--diag` |
| output | `--sweep` (results sub-folder), `--out-dir`, `--tag`, `--save-model`, `--force`, `--threads` (or `HPT_THREADS`) |

## Example

```bash
python -m hpt.data                                    # once: download and split the dataset
python -m hpt.train --arm umup --width 512 --precision fixed4 --scale-mode latent \
    --eta0 0.2 --seed 0 --epochs 15 --eval-test --sweep mysweep
# -> results/mysweep/umup_D512_L3_fixed4_latent_lr0.2_s0_<hash>.json
```

```python
from hpt.model import build_mlp
model, layer_info = build_mlp("mup", width=256, precision="fixed4", scale_mode="latent")
for layer in model.dense_layers:
    print(layer.name, layer.rule.init_std, layer.rule.multiplier, layer.kernel.lr_mult)
```
