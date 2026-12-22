# Tests

pytest unit tests for the `hpt` package. Run them from the repository root, so that `hpt` and
`analysis` are importable:

```bash
python -m pytest -q tests                      # everything (~1-2 min on lxplus)
python -m pytest -q tests/test_bitnet.py       # BitNet port only
python -m pytest -q tests -k "run_id or keys"  # run-id stability tests only
```

**Environment.** The project environment (`environment.yml`: TensorFlow 2.14, QKeras, HGQ 0.2.6).
Some tests need extra pieces:

- `data/jets_hlf.npz` (`python -m hpt.data`) for the short training runs
  (`test_binary_task_smoke`, `test_diag_keeps_run_ids_and_records`, `test_auto_epoch_trains_and_refreshes`);
- `hls4ml` for `test_hls_export_exact_and_emulator` (skipped when it is not installed);
- `g++` for the fixed-point emulator kernel (`test_fixed_emu_c_kernel_matches_numpy`).

On lxplus with the `fb-keras2` env, pytest is not installed in the env itself. Install it into a
scratch directory and put that on `PYTHONPATH`:

```bash
pip install --target /tmp/$USER/pytest_pkgs pytest
PYTHONPATH=/tmp/$USER/pytest_pkgs python -m pytest -q tests -p no:cacheprovider
```

(`-p no:cacheprovider` avoids writing `.pytest_cache` into the checkout on EOS.)

## What is covered

### `test_hpt.py`

| group | tests | what they check |
|---|---|---|
| parametrisation rules | `test_mup_equals_sp_at_base_width`, `test_effective_update_scaling`, `test_preactivation_rms_width_independent`, `test_mup_readout_scales_as_one_over_width`, `test_abc_symmetry_arms_are_exactly_equivalent`, `test_resmlp_depth_scaling`, `test_hidden_lr_exp` | muP == SP at the base width; muP / u-muP effective update and init scales; width-independent pre-activations; v2 readout ~1/D; `mup_u` / `umup_m` follow the same trajectory as `mup` / `umup`; depth-muP multipliers; hidden LR exponent gamma |
| standard arms, tapered nets | `test_std_arms_init`, `test_existing_arms_init_unchanged`, `test_tapered_net_and_mup_equals_sp_at_base` | framework-default inits (Keras lecun / glorot, PyTorch); `hidden_dims` scaling |
| quantisers | `test_ste_gradient_passes`, `test_codes_are_exact`, `test_po2_scale_tracks_sigma`, `test_calibrated_weight_formats`, `test_auto_scale_variants`, `test_latent_scale_unit_is_standard_qkeras` | straight-through gradients; integer codes reproduce the quantised weights; power-of-two scale choice; re-picked formats; `auto_epoch` / `auto_tensor` / `auto_float`; bit-equality with plain QKeras |
| training | `test_group_lrs_applied`, `test_auc_scores`, `test_schedules`, `test_rms_norm_and_weight_decay_and_no_bias`, `test_binary_task_smoke`, `test_auto_epoch_trains_and_refreshes`, `test_diag_keeps_run_ids_and_records` | per-group Adam LRs; AUC; LR schedules; RMS norm / no bias; short end-to-end runs and `--diag` records |
| **run-id stability** | `test_run_id_backward_compatible`, `test_new_keys_keep_run_ids`, `test_v2_settings_change_run_ids_but_v1_ids_stay`, `test_side_project_keys_keep_run_ids`, `test_hgq_beta_width_scaling_and_run_ids`, `test_hls_keys_keep_run_ids` (and the run-id parts of others) | every option added after the first sweeps leaves existing run ids unchanged at its default and changes the id when set. This matters because `sweeps/make_sweep.py` skips runs by run id: a changed id would silently recompute (or orphan) finished results. Add such a test for every new `hpt.train` option that enters `CONFIG_KEYS`. |
| legacy HGQ | `test_hgq_multiplier_one_equals_plain_hdense`, `test_hgq_mup_multiplier_lr_and_bops` | the scaled HGQ layer equals HGQ's `HDense` at multiplier 1; muP multipliers and the BOPs penalty |
| BitNet ablations | `test_bitnet_ablation_precisions` | `bitnet_tern_frozen` (beta frozen at init), `bitnet_bin_noact` (no input quantiser) |
| docs | `test_derivations_rules_table_matches_code` | the rule table in `docs/derivations.md` matches the code (`python -m analysis.rules_table --check`) |
| hls4ml export / emulator | `test_exact_grid`, `test_hls_export_exact_and_emulator`, `test_fixed_emu_rounding_modes`, `test_fixed_emu_c_kernel_matches_numpy` | exact fixed-point types; the exported hls4ml model reproduces the Python model; the NumPy/C emulator matches hls4ml's compiled C++ and the `ap_fixed` rounding modes |

### `test_bitnet.py`: equivalence with the PyTorch reference

`hpt/bitnet.py` is a TensorFlow port of the BitNet layers (`BitLinear`, binary; `BitLinear158b`,
ternary) of the fastml_large_benchmark PyTorch code. `test_bitnet_matches_torch` loads the
PyTorch weights of a 16-64-32-32-1 MLP into the TF model and compares the output, the input /
kernel / bias gradients and every layer's weight scale beta, for the four variants binary /
ternary x Q1.7-rounded / float beta. `test_bitnet_codes` checks that the integer weight codes are
{-1, 0, 1} / {-1, 1}, and `test_existing_precisions_get_no_input_quantizer` that only BitNet
precisions quantise layer inputs.

The reference values are in `tests/data/bitnet_ref.npz` (committed), so the test needs only
TensorFlow. They were produced by `tests/make_bitnet_ref.py`, which needs PyTorch and the
benchmark repository:

```bash
# in an environment with torch (fb-torch on lxplus)
python tests/make_bitnet_ref.py /path/to/fastml_large_benchmark   # -> tests/data/bitnet_ref.npz
```

Regenerate it only if the reference PyTorch layers change.
