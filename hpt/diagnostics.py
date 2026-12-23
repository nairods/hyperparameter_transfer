"""Per-step training diagnostics (hpt.train --diag): sizes of gradients, Adam updates, quantiser
scales and activations, per trainable variable and per layer, for scaling plots vs width.

Recorded at diagnostic steps (steps 0-9, the first step after epochs 1 and 5, and the last step):
  per trainable variable: kind (kernel / bias / kernel_bw / activation_bw / other), layer index,
      RMS of value, gradient and update (value after - before the step), relative update
  per dense layer: RMS of the layer input h, of dL/dh and (MLP / ResMLP) of dL/dz, where h is
      the true input of the layer (ResMLP: act of the residual stream, see ResMLP.layer_inputs);
      quantiser scale (QKeras auto scale mean and its relative change in this step, BitNet beta,
      HGQ mean kernel bit-width) and the fraction of quantised weights whose code changed

hpt.train calls ``make_diag_step`` once and then uses the returned eager ``step`` function instead
of its compiled train step at the diagnostic steps; the records end up in the result JSON under
history["diag"]. The quantities are the ones of docs/derivations.md section 5 (grid motion,
code-flip fractions, update sizes).
"""
import numpy as np
import tensorflow as tf


def rms(x):
    """Root mean square of an array-like (float64); NaN for an empty array."""
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(np.square(x)))) if x.size else float("nan")


def var_kind(v):
    """Kind of a trainable variable from its name: kernel, bias, kernel_bw, activation_bw or other."""
    short_name = v.name.split("/")[-1].split(":")[0]
    # the *_bw names are tested first because "kernel_bw" also starts with "kernel"
    for kind in ("kernel_bw", "activation_bw", "kernel", "bias"):
        if short_name.startswith(kind):
            return kind
    return "other"


def var_layer(v, dense_layers):
    """Index of the dense layer that owns variable v, or -1 if none does."""
    for i, layer in enumerate(dense_layers):
        if any(v is w for w in layer.trainable_variables):
            return i
    return -1          # e.g. HGQ's input HQuantize


def quantiser_scale(layer):
    """Current scale of a layer's weight quantiser: QKeras auto scale (mean over channels), BitNet
    beta, or None. Calls the quantiser, so it reflects the current kernel."""
    kernel_quantizer = getattr(layer, "kernel_quantizer", None)
    if kernel_quantizer is None:
        return None
    if hasattr(kernel_quantizer, "_beta"):                     # BitNet
        return np.atleast_1d(float(kernel_quantizer._beta(layer.kernel)))
    unit_quantizer = getattr(kernel_quantizer, "q", None)      # hpt WeightQuantizer (QKeras inside)
    if getattr(kernel_quantizer, "epoch_scale", None) is not None:   # auto_epoch: frozen scale
        return kernel_quantizer.epoch_scale.numpy().astype(np.float64).ravel()
    if unit_quantizer is not None and getattr(kernel_quantizer, "scale_mode", "") != "latent":
        kernel_quantizer(layer.kernel)       # QKeras stores the scale of the last call on q.scale
        scale = getattr(unit_quantizer, "scale", None)
        if scale is not None:
            return np.asarray(scale, dtype=np.float64).ravel() * kernel_quantizer.s
    if unit_quantizer is not None:
        return np.atleast_1d(float(kernel_quantizer.s))        # fixed latent scale
    return None


def layer_bits(layer):
    """Mean trainable kernel bit-width of an HGQ layer; None for other layers."""
    return layer.kernel_bits_mean() if hasattr(layer, "kernel_bits_mean") else None


def make_diag_step(model, group_list, loss_fn, hgq, weight_decay, kernels):
    """Eager training step with the same update as hpt.train's train_step, plus measurements.

    Args:
        model: MLP / ResMLP / HGQMLP. group_list: [(Adam optimizer, base LR, [variables]), ...] as
            built by hpt.train. loss_fn(y, logits): task loss. hgq: add model.losses (BOPs) and pass
            training=True. weight_decay / kernels: decoupled weight decay as in hpt.train.
    Returns:
        step(x, y, lr_factor_t) -> (loss, {"vars": [...], "layers": [...]}).
    """
    dense_layers = model.dense_layers
    all_vars = [v for _, _, vs in group_list for v in vs]
    var_meta = [(var_kind(v), var_layer(v, dense_layers)) for v in all_vars]
    # MLP / ResMLP (hidden = dense-layer outputs, layer inputs from model.layer_inputs); HGQMLP has none
    has_act = hasattr(model, "layer_inputs")
    # with an RMS norm the MLP's hidden list holds the normalised z; dL/dz is taken at the raw dense
    # output instead, so that the gradients include the norm's Jacobian
    rms_norm = getattr(model, "norm", "none") == "rms"

    def step(x, y, lr_factor_t):
        for opt, base_lr, _ in group_list:
            opt.learning_rate.assign(base_lr * lr_factor_t)
        values_before = [v.numpy() for v in all_vars]
        scales_before = [quantiser_scale(layer) for layer in dense_layers]
        codes_before = [layer.kernel_codes().numpy() if layer.kernel_quantizer is not None else None
                        for layer in dense_layers]
        with tf.GradientTape() as tape:
            if hgq:
                logits, hidden = model(x, training=True, return_hidden=True)
                grad_targets = hidden
            elif rms_norm:
                logits, hidden, grad_targets = model(x, return_hidden=True, return_dense_outputs=True)
            else:
                logits, hidden = model(x, return_hidden=True)
                grad_targets = hidden
            loss = loss_fn(y, logits)
            if hgq and model.losses:
                loss = loss + tf.add_n(model.losses)
        # gradients w.r.t. the variables and, in the same pass, w.r.t. the layer outputs
        grads = tape.gradient(loss, all_vars + list(grad_targets))
        g_vars, g_hidden = grads[:len(all_vars)], grads[len(all_vars):]
        offset = 0
        for opt, _, vs in group_list:
            opt.apply_gradients(zip(g_vars[offset:offset + len(vs)], vs))
            offset += len(vs)
        if weight_decay > 0:
            for k in kernels:
                k.assign(k * (1.0 - weight_decay * float(lr_factor_t)))
        rec_vars = []
        for (kind, layer_idx), v, value_before, grad in zip(var_meta, all_vars, values_before, g_vars):
            value_after = v.numpy()
            update = value_after - value_before
            rec_vars.append({"name": v.name, "kind": kind, "layer": layer_idx, "val_rms": rms(value_before),
                             "grad_rms": rms(grad.numpy()) if grad is not None else float("nan"),
                             "upd_rms": rms(update), "rel_upd": rms(update) / max(rms(value_before), 1e-30)})
        rec_layers = []
        # true layer inputs h: plain MLP [x, act(z_1), ...]; ResMLP [x, act(h_0), act(h_1), ...] with
        # the residual stream h_i (not act(z_i), the branch output)
        layer_inputs = model.layer_inputs(x, hidden) if has_act else None
        for layer_idx, layer in enumerate(dense_layers):
            # layer input h: MLP / ResMLP from layer_inputs; HGQ: x, then the output of layer i-1
            if has_act:
                layer_input = layer_inputs[layer_idx].numpy()
            elif layer_idx == 0:
                layer_input = x.numpy()
            else:
                layer_input = hidden[layer_idx - 1].numpy()
            g_out = g_hidden[layer_idx]
            if has_act:   # g_out = dL/dz_i (gradient at the layer output); dL/dh_i = dL/dz_i (multiplier W_q)^T
                w_eff = layer.rule.multiplier * layer.quantized_kernel()
                grad_input = (g_out @ tf.transpose(w_eff)).numpy() if g_out is not None else None
                grad_pre = g_out.numpy() if g_out is not None else None
            else:         # HGQ: hidden are post-activation outputs, g_out = dL/dh_{i+1}
                grad_input = (g_hidden[layer_idx - 1].numpy()
                              if layer_idx > 0 and g_hidden[layer_idx - 1] is not None else None)
                grad_pre = None
            scale_after = quantiser_scale(layer)
            scale_before = scales_before[layer_idx]
            codes_after = layer.kernel_codes().numpy() if layer.kernel_quantizer is not None else None
            rec_layers.append({
                "layer": layer_idx, "role": getattr(layer, "role", None),
                "act_rms": rms(layer_input),
                "grad_act_rms": rms(grad_input) if grad_input is not None else None,
                "grad_pre_rms": rms(grad_pre) if grad_pre is not None else None,
                "scale_mean": float(np.mean(scale_after)) if scale_after is not None else None,
                "scale_rel_change": (rms(scale_after - scale_before) / max(rms(scale_before), 1e-30)
                                     if scale_after is not None and scale_before is not None
                                     and scale_after.shape == scale_before.shape
                                     else None),
                "code_change_frac": (float(np.mean(codes_after != codes_before[layer_idx]))
                                     if codes_after is not None and codes_before[layer_idx] is not None
                                     else None),
                "bits_mean": layer_bits(layer),
            })
        return float(loss), {"vars": rec_vars, "layers": rec_layers}

    return step
