"""Per-step training diagnostics (hpt.train --diag): sizes of gradients, Adam updates, quantiser
scales and activations, per trainable variable and per layer, for scaling plots vs width.

Recorded at diagnostic steps (steps 0-9, the first step after epochs 1 and 5, and the last step):
  per trainable variable: kind (kernel / bias / kernel_bw / activation_bw / other), layer index,
      RMS of value, gradient and update (value after - before the step), relative update
  per dense layer: RMS of the layer input h, of dL/dh and (plain MLP) of dL/dz;
      quantiser scale (QKeras auto scale mean and its relative change in this step, BitNet beta,
      HGQ mean kernel bit-width) and the fraction of quantised weights whose code changed
"""
import numpy as np
import tensorflow as tf


def rms(x):
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(np.square(x)))) if x.size else float("nan")


def var_kind(v):
    n = v.name.split("/")[-1].split(":")[0]
    for k in ("kernel_bw", "activation_bw", "kernel", "bias"):
        if n.startswith(k):
            return k
    return "other"


def var_layer(v, dense_layers):
    for i, l in enumerate(dense_layers):
        if any(v is w for w in l.trainable_variables):
            return i
    return -1          # e.g. HGQ's input HQuantize


def quantiser_scale(layer):
    """Current scale of a layer's weight quantiser: QKeras auto scale (mean over channels), BitNet
    beta, or None. Calls the quantiser, so it reflects the current kernel."""
    kq = getattr(layer, "kernel_quantizer", None)
    if kq is None:
        return None
    if hasattr(kq, "_beta"):                                   # BitNet
        return np.atleast_1d(float(kq._beta(layer.kernel)))
    q = getattr(kq, "q", None)                                 # hpt WeightQuantizer (QKeras inside)
    if getattr(kq, "epoch_scale", None) is not None:           # auto_epoch: frozen scale
        return kq.epoch_scale.numpy().astype(np.float64).ravel()
    if q is not None and getattr(kq, "scale_mode", "") != "latent":
        kq(layer.kernel)
        s = getattr(q, "scale", None)
        if s is not None:
            return np.asarray(s, dtype=np.float64).ravel() * kq.s
    if q is not None:
        return np.atleast_1d(float(kq.s))                      # fixed latent scale
    return None


def layer_bits(layer):
    return layer.kernel_bits_mean() if hasattr(layer, "kernel_bits_mean") else None


def make_diag_step(model, group_list, loss_fn, hgq, weight_decay, kernels):
    """Eager training step with the same update as hpt.train's train_step, plus measurements."""
    dense = model.dense_layers
    all_vars = [v for _, _, vs in group_list for v in vs]
    meta = [(var_kind(v), var_layer(v, dense)) for v in all_vars]
    has_act = hasattr(model, "_act")

    def step(x, y, lr_factor_t):
        for opt, base_lr, _ in group_list:
            opt.learning_rate.assign(base_lr * lr_factor_t)
        before = [v.numpy() for v in all_vars]
        s_before = [quantiser_scale(l) for l in dense]
        c_before = [l.kernel_codes().numpy() if l.kernel_quantizer is not None else None for l in dense]
        with tf.GradientTape() as tape:
            logits, hid = model(x, training=True, return_hidden=True) if hgq else model(x, return_hidden=True)
            loss = loss_fn(y, logits)
            if hgq and model.losses:
                loss = loss + tf.add_n(model.losses)
        grads = tape.gradient(loss, all_vars + list(hid))
        g_vars, g_hid = grads[:len(all_vars)], grads[len(all_vars):]
        i = 0
        for opt, _, vs in group_list:
            opt.apply_gradients(zip(g_vars[i:i + len(vs)], vs))
            i += len(vs)
        if weight_decay > 0:
            for k in kernels:
                k.assign(k * (1.0 - weight_decay * float(lr_factor_t)))
        rec_vars = []
        for (kind, li), v, b, g in zip(meta, all_vars, before, g_vars):
            a = v.numpy()
            d = a - b
            rec_vars.append({"name": v.name, "kind": kind, "layer": li, "val_rms": rms(b),
                             "grad_rms": rms(g.numpy()) if g is not None else float("nan"),
                             "upd_rms": rms(d), "rel_upd": rms(d) / max(rms(b), 1e-30)})
        rec_layers = []
        for li, l in enumerate(dense):
            # layer input h: x for the first layer; plain MLP: act(z_{i-1}); HGQ: output of layer i-1
            if li == 0:
                h = x.numpy()
            elif has_act:
                h = model._act(hid[li - 1], li - 1).numpy()
            else:
                h = hid[li - 1].numpy()
            g_out = g_hid[li]
            if has_act:   # g_out = dL/dz_i ; dL/dh_i = dL/dz_i (multiplier W_q)^T
                w_eff = l.rule.multiplier * l.quantized_kernel()
                g_h = (g_out @ tf.transpose(w_eff)).numpy() if g_out is not None else None
                g_z = g_out.numpy() if g_out is not None else None
            else:         # HGQ: hid are post-activation outputs, g_out = dL/dh_{i+1}
                g_h = g_hid[li - 1].numpy() if li > 0 and g_hid[li - 1] is not None else None
                g_z = None
            s_after = quantiser_scale(l)
            sb = s_before[li]
            c_after = l.kernel_codes().numpy() if l.kernel_quantizer is not None else None
            rec_layers.append({
                "layer": li, "role": getattr(l, "role", None),
                "act_rms": rms(h), "grad_act_rms": rms(g_h) if g_h is not None else None,
                "grad_pre_rms": rms(g_z) if g_z is not None else None,
                "scale_mean": float(np.mean(s_after)) if s_after is not None else None,
                "scale_rel_change": (rms(s_after - sb) / max(rms(sb), 1e-30)
                                     if s_after is not None and sb is not None and s_after.shape == sb.shape
                                     else None),
                "code_change_frac": (float(np.mean(c_after != c_before[li]))
                                     if c_after is not None and c_before[li] is not None else None),
                "bits_mean": layer_bits(l),
            })
        return float(loss), {"vars": rec_vars, "layers": rec_layers}

    return step
