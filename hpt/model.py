"""Model builders under a given parametrisation arm and precision.

mlp:    16 -> D -> ... -> D -> 5            (depth = number of hidden layers, depth-1 D x D matrices)
resmlp: 16 -> D, then `depth` residual blocks  h <- h + a_L * W phi(h),  readout W_out phi(h) -> 5
        (pre-activation blocks, one D x D matrix each; Tensor Programs VI style). With
        depth_scaling="sqrt" (depth-muP for Adam / u-muP residual rule) the block multiplier and the
        block LR are both scaled by sqrt(depth_base / depth).
"""
import math

import tensorflow as tf

from .layers import ScaledQDense
from .parametrization import get_tensor_rule, layer_shapes, scaled_hidden_dims, tapered_shapes
from .quant import act_quantizer, input_quantizer, layer_quantizers


class MLP(tf.keras.Model):
    """norm="rms": non-trainable RMS normalisation (unit RMS per sample) of every non-output
    pre-activation, before the activation (u-muP paper prerequisite: normalisation without
    trainable parameters)."""

    def __init__(self, dense_layers, act_qs=None, norm="none", **kwargs):
        super().__init__(**kwargs)
        self.dense_layers = dense_layers
        self.act_qs = act_qs or [None] * (len(dense_layers) - 1)
        self.norm = norm

    def _act(self, h, i):
        q = self.act_qs[i]
        return tf.nn.relu(h) if q is None else q(h)

    def call(self, x, return_hidden=False):
        pre = []
        h = x
        last = len(self.dense_layers) - 1
        for i, layer in enumerate(self.dense_layers):
            z = layer(h)
            if self.norm == "rms" and i < last:
                z = z * tf.math.rsqrt(tf.reduce_mean(tf.square(z), axis=-1, keepdims=True) + 1e-6)
            pre.append(z)
            h = self._act(z, i) if i < last else z
        return (h, pre) if return_hidden else h


class ResMLP(tf.keras.Model):
    """dense_layers = [input, block_1 .. block_L, output]; act_qs has L+1 entries (block inputs, readout)."""

    def __init__(self, dense_layers, act_qs, branch_mult, **kwargs):
        super().__init__(**kwargs)
        self.dense_layers = dense_layers
        self.act_qs = act_qs
        self.branch_mult = branch_mult

    def _act(self, h, i):
        q = self.act_qs[i]
        return tf.nn.relu(h) if q is None else q(h)

    def call(self, x, return_hidden=False):
        h = self.dense_layers[0](x)
        pre = [h]
        blocks = self.dense_layers[1:-1]
        for i, blk in enumerate(blocks):
            z = blk(self._act(h, i))
            pre.append(z)
            h = h + self.branch_mult * z
        out = self.dense_layers[-1](self._act(h, len(blocks)))
        pre.append(out)
        return (out, pre) if return_hidden else out


def build_resmlp(arm, width, depth=2, precision="fp32", scale_mode="latent", d_base=64, seed=0,
                 n_in=16, n_out=5, umup_input_lr="const", depth_scaling="none", depth_base=2,
                 mup_readout="base"):
    from .parametrization import TensorRule
    f = math.sqrt(depth_base / depth) if depth_scaling == "sqrt" else 1.0
    shapes = [("input", n_in, width)] + [("hidden", width, width)] * depth + [("output", width, n_out)]
    layers, info, act_qs = [], [], []
    for i, (role, fan_in, fan_out) in enumerate(shapes):
        rule = get_tensor_rule(arm, role, fan_in, fan_out, width, d_base, umup_input_lr,
                               mup_readout=mup_readout)
        if role == "hidden" and f != 1.0:   # depth-muP: LR of block weights x sqrt(L_base/L)
            rule = TensorRule(rule.init_std, rule.multiplier, rule.lr_mult * f, rule.bias_lr_mult * f)
        ref_fan_in = fan_in if role == "input" else d_base
        ref_rule = get_tensor_rule(arm, role, ref_fan_in, fan_out if role == "output" else d_base,
                                   d_base, d_base, umup_input_lr)
        kq, bq = layer_quantizers(precision, role, scale_mode, ref_rule.init_std, None, rule=rule)
        layers.append(ScaledQDense(fan_out, rule, kq, bq, role=role, seed=seed * 1000 + i,
                                   name=f"dense_{i}_{role}"))
        info.append({"role": role, "fan_in": fan_in, "fan_out": fan_out, **rule.as_dict(),
                     "branch_mult": f if role == "hidden" else None,
                     "kernel_quantizer": kq.describe() if kq else None, "bias_s": bq.s if bq else None})
    act_qs = [act_quantizer(precision) for _ in range(depth + 1)]
    model = ResMLP(layers, act_qs, f)
    model.build((None, n_in))
    return model, info


def layer_plan(arm, width, depth=3, d_base=64, hidden_dims="", n_in=16, n_out=5,
               umup_input_lr="const", readout_zero_init=False, mup_readout="base",
               hidden_lr_exp=1.0):
    """[(role, fan_in, fan_out, rule, ref_rule), ...] of an MLP. ref_rule: the same tensor at the base
    width (the latent quantiser grid is frozen there).

    hidden_dims: "" (uniform width x depth) or a base architecture such as "64,32,32", scaled so that
    the first hidden layer has `width` units (width multiplier width/64). Each layer's own width and
    base width enter the parametrisation, so muP == SP at width == d_base."""
    if hidden_dims:
        shapes = tapered_shapes(scaled_hidden_dims(hidden_dims, width), n_in, n_out)
        base_shapes = tapered_shapes(scaled_hidden_dims(hidden_dims, d_base), n_in, n_out)
    else:
        shapes = layer_shapes(width, depth, n_in, n_out)
        base_shapes = None
    plan = []
    for i, (role, fan_in, fan_out) in enumerate(shapes):
        if base_shapes is None:
            lw, lb = width, d_base
            ref_fan_in = fan_in if role == "input" else d_base
            ref_fan_out = fan_out if role == "output" else d_base
        else:   # per-layer width and base width of the tapered net
            _, bfi, bfo = base_shapes[i]
            lw, lb = (fan_out, bfo) if role == "input" else (fan_in, bfi)
            ref_fan_in, ref_fan_out = bfi, bfo
        rule = get_tensor_rule(arm, role, fan_in, fan_out, lw, lb, umup_input_lr,
                               readout_zero_init, mup_readout=mup_readout,
                               hidden_lr_exp=hidden_lr_exp)
        ref_rule = get_tensor_rule(arm, role, ref_fan_in, ref_fan_out, lb, lb, umup_input_lr,
                                   readout_zero_init=False)
        plan.append((role, fan_in, fan_out, rule, ref_rule))
    return plan


def build_mlp(arm, width, depth=3, precision="fp32", scale_mode="latent", d_base=64, seed=0,
              n_in=16, n_out=5, umup_input_lr="const", readout_zero_init=False, calib=None,
              mup_readout="base", norm="none", use_bias=True, hidden_dims="", hidden_lr_exp=1.0,
              latent_scale="init"):
    """calib: optional list (one per dense layer) of {"kernel", "bias", "acts"} from a trained FP32
    model at d_base; fixes the quantiser ranges ("range_mode calib"). None -> init-based ranges.
    hidden_dims: see layer_plan."""
    layers, info, act_qs = [], [], []
    for i, (role, fan_in, fan_out, rule, ref_rule) in enumerate(layer_plan(
            arm, width, depth, d_base, hidden_dims, n_in, n_out, umup_input_lr, readout_zero_init,
            mup_readout, hidden_lr_exp)):
        lc = None if calib is None else calib[i]
        kq, bq = layer_quantizers(precision, role, scale_mode, ref_rule.init_std, lc, latent_scale,
                                  rule=rule)
        if role != "output":
            act_qs.append(act_quantizer(precision, None if lc is None else lc.get("acts"), latent_scale))
        layers.append(ScaledQDense(fan_out, rule, kq, bq if use_bias else None, role=role,
                                   seed=seed * 1000 + i, name=f"dense_{i}_{role}", use_bias=use_bias,
                                   input_quantizer=input_quantizer(precision)))
        info.append({"role": role, "fan_in": fan_in, "fan_out": fan_out, **rule.as_dict(),
                     "kernel_quantizer": kq.describe() if kq else None,
                     "bias_s": bq.s if (bq and use_bias) else None,
                     "act_s": act_qs[-1].s if role != "output" and act_qs[-1] is not None else None})
    model = MLP(layers, act_qs, norm=norm)
    model.build((None, n_in))
    refresh_epoch_scales(model)
    return model, info


def refresh_epoch_scales(model):
    """Recompute the frozen per-channel scales of "auto_epoch" weight quantisers (at build and at
    every epoch start)."""
    for l in model.dense_layers:
        kq = getattr(l, "kernel_quantizer", None)
        if getattr(kq, "scale_mode", None) == "auto_epoch":
            kq.refresh(l.kernel)
