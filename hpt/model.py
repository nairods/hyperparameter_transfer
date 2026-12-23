"""Model builders under a given parametrisation arm and precision.

mlp:    16 -> D -> ... -> D -> 5            (depth = number of hidden layers, depth-1 D x D matrices)
resmlp: 16 -> D, then `depth` residual blocks  h <- h + a_L * W phi(h),  readout W_out phi(h) -> 5
        (pre-activation blocks, one D x D matrix each; Tensor Programs VI style). With
        depth_scaling="sqrt" (depth-muP for Adam / u-muP residual rule) the block multiplier and the
        block LR are both scaled by sqrt(depth_base / depth).

Pipeline: ``layer_plan`` asks ``hpt.parametrization`` for one TensorRule per layer (plus the same
layer's rule at the base width, ``ref_rule``, which fixes the frozen quantiser grid);
``build_mlp`` / ``build_resmlp`` combine each rule with the quantisers of ``hpt.quant`` into a
``ScaledQDense`` and wrap the layers in ``MLP`` / ``ResMLP``. Both builders return
``(model, layer_info)``, where layer_info is a list of per-layer dicts stored in the result JSON.

Example:
    model, info = build_mlp("mup", width=256, precision="fixed4", scale_mode="latent")
    logits, pre_activations = model(x, return_hidden=True)
"""
import dataclasses
import math

import tensorflow as tf

from .layers import ScaledQDense
from .parametrization import get_tensor_rule, layer_shapes, scaled_hidden_dims, tapered_shapes
from .quant import act_quantizer, input_quantizer, layer_quantizers


class MLP(tf.keras.Model):
    """Plain MLP over a list of ScaledQDense layers.

    act_qs: one activation quantiser per hidden layer (None -> plain ReLU).
    call(x, return_hidden=True) returns (logits, [z_1, ..., z_L]) with the pre-activations of every
    layer (after the optional RMS norm), used by diagnostics, coordinate checks and calibration.
    call(x, return_hidden=True, return_dense_outputs=True) adds the raw dense-layer outputs (before
    the norm; the same tensors as z_i without norm): diagnostics take dL/dz at the layer output there.

    norm="rms": non-trainable RMS normalisation (unit RMS per sample) of every non-output
    pre-activation, before the activation (u-muP paper prerequisite: normalisation without
    trainable parameters)."""

    def __init__(self, dense_layers, act_qs=None, norm="none", **kwargs):
        super().__init__(**kwargs)
        self.dense_layers = dense_layers
        self.act_qs = act_qs or [None] * (len(dense_layers) - 1)
        self.norm = norm

    def _act(self, h, i):
        """Activation of hidden layer i: its quantised ReLU if it has one, plain ReLU otherwise."""
        quantizer = self.act_qs[i]
        return tf.nn.relu(h) if quantizer is None else quantizer(h)

    def layer_inputs(self, x, hidden):
        """Input of every dense layer, [x, act(z_1), ..., act(z_{L-1})], from x and the hidden list
        of call(x, return_hidden=True) (before any BitNet input quantiser; used by diagnostics)."""
        return [x] + [self._act(z, i) for i, z in enumerate(hidden[:-1])]

    def call(self, x, return_hidden=False, return_dense_outputs=False):
        pre_activations, dense_outputs = [], []
        h = x
        last_index = len(self.dense_layers) - 1
        for i, layer in enumerate(self.dense_layers):
            z = layer(h)
            dense_outputs.append(z)
            if self.norm == "rms" and i < last_index:
                z = z * tf.math.rsqrt(tf.reduce_mean(tf.square(z), axis=-1, keepdims=True) + 1e-6)
            pre_activations.append(z)
            h = self._act(z, i) if i < last_index else z     # the readout has no activation
        if return_dense_outputs:
            return h, pre_activations, dense_outputs
        return (h, pre_activations) if return_hidden else h


class ResMLP(tf.keras.Model):
    """dense_layers = [input, block_1 .. block_L, output]; act_qs has L+1 entries (block inputs, readout).

    branch_mult: residual-branch multiplier a_L (1, or sqrt(depth_base / depth) under depth-muP).
    call(x, return_hidden=True) returns (logits, [h_0, z_1, ..., z_L, logits]): the input layer's
    output, every block's branch output (before branch_mult) and the logits.
    """

    def __init__(self, dense_layers, act_qs, branch_mult, **kwargs):
        super().__init__(**kwargs)
        self.dense_layers = dense_layers
        self.act_qs = act_qs
        self.branch_mult = branch_mult

    def _act(self, h, i):
        """Activation before block i (i = L: before the readout); quantised ReLU if configured."""
        quantizer = self.act_qs[i]
        return tf.nn.relu(h) if quantizer is None else quantizer(h)

    def layer_inputs(self, x, hidden):
        """Input of every dense layer, [x, act(h_0), act(h_1), ..., act(h_L)], from x and the hidden
        list of call(x, return_hidden=True). The residual stream h_i = h_{i-1} + branch_mult * z_i
        is rebuilt with the same operations as in call, so the values are identical (the input of
        block i + 1 and of the readout is act(h_i), not act(z_i))."""
        h = hidden[0]
        inputs = [x, self._act(h, 0)]
        for i, z in enumerate(hidden[1:-1], start=1):
            h = h + self.branch_mult * z
            inputs.append(self._act(h, i))
        return inputs

    def call(self, x, return_hidden=False):
        h = self.dense_layers[0](x)
        pre_activations = [h]
        blocks = self.dense_layers[1:-1]
        for i, block in enumerate(blocks):
            z = block(self._act(h, i))        # pre-activation residual block
            pre_activations.append(z)
            h = h + self.branch_mult * z
        out = self.dense_layers[-1](self._act(h, len(blocks)))
        pre_activations.append(out)
        return (out, pre_activations) if return_hidden else out


def build_resmlp(arm, width, depth=2, precision="fp32", scale_mode="latent", d_base=64, seed=0,
                 n_in=16, n_out=5, umup_input_lr="const", depth_scaling="none", depth_base=2,
                 mup_readout="base", readout_zero_init=False, hidden_lr_exp=1.0, latent_scale="init"):
    """Residual MLP with `depth` blocks of width `width`. Returns (ResMLP, layer_info).

    depth_scaling "sqrt": depth-muP, branch multiplier and block LR x sqrt(depth_base / depth).
    umup_input_lr / mup_readout / readout_zero_init / hidden_lr_exp: as in build_mlp (the hidden
    rule applies to the block matrices). precision / scale_mode / latent_scale: see hpt.quant; BitNet
    precisions also quantise every layer's input, as in build_mlp.
    Not implemented here (hpt.train rejects them for --arch resmlp): calibrated quantiser ranges
    (range_mode calib), RMS norm, layers without bias, tapered hidden_dims.
    """
    # depth-muP factor a_L: L branches of size a_L add up to sqrt(L) * a_L at init and L * a_L^2 in
    # training (the block LR is scaled too), so a_L = sqrt(L_base / L) keeps both depth-independent
    depth_factor = math.sqrt(depth_base / depth) if depth_scaling == "sqrt" else 1.0
    shapes = [("input", n_in, width)] + [("hidden", width, width)] * depth + [("output", width, n_out)]
    layers, info, act_qs = [], [], []
    for i, (role, fan_in, fan_out) in enumerate(shapes):
        rule = get_tensor_rule(arm, role, fan_in, fan_out, width, d_base, umup_input_lr,
                               readout_zero_init, mup_readout=mup_readout, hidden_lr_exp=hidden_lr_exp)
        if role == "hidden" and depth_factor != 1.0:   # depth-muP: LR of block weights x sqrt(L_base/L)
            # dataclasses.replace keeps every other field (init distribution, bias init) of the arm
            rule = dataclasses.replace(rule, lr_mult=rule.lr_mult * depth_factor,
                                       bias_lr_mult=rule.bias_lr_mult * depth_factor)
        # the same tensor at the base width: its init std fixes the frozen ("latent") quantiser grid
        ref_fan_in = fan_in if role == "input" else d_base
        ref_rule = get_tensor_rule(arm, role, ref_fan_in, fan_out if role == "output" else d_base,
                                   d_base, d_base, umup_input_lr)
        kernel_quantizer, bias_quantizer = layer_quantizers(precision, role, scale_mode,
                                                            ref_rule.init_std, None, latent_scale,
                                                            rule=rule)
        layers.append(ScaledQDense(fan_out, rule, kernel_quantizer, bias_quantizer, role=role,
                                   seed=seed * 1000 + i, name=f"dense_{i}_{role}",
                                   input_quantizer=input_quantizer(precision)))
        info.append({"role": role, "fan_in": fan_in, "fan_out": fan_out, **rule.as_dict(),
                     "branch_mult": depth_factor if role == "hidden" else None,
                     "kernel_quantizer": kernel_quantizer.describe() if kernel_quantizer else None,
                     "bias_s": bias_quantizer.s if bias_quantizer else None})
    act_qs = [act_quantizer(precision, None, latent_scale) for _ in range(depth + 1)]
    model = ResMLP(layers, act_qs, depth_factor)
    model.build((None, n_in))
    # auto_epoch scales must exist before the compiled train step is traced (as in build_mlp);
    # otherwise the traced graph keeps the live auto scale for the whole run
    refresh_epoch_scales(model)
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
            layer_width, layer_base_width = width, d_base
            ref_fan_in = fan_in if role == "input" else d_base
            ref_fan_out = fan_out if role == "output" else d_base
        else:   # per-layer width and base width of the tapered net
            _, base_fan_in, base_fan_out = base_shapes[i]
            # the width-like dimension: fan_out for the input layer, fan_in for all others
            layer_width, layer_base_width = ((fan_out, base_fan_out) if role == "input"
                                             else (fan_in, base_fan_in))
            ref_fan_in, ref_fan_out = base_fan_in, base_fan_out
        rule = get_tensor_rule(arm, role, fan_in, fan_out, layer_width, layer_base_width, umup_input_lr,
                               readout_zero_init, mup_readout=mup_readout,
                               hidden_lr_exp=hidden_lr_exp)
        ref_rule = get_tensor_rule(arm, role, ref_fan_in, ref_fan_out, layer_base_width,
                                   layer_base_width, umup_input_lr, readout_zero_init=False)
        plan.append((role, fan_in, fan_out, rule, ref_rule))
    return plan


def build_mlp(arm, width, depth=3, precision="fp32", scale_mode="latent", d_base=64, seed=0,
              n_in=16, n_out=5, umup_input_lr="const", readout_zero_init=False, calib=None,
              mup_readout="base", norm="none", use_bias=True, hidden_dims="", hidden_lr_exp=1.0,
              latent_scale="init"):
    """Build the MLP of one run. Returns (MLP, layer_info).

    arm / width / depth / d_base / umup_input_lr / readout_zero_init / mup_readout / hidden_lr_exp:
        see hpt.parametrization.get_tensor_rule and layer_plan.
    precision / scale_mode / latent_scale: see hpt.quant (precision "fp32" -> no quantisers).
    seed: layer i is initialised with seed * 1000 + i.
    calib: optional list (one per dense layer) of {"kernel", "bias", "acts"} from a trained FP32
        model at d_base; fixes the quantiser ranges ("range_mode calib"). None -> init-based ranges.
    norm: "none" or "rms" (see MLP). use_bias: False -> layers without biases.
    hidden_dims: see layer_plan."""
    layers, info, act_qs = [], [], []
    for i, (role, fan_in, fan_out, rule, ref_rule) in enumerate(layer_plan(
            arm, width, depth, d_base, hidden_dims, n_in, n_out, umup_input_lr, readout_zero_init,
            mup_readout, hidden_lr_exp)):
        layer_calib = None if calib is None else calib[i]
        kernel_quantizer, bias_quantizer = layer_quantizers(precision, role, scale_mode,
                                                            ref_rule.init_std, layer_calib,
                                                            latent_scale, rule=rule)
        if role != "output":
            act_qs.append(act_quantizer(precision, None if layer_calib is None else layer_calib.get("acts"),
                                        latent_scale))
        layers.append(ScaledQDense(fan_out, rule, kernel_quantizer, bias_quantizer if use_bias else None,
                                   role=role, seed=seed * 1000 + i, name=f"dense_{i}_{role}",
                                   use_bias=use_bias, input_quantizer=input_quantizer(precision)))
        info.append({"role": role, "fan_in": fan_in, "fan_out": fan_out, **rule.as_dict(),
                     "kernel_quantizer": kernel_quantizer.describe() if kernel_quantizer else None,
                     "bias_s": bias_quantizer.s if (bias_quantizer and use_bias) else None,
                     "act_s": act_qs[-1].s if role != "output" and act_qs[-1] is not None else None})
    model = MLP(layers, act_qs, norm=norm)
    model.build((None, n_in))
    refresh_epoch_scales(model)
    return model, info


def refresh_epoch_scales(model):
    """Recompute the frozen per-channel scales of "auto_epoch" weight quantisers (at build and at
    every epoch start)."""
    for layer in model.dense_layers:
        kernel_quantizer = getattr(layer, "kernel_quantizer", None)
        if getattr(kernel_quantizer, "scale_mode", None) == "auto_epoch":
            kernel_quantizer.refresh(layer.kernel)
