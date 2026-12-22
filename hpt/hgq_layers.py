"""Legacy HGQ (calad0i/HGQ 0.2.6, TF 2.14) under hpt's parametrisations: precision "hgq".

Architecture as the fastml benchmark's hgq_mlp: HQuantize(beta) on the input, then
HDense(relu) ... HDense(linear), all with BOPs regularisation strength beta. Legacy HDense quantises
the pre-activation z = x @ Q(W) + b after the matmul; the hpt forward multiplier goes in front of
the bias, z = multiplier * (x @ Q(W)) + b, so muP / u-muP rules apply as for ScaledQDense.

HGQ derives each layer's input bit-width (for the BOPs penalty) from the Keras *functional* graph,
so the model is built functionally and wrapped in HGQMLP, which exposes hpt's MLP interface
(dense_layers, act_qs, call(x, return_hidden)). In return_hidden the per-layer outputs are given
(post-ReLU for hidden layers, as HDense applies the activation internally).

Learning rates: kernel / bias get rule.lr_mult / rule.bias_lr_mult; HGQ's trainable bit-width
variables (kernel_bw, activation_bw) get bw_lr_mult (default 1, i.e. eta0).
BOPs penalty strength: beta_eff = beta * (d_base / width) ** beta_exp (beta_exp 0: raw beta, as in
the benchmark; 2: equal pressure relative to the ~width^2 growth of the hidden-layer BOPs).

Entry point: build_hgq_mlp(hpt.model.layer_plan(...), beta, beta_exp, width, d_base, seed), called
by hpt.train.build_model when --precision hgq. The BOPs penalty enters the loss via model.losses.
"""
import tensorflow as tf
from HGQ.layers import HDense, HQuantize

from .layers import _initializer


class ScaledHDense(HDense):
    """HGQ HDense with an hpt TensorRule: rule-based init and a constant forward multiplier.

    rule: TensorRule (init_std, multiplier, LR multipliers). role: "input", "hidden" or "output".
    seed: kernel init seed (bias: seed + 500, as ScaledQDense). Other kwargs go to HDense
    (beta, activation, name, ...).
    """

    def __init__(self, units, rule, role="hidden", seed=None, **kwargs):
        super().__init__(
            units,
            kernel_initializer=_initializer(rule.init_std, rule.dist, seed),
            bias_initializer=_initializer(rule.bias_init_std, rule.dist,
                                          None if seed is None else seed + 500),
            **kwargs)
        self.rule = rule
        self.role = role
        self._mult = float(rule.multiplier)   # read by tests (test_hpt.py)

    # Override of HDense.jit_forward (same signature and return value) with the multiplier inserted
    # between the matmul and the bias, before HGQ's pre-activation quantiser (paq).
    @tf.function(jit_compile=True)
    def jit_forward(self, x, training=None, record_minmax=None):
        kernel_q = self.kq(self.fused_kernel, training, False)  # type: ignore
        z = tf.matmul(x, kernel_q)
        if self._mult != 1.0:          # Python-level branch: resolved at trace time
            z = self._mult * z
        if self.use_bias:
            bias_q = self.paq.bias_forward(self.fused_bias, training, self.channel_loc)  # type: ignore
            z = tf.nn.bias_add(z, bias_q)
        z = self.paq(z, training, record_minmax)  # type: ignore
        return self.activation(z), kernel_q  # type: ignore

    # --- hpt trainer interface (ScaledQDense-like) ---
    @property
    def kernel_quantizer(self):
        """HGQ's kernel quantiser (non-None, so the trainer treats the layer as quantised)."""
        return self.kq

    def quantized_kernel(self):
        return self.kq(self.kernel, training=False)

    def kernel_codes(self):
        # the quantised values serve as codes: transition rates only test them for changes
        return self.quantized_kernel()

    def kernel_bits_mean(self):
        """mean differentiable kernel bit-width, as entering the BOPs penalty (HGQ's
        kernel_bw_exact is meant for post-training use and reads 1.0 during training)"""
        return float(tf.reduce_mean(self.kernel_bw))


class HGQMLP(tf.keras.Model):
    """Wrapper exposing hpt's MLP interface around the functional HGQ model.

    inner: functional model x -> logits. hidden_model: functional model x -> [output of each dense
    layer]. dense_layers: the ScaledHDense layers. hgq_layers: HQuantize + dense layers (for
    reset_minmax and the BOPs sum).
    """

    def __init__(self, inner, hidden_model, dense_layers, hgq_layers, **kwargs):
        super().__init__(**kwargs)
        self.inner = inner
        self.hidden_model = hidden_model
        self.dense_layers = dense_layers
        self.hgq_layers = hgq_layers            # HQuantize + dense layers (minmax reset, BOPs)
        self.act_qs = [None] * (len(dense_layers) - 1)

    def call(self, x, training=None, return_hidden=False):
        if return_hidden:
            layer_outputs = self.hidden_model(x, training=training)
            return layer_outputs[-1], list(layer_outputs)
        return self.inner(x, training=training)

    def reset_minmax(self):
        """Reset HGQ's recorded activation ranges (the benchmark's ResetMinMax callback, epoch end)."""
        for layer in self.hgq_layers:
            layer.reset_minmax()

    def bops(self):
        """Current total bit operations (BOPs) estimate of the network."""
        return float(sum(layer.bops.numpy() for layer in self.hgq_layers if hasattr(layer, "bops")))


def build_hgq_mlp(plan, beta=3e-6, beta_exp=0.0, width=64, d_base=64, seed=0, n_in=16,
                  bw_lr_mult=1.0):
    """plan: hpt.model.layer_plan(...) output. Returns (HGQMLP, info).

    beta: BOPs penalty strength at d_base; beta_exp: width scaling exponent (see module docstring).
    bw_lr_mult: Adam LR multiplier of the trainable bit-width variables.
    """
    beta_eff = float(beta) * (d_base / width) ** float(beta_exp)
    inputs = tf.keras.Input(shape=(n_in,))
    input_quantize = HQuantize(beta=beta_eff, name="hquantize")
    h = input_quantize(inputs)
    dense_layers, layer_outputs, info = [], [], []
    for i, (role, fan_in, fan_out, rule, _) in enumerate(plan):
        layer = ScaledHDense(fan_out, rule, role=role, seed=seed * 1000 + i, beta=beta_eff,
                             activation="linear" if role == "output" else "relu",
                             name=f"dense_{i}_{role}")
        h = layer(h)
        dense_layers.append(layer)
        layer_outputs.append(h)
        info.append({"role": role, "fan_in": fan_in, "fan_out": fan_out, **rule.as_dict(),
                     "kernel_quantizer": {"kind": "hgq", "beta": beta_eff}, "bias_s": None})
    inner = tf.keras.Model(inputs, layer_outputs[-1], name="hgq_mlp")
    hidden_model = tf.keras.Model(inputs, layer_outputs, name="hgq_mlp_hidden")
    model = HGQMLP(inner, hidden_model, dense_layers, [input_quantize] + dense_layers)
    model.build((None, n_in))
    # LR multipliers for hpt.train's Adam groups (variables only exist after build)
    for dense_layer in dense_layers:
        dense_layer.kernel.lr_mult = dense_layer.rule.lr_mult
        dense_layer.bias.lr_mult = dense_layer.rule.bias_lr_mult
    for v in model.trainable_variables:          # HGQ bit-width variables
        if not hasattr(v, "lr_mult"):
            v.lr_mult = float(bw_lr_mult)
    return model, info
