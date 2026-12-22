"""Dense layer with explicit (init std, forward multiplier, LR multiplier) and optional QKeras quantisers.

``ScaledQDense`` is the building block of every non-HGQ model in ``hpt.model``. It takes a
``TensorRule`` (from ``hpt.parametrization``) and optional quantisers (from ``hpt.quant`` or
``hpt.bitnet``) and computes

    y = multiplier * (Q_in(x) @ Q_k(W)) + Q_b(b)

The layer attaches the rule's LR multipliers to its variables as a plain Python attribute
(``variable.lr_mult``); ``hpt.train`` groups variables by that attribute, one Adam per group.
"""
import tensorflow as tf


def _initializer(std, dist="normal", seed=None):
    """Keras initializer with standard deviation `std` ("normal" or "uniform"); zeros if std == 0.

    Also imported by hpt.hgq_layers, so both layer types initialise identically.
    """
    if std == 0.0:
        return tf.keras.initializers.Zeros()
    if dist == "uniform":
        half_width = std * 3.0 ** 0.5        # U(-a, a) has std a / sqrt(3)
        return tf.keras.initializers.RandomUniform(-half_width, half_width, seed=seed)
    return tf.keras.initializers.RandomNormal(stddev=std, seed=seed)


class ScaledQDense(tf.keras.layers.Layer):
    """y = multiplier * (x @ Qk(W)) + Qb(b)

    The LR multipliers are not used by the layer itself; they are read by the trainer, which
    assigns each variable to an Adam instance with LR = eta0 * lr_mult.

    Args:
        units: number of output features (fan_out).
        rule: TensorRule with init_std, multiplier, lr_mult, bias_lr_mult, dist, bias_init_std.
        kernel_quantizer / bias_quantizer: callables applied to the stored kernel / bias in the
            forward pass (straight-through gradients); None means full precision.
        role: "input", "hidden" or "output" (informational; used by diagnostics and HLS export).
        seed: init seed of the kernel; the bias uses seed + 500 so the two draws differ.
        use_bias: False -> no bias variable (a constant zero vector is used instead).
        input_quantizer: callable applied to the layer input (BitNet per-sample absmax); None ->
            identity.
    """

    def __init__(self, units, rule, kernel_quantizer=None, bias_quantizer=None, role="hidden",
                 seed=None, use_bias=True, input_quantizer=None, **kwargs):
        super().__init__(**kwargs)
        self.input_quantizer = input_quantizer   # e.g. BitNet per-sample absmax; None -> identity
        self.use_bias = use_bias
        self.units = units
        self.rule = rule
        self.role = role
        self.kernel_quantizer = kernel_quantizer
        self.bias_quantizer = bias_quantizer
        self.seed = seed

    def build(self, input_shape):
        fan_in = int(input_shape[-1])
        kernel_init = _initializer(self.rule.init_std, self.rule.dist, self.seed)
        self.kernel = self.add_weight(name="kernel", shape=(fan_in, self.units), initializer=kernel_init,
                                      trainable=True)
        # read by hpt.train / hpt.coord_check to build the per-LR-multiplier Adam groups
        self.kernel.lr_mult = self.rule.lr_mult
        if self.use_bias:
            bias_init = _initializer(self.rule.bias_init_std, self.rule.dist,
                                     None if self.seed is None else self.seed + 500)
            self.bias = self.add_weight(name="bias", shape=(self.units,), initializer=bias_init,
                                        trainable=True)
            self.bias.lr_mult = self.rule.bias_lr_mult
        else:
            self.bias = tf.zeros((self.units,))
        super().build(input_shape)

    def quantized_kernel(self):
        """Kernel as used in the forward pass (before the multiplier)."""
        return self.kernel if self.kernel_quantizer is None else self.kernel_quantizer(self.kernel)

    def quantized_bias(self):
        """Bias as used in the forward pass (0.0 without bias)."""
        if not self.use_bias:
            return 0.0
        return self.bias if self.bias_quantizer is None else self.bias_quantizer(self.bias)

    def kernel_codes(self):
        """Discrete codes of the quantised kernel (for transition rates), or None in full precision."""
        if self.kernel_quantizer is None:
            return None
        return self.kernel_quantizer.codes(self.kernel)

    def call(self, x):
        if self.input_quantizer is not None:
            x = self.input_quantizer(x)
        return self.rule.multiplier * tf.matmul(x, self.quantized_kernel()) + self.quantized_bias()
