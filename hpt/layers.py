"""Dense layer with explicit (init std, forward multiplier, LR multiplier) and optional QKeras quantisers."""
import tensorflow as tf


def _initializer(std, dist="normal", seed=None):
    if std == 0.0:
        return tf.keras.initializers.Zeros()
    if dist == "uniform":
        a = std * 3.0 ** 0.5
        return tf.keras.initializers.RandomUniform(-a, a, seed=seed)
    return tf.keras.initializers.RandomNormal(stddev=std, seed=seed)


class ScaledQDense(tf.keras.layers.Layer):
    """y = multiplier * (x @ Qk(W)) + Qb(b)

    The LR multipliers are not used by the layer itself; they are read by the trainer, which
    assigns each variable to an Adam instance with LR = eta0 * lr_mult.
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
        init = _initializer(self.rule.init_std, self.rule.dist, self.seed)
        self.kernel = self.add_weight(name="kernel", shape=(fan_in, self.units), initializer=init,
                                      trainable=True)
        self.kernel.lr_mult = self.rule.lr_mult
        if self.use_bias:
            b_init = _initializer(self.rule.bias_init_std, self.rule.dist,
                                  None if self.seed is None else self.seed + 500)
            self.bias = self.add_weight(name="bias", shape=(self.units,), initializer=b_init,
                                        trainable=True)
            self.bias.lr_mult = self.rule.bias_lr_mult
        else:
            self.bias = tf.zeros((self.units,))
        super().build(input_shape)

    def quantized_kernel(self):
        return self.kernel if self.kernel_quantizer is None else self.kernel_quantizer(self.kernel)

    def quantized_bias(self):
        if not self.use_bias:
            return 0.0
        return self.bias if self.bias_quantizer is None else self.bias_quantizer(self.bias)

    def kernel_codes(self):
        if self.kernel_quantizer is None:
            return None
        return self.kernel_quantizer.codes(self.kernel)

    def call(self, x):
        if self.input_quantizer is not None:
            x = self.input_quantizer(x)
        return self.rule.multiplier * tf.matmul(x, self.quantized_kernel()) + self.quantized_bias()
