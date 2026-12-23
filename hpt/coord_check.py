"""Coordinate checks (Tensor Programs V, App. D.1; u-muP App. A.8): per-layer RMS quantities vs width
during the first Adam steps, for the forward and the backward pass.

Metrics recorded per layer after step t (one figure per metric):
  fwd_dz      RMS of the change of the pre-activations z since init, on a fixed eval batch   (forward)
  own_dz      RMS of (dW_eff) h: change of z caused by this layer's own weight update at step t
              (h = layer input on the eval batch). The central muP quantity: O(1) in width.
  upd_rms     RMS of the effective weight update dW_eff = d(multiplier * Q(W)) at step t
              (includes the quantiser: zero if no quantised weight changed level)
  grad_rms    RMS of dL/dW of the stored (latent) kernel
  bwd_signal  RMS of dL/dz (backward signal at the layer output), multiplied by the batch size

Expectations (Adam, after the first few steps): muP / u-muP -> own_dz and fwd_dz flat in width;
SP -> own_dz grows ~ D in hidden/output layers.

Each (arm, width, seed) trains a fresh hpt.model.build_mlp network (`--depth` hidden layers, default
3) for `--steps` Adam steps with the same per-tensor LR groups as hpt.train (no warmup / schedule), at
the fixed LR DEFAULT_ETA[arm]; arms without a default need `--eta0 arm=value`.
Figures go to plots/coord_check_v2/<metric>_<precision tag>.png (one row per arm, one column per layer).

python -m hpt.coord_check --precision fp32
python -m hpt.coord_check --precision fixed4 --scale-mode latent
python -m hpt.coord_check --arms mup,mup_u --eta0 mup_u=0.01 --depth 4
"""
import argparse
import os

import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# fixed global LR per arm (only the width trend matters here, not optimality); u-muP needs a much larger
# eta0 because its unit-scale storage moves the width scale from the stored weights into the multipliers
DEFAULT_ETA = {"sp": 1e-2, "sp_sqrtD": 1e-2, "mup": 1e-2, "umup": 1.0}
METRICS = {
    "fwd_dz": r"RMS $\Delta z$ since init",
    "own_dz": r"RMS $(\Delta W_{\rm eff})\,h$ at step t",
    "upd_rms": r"RMS $\Delta W_{\rm eff}$ at step t",
    "grad_rms": r"RMS $\partial L/\partial W$",
    "bwd_signal": r"RMS $\partial L/\partial z$ $\times$ batch",
}
# theoretical width exponent of own_dz per (arm, role) for Adam, used as dashed guide lines (arms
# not listed get no guide line)
OWN_DZ_SLOPE = {"sp": {"input": 0, "hidden": 1, "output": 1},
                "sp_sqrtD": {"input": -0.5, "hidden": 0.5, "output": 0.5},
                "mup": {"input": 0, "hidden": 0, "output": 0},
                "umup": {"input": 0, "hidden": 0, "output": 0}}


def rms(x):
    """Root mean square of an array."""
    return float(np.sqrt(np.mean(np.square(x))))


def run(arm, width, precision, scale_mode, eta0, steps, X, Y, seed=0, batch=1024, mup_readout="base",
        adam_eps=1e-14, depth=3):
    """Train one network for `steps` Adam steps and record the METRICS after every step.

    X, Y: training features / labels. The first 4096 rows form the fixed evaluation batch; step t
    trains on the rows right after it, so no batch is reused. depth: hidden layers of the MLP.
    Returns {metric: [[value per dense layer] for each step]}.
    """
    import tensorflow as tf
    from .model import build_mlp
    tf.random.set_seed(seed)
    model, _ = build_mlp(arm, width, depth=depth, precision=precision, scale_mode=scale_mode,
                         seed=seed, mup_readout=mup_readout)
    layers = model.dense_layers
    # one Adam per LR multiplier, as in hpt.train
    lr_groups = {}
    for v in model.trainable_variables:
        lr_groups.setdefault(float(v.lr_mult), []).append(v)
    optimizers = [(tf.keras.optimizers.Adam(eta0 * m, epsilon=adam_eps), vs) for m, vs in lr_groups.items()]
    all_vars = [v for _, vs in optimizers for v in vs]
    kernels = [layer.kernel for layer in layers]
    x_eval = tf.constant(X[:4096])

    def effective_weights():
        """multiplier * Q(W) of every layer: the weights the forward pass actually uses."""
        return [layer.rule.multiplier * layer.quantized_kernel().numpy() for layer in layers]

    def layer_inputs(x):
        """([input of each dense layer], [pre-activation of each dense layer]) on batch x."""
        _, pre = model(x, return_hidden=True)
        return [h.numpy() for h in model.layer_inputs(x, pre)], [z.numpy() for z in pre]

    _, pre_init = layer_inputs(x_eval)
    history = {m: [] for m in METRICS}
    for t in range(steps):
        batch_rows = slice(4096 + t * batch, 4096 + (t + 1) * batch)
        eval_inputs, _ = layer_inputs(x_eval)       # layer inputs h before this step's update
        w_before = effective_weights()
        x_batch = tf.constant(X[batch_rows])
        with tf.GradientTape() as tape:
            logits, pre = model(x_batch, return_hidden=True)
            loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(
                Y[batch_rows], logits, from_logits=True))
        grads = tape.gradient(loss, all_vars + pre)
        g_vars, g_pre = grads[:len(all_vars)], grads[len(all_vars):]
        g_by_var = {id(v): g for v, g in zip(all_vars, g_vars)}
        offset = 0
        for opt, vs in optimizers:
            opt.apply_gradients(zip(g_vars[offset:offset + len(vs)], vs))
            offset += len(vs)
        w_after = effective_weights()
        _, pre_now = layer_inputs(x_eval)
        weight_updates = [wa - wb for wa, wb in zip(w_after, w_before)]
        history["fwd_dz"].append([rms(z - z0) for z, z0 in zip(pre_now, pre_init)])
        history["own_dz"].append([rms(h @ dw) for h, dw in zip(eval_inputs, weight_updates)])
        history["upd_rms"].append([rms(dw) for dw in weight_updates])
        history["grad_rms"].append([rms(g_by_var[id(k)].numpy()) for k in kernels])
        # dL/dz of a batch-mean loss carries a 1/batch factor; multiply it back out
        history["bwd_signal"].append([rms(g.numpy()) * batch for g in g_pre])
    return history


def eta_per_arm(arms, overrides=""):
    """{arm: eta0}: DEFAULT_ETA updated with "arm=value,..." overrides; ValueError if an arm has none."""
    etas = dict(DEFAULT_ETA)
    for item in filter(None, overrides.split(",")):
        arm, _, value = item.partition("=")
        etas[arm.strip()] = float(value)
    missing = [arm for arm in arms if arm not in etas]
    if missing:
        raise ValueError(f"no default eta0 for arm(s) {missing} (DEFAULT_ETA covers {sorted(DEFAULT_ETA)}); "
                         "pass e.g. --eta0 " + ",".join(f"{arm}=0.01" for arm in missing))
    return {arm: etas[arm] for arm in arms}


def layer_names(depth):
    """(column titles, roles) of the dense layers of a depth-`depth` MLP."""
    from .parametrization import layer_shapes
    roles = [role for role, _, _ in layer_shapes(64, depth)]
    names = ["input"] + [f"hidden {i}" for i in range(1, depth)] + ["output (logits)"]
    return names, roles


def main():
    """CLI: run the coordinate checks for all arms and widths and save one figure per metric."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--precision", default="fp32")
    parser.add_argument("--scale-mode", default="latent")
    parser.add_argument("--widths", default="4,8,16,32,64,128,256,512,1024,2048")
    parser.add_argument("--arms", default="sp,sp_sqrtD,mup,umup")
    parser.add_argument("--depth", type=int, default=3, help="hidden layers (depth + 1 dense layers)")
    parser.add_argument("--eta0", default="",
                        help='"arm=value,...": eta0 of arms without (or overriding) a DEFAULT_ETA entry')
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--out-dir", default=os.path.join(PROJECT_DIR, "plots", "coord_check_v2"))
    parser.add_argument("--mup-readout", default="base", choices=["base", "legacy"])
    parser.add_argument("--adam-eps", type=float, default=1e-14,
                        help="v2 default; the v1 plots in plots/coord_check used Keras' default 1e-7")
    args = parser.parse_args()
    arms = args.arms.split(",")
    if args.precision != "fp32":   # the quantised sweeps cover sp / mup / umup only
        arms = [x for x in arms if x != "sp_sqrtD"]
    etas = eta_per_arm(arms, args.eta0)   # fail before loading data / training
    names, roles = layer_names(args.depth)
    n_cols = len(names)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analysis import style
    from .data import load
    style.apply()
    data = load()
    X, Y = data["X_train"], data["y_train"]
    widths = [int(w) for w in args.widths.split(",")]
    results = {}
    for arm in arms:
        results[arm] = {w: [run(arm, w, args.precision, args.scale_mode, etas[arm], args.steps,
                                X, Y, seed=s, mup_readout=args.mup_readout, adam_eps=args.adam_eps,
                                depth=args.depth)
                            for s in range(args.seeds)] for w in widths}
        print(arm, "done", flush=True)
    steps_show = [1, 2, 5, args.steps]
    step_cols = style.width_colors(steps_show)
    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"{args.precision}_{args.scale_mode}" if args.precision != "fp32" else "fp32"
    for metric, ylabel in METRICS.items():
        fig, axes = plt.subplots(len(arms), n_cols, figsize=(3 * n_cols, 2.5 * len(arms)), sharex=True,
                                 squeeze=False)
        for row, arm in enumerate(arms):
            for col in range(n_cols):
                ax = axes[row, col]
                for t in steps_show:
                    # mean over seeds of the metric after step t, one value per width
                    vals = [np.mean([seed_run[metric][t - 1][col] for seed_run in results[arm][w]])
                            for w in widths]
                    ax.plot(widths, vals, marker="o", ms=3.5, color=step_cols[t], label=f"step {t}")
                if metric == "own_dz" and arm in OWN_DZ_SLOPE:
                    slope = OWN_DZ_SLOPE[arm][roles[col]]
                    # theory guide line anchored at D = 64 after the last step
                    v_ref = (np.mean([seed_run[metric][args.steps - 1][col] for seed_run in results[arm][64]])
                             if 64 in widths else None)
                    if v_ref and v_ref > 0:
                        guide_widths = np.array([widths[0], widths[-1]], float)
                        ax.plot(guide_widths, v_ref * (guide_widths / 64) ** slope, ls="--", lw=1,
                                color="#52514e", label=f"theory $\\propto D^{{{slope:g}}}$")
                ax.set_xscale("log", base=2)
                ax.set_yscale("log")
                if row == 0:
                    ax.set_title(names[col])
                if col == 0:
                    ax.set_ylabel(f"{style.ARM_LABEL.get(arm, arm)}\n{ylabel}", fontsize=8)
                if row == len(arms) - 1:
                    ax.set_xlabel("width D")
                if col == n_cols - 1:
                    ax.legend(fontsize=6, loc="best")
        fig.suptitle(f"Coordinate check [{metric}] ({args.precision}, {args.scale_mode}); eta0: " +
                     ", ".join(f"{style.ARM_LABEL.get(x, x)}={etas[x]}" for x in arms), fontsize=9)
        fig.tight_layout()
        out_path = os.path.join(args.out_dir, f"{metric}_{tag}.png")
        fig.savefig(out_path)
        plt.close(fig)
        print("saved", out_path)


if __name__ == "__main__":
    main()
