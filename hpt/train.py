"""Train one configuration and write a JSON result.

python -m hpt.train --arm mup --width 256 --precision fixed4 --eta0 0.01 --seed 0 --sweep phase1

Pipeline of one run (``main``):
  1. parse the CLI and compute the run id from CONFIG_KEYS (``run_id``); if
     <out-dir>/<sweep>/<run id>.json exists, skip (this makes sweeps re-runnable);
  2. load the standardised dataset (hpt.data) and build the model (``build_model``:
     hpt.model.build_mlp / build_resmlp, or hpt.hgq_layers.build_hgq_mlp for --precision hgq);
  3. group the trainable variables by their ``lr_mult`` attribute and give each group its own
     Adam with LR eta0 * lr_mult; a shared schedule factor (``lr_factor``) is applied every step;
  4. train for --epochs epochs (or --max-steps), evaluating on the validation set at every epoch
     end, and record code-transition rates of quantised weights in a few short windows;
  5. write the result JSON (config, per-layer rules, learning curves, final metrics, transition
     rates, optional test metrics and end-of-training scale statistics) atomically.

Other modules import CONFIG_KEYS, parse_args, run_id and build_model to enumerate sweeps and
rebuild trained models; their names and behaviour are part of the results format.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import socket
import sys
import time

import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_args(argv=None):
    """Parse the hpt.train command line (argv=None: sys.argv). See hpt/README.md for a grouped list."""
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True)
    p.add_argument("--width", type=int, required=True)
    p.add_argument("--depth", type=int, default=3,
                   help="mlp: number of hidden layers; resmlp: number of residual blocks")
    p.add_argument("--arch", default="mlp", choices=["mlp", "resmlp"])
    p.add_argument("--depth-scaling", default="none", choices=["none", "sqrt"],
                   help="resmlp: depth-muP block multiplier and LR x sqrt(depth_base/depth)")
    p.add_argument("--depth-base", type=int, default=2)
    p.add_argument("--precision", default="fp32")
    p.add_argument("--scale-mode", default="latent")
    p.add_argument("--eta0", type=float, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--max-steps", type=int, default=None, help="override total steps (smoke tests)")
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--final-lr-frac", type=float, default=0.1)
    p.add_argument("--d-base", type=int, default=64)
    p.add_argument("--adam-eps", type=float, default=1e-14,
                   help="v2 default 1e-14 (negligible); the v1 results used 1e-8")
    p.add_argument("--norm", default="none", choices=["none", "rms"],
                   help="rms: non-trainable RMS norm of every hidden pre-activation (u-muP prerequisite)")
    p.add_argument("--weight-decay", type=float, default=0.0,
                   help="independent (decoupled, LR-free) weight decay on kernels: w <- w(1 - wd*lr_factor)")
    p.add_argument("--no-bias", action="store_true", help="dense layers without biases")
    p.add_argument("--mup-readout", default="base", choices=["base", "legacy"],
                   help="muP readout init std: base = 1/sqrt(d_base) (v2), legacy = 1/sqrt(D) (v1)")
    p.add_argument("--umup-input-lr", default="const", choices=["const", "fan_out"])
    p.add_argument("--readout-zero-init", action="store_true")
    p.add_argument("--range-mode", default="init", choices=["init", "calib"],
                   help="quantiser ranges from init std (init) or from a trained FP32 base-width model")
    p.add_argument("--calib-file", default=None,
                   help="default: <calib-dir>/<arm>_D<calib-width>.npz (made with --save-calib)")
    p.add_argument("--calib-dir", default="calib", help="folder of calibration files (relative to project)")
    p.add_argument("--calib-width", type=int, default=0,
                   help="width of the trained model the format is picked from: 0 = d_base, -1 = own width")
    p.add_argument("--calib-what", default="all", choices=["all", "weights"],
                   help="weights: re-pick only the weight formats; activation/bias ranges stay init-based")
    p.add_argument("--calib-rule", default="mse", choices=["mse", "max"],
                   help="mse: power of two minimising quantisation MSE of the trained weights; "
                        "max: smallest power of two covering max|w| (no overflow)")
    p.add_argument("--save-calib", default=None, help="save trained layer stats for calibration")
    p.add_argument("--tr-window", type=int, default=20)
    p.add_argument("--eval-test", action="store_true")
    p.add_argument("--evals-per-epoch", type=int, default=1,
                   help="validation evaluations per epoch, evenly spaced (logged in history['evals'] if > 1)")
    p.add_argument("--hidden-dims", default="",
                   help='base architecture, e.g. "64,32,32", scaled so the first hidden layer has --width units')
    p.add_argument("--schedule", default="warmup_cosine", choices=["warmup_cosine", "constant", "cosine"],
                   help="cosine: no warmup, decay to 0 (Keras CosineDecay, as the HGQ benchmark)")
    p.add_argument("--task", default="multiclass", choices=["multiclass", "qg_vs_wzt"],
                   help="qg_vs_wzt: binary q/g (background) vs W/Z/top (signal), sigmoid output")
    p.add_argument("--hgq-beta", type=float, default=3e-6, help="HGQ BOPs penalty (precision hgq)")
    p.add_argument("--hgq-beta-exp", type=float, default=0.0,
                   help="HGQ beta_eff = beta * (d_base/width)**exp (0: raw beta, as the benchmark)")
    p.add_argument("--hgq-bw-lr-mult", type=float, default=1.0,
                   help="Adam LR multiplier of HGQ's trainable bit-width variables")
    p.add_argument("--hidden-lr-exp", type=float, default=1.0,
                   help="muP hidden-layer LR multiplier (d_base/fan_in)**exp (1: muP, 0.5: 1/sqrt(fan_in))")
    p.add_argument("--latent-scale", default="init", choices=["init", "unit"],
                   help="unit: standard QKeras workflow, quantized_bits(b,0,alpha=1) kernels / biases and "
                        "quantized_relu(b,0) activations (frozen-grid precisions only)")
    p.add_argument("--save-model", default=None,
                   help="save the trained weights (Keras HDF5) for hpt.hls_export; the model is rebuilt "
                        "from the run's config, so the file holds weights only. 'auto': "
                        "<out-dir>/<sweep>/models/<run id>.h5")
    p.add_argument("--diag", action="store_true",
                   help="record gradient / update / scale / activation sizes at diagnostic steps "
                        "(steps 0-9, after epochs 1 and 5, last step); see hpt/diagnostics.py")
    p.add_argument("--tag", default="", help="free label stored in the config (e.g. LR source)")
    p.add_argument("--sweep", default="debug")
    p.add_argument("--out-dir", default=os.path.join(PROJECT_DIR, "results"))
    p.add_argument("--data", default=os.path.join(PROJECT_DIR, "data", "jets_hlf.npz"))
    p.add_argument("--threads", type=int, default=int(os.environ.get("HPT_THREADS", "0")))
    p.add_argument("--force", action="store_true")
    return p.parse_args(argv)


# argparse attributes that define a run: stored as result["config"] and hashed into the run id.
# Changing this tuple (or a default below) changes run ids and breaks the link to existing results.
CONFIG_KEYS = ("arm", "width", "depth", "precision", "scale_mode", "eta0", "seed", "epochs",
               "max_steps", "batch_size", "warmup_frac", "final_lr_frac", "d_base", "adam_eps",
               "umup_input_lr", "readout_zero_init", "range_mode", "tag", "arch", "depth_scaling",
               "depth_base", "mup_readout", "norm", "weight_decay", "no_bias", "calib_width",
               "calib_what", "calib_rule", "hidden_dims", "schedule", "task",
               "hgq_beta", "hgq_beta_exp", "hgq_bw_lr_mult", "diag",
               "hidden_lr_exp", "latent_scale")
# keys left out of the run-id hash when they have their default value, so that run ids made before
# the key existed stay valid
HASH_OMIT_DEFAULTS = {"range_mode": "init", "tag": "", "arch": "mlp", "depth_scaling": "none",
                      "depth_base": 2, "mup_readout": "legacy",   # v1 runs had legacy readout
                      "norm": "none", "weight_decay": 0.0, "no_bias": False, "calib_width": 0,
                      "calib_what": "all", "calib_rule": "mse", "hidden_dims": "",
                      "schedule": "warmup_cosine", "task": "multiclass", "hgq_beta": 3e-6,
                      "hgq_beta_exp": 0.0, "hgq_bw_lr_mult": 1.0, "diag": False,
                      "hidden_lr_exp": 1.0, "latent_scale": "init"}


def run_id(cfg):
    """Run id: readable prefix + first 8 hex digits of the SHA-1 of the config.

    E.g. "mup_D256_L3_fixed4_latent_lr0.01_s0_1a2b3c4d" (resmlp: "_R<depth><depth_scaling>_"
    instead of "_L<depth>_"). Keys in HASH_OMIT_DEFAULTS are dropped from the hashed dict when
    they have their default value (or None), so adding a new option does not rename old runs.
    """
    base = (f"{cfg['arm']}_D{cfg['width']}_L{cfg['depth']}_{cfg['precision']}_{cfg['scale_mode']}"
            f"_lr{cfg['eta0']:.4g}_s{cfg['seed']}")
    hashed_cfg = dict(cfg)
    for k, default in HASH_OMIT_DEFAULTS.items():
        if hashed_cfg.get(k, default) in (default, None):
            hashed_cfg.pop(k, None)
    if cfg.get("arch", "mlp") == "resmlp":
        base = base.replace(f"_L{cfg['depth']}_", f"_R{cfg['depth']}{cfg['depth_scaling']}_")
    digest = hashlib.sha1(json.dumps(hashed_cfg, sort_keys=True).encode()).hexdigest()[:8]
    return f"{base}_{digest}"


def auc_scores(y, probs):
    """Macro one-vs-rest ROC AUC and per-class AUC from class probabilities."""
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    probs = np.asarray(probs, dtype=np.float64)
    if not np.all(np.isfinite(probs)):
        return float("nan"), [float("nan")] * probs.shape[1]
    per_class = [float(roc_auc_score(y == k, probs[:, k])) for k in range(probs.shape[1])]
    return float(np.mean(per_class)), per_class


def lr_factor(step, total, warmup_frac, final_frac, schedule="warmup_cosine"):
    """Linear warmup then cosine decay to final_frac. Pure python (also used for logging).
    schedule "constant": 1; "cosine": cosine decay from 1 to 0 without warmup."""
    if schedule == "constant":
        return 1.0
    if schedule == "cosine":
        return 0.5 * (1 + math.cos(math.pi * min(1.0, step / max(1, total))))
    warmup_steps = max(1, int(round(warmup_frac * total)))
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    decay_progress = (step - warmup_steps) / max(1, total - warmup_steps)    # 0 -> 1 over the decay
    return final_frac + (1 - final_frac) * 0.5 * (1 + math.cos(math.pi * min(1.0, decay_progress)))



def n_dense_layers(args):
    """Number of dense layers of the (MLP) model of a run: hidden layers + readout, i.e.
    len(--hidden-dims) + 1 for a tapered net and --depth + 1 otherwise."""
    if args.hidden_dims:
        from .parametrization import scaled_hidden_dims
        return len(scaled_hidden_dims(args.hidden_dims, args.width)) + 1
    return args.depth + 1


# options that hpt.model.build_resmlp does not implement: (description, test on the parsed args)
RESMLP_UNSUPPORTED = (
    ("--norm rms", lambda a: a.norm != "none"),
    ("--no-bias", lambda a: a.no_bias),
    ("--range-mode calib", lambda a: a.range_mode == "calib"),
    ("--hidden-dims", lambda a: bool(a.hidden_dims)),
    ("--precision hgq", lambda a: a.precision == "hgq"),
    ("--save-calib", lambda a: bool(getattr(a, "save_calib", None))),
)


def check_args(args):
    """Raise ValueError for option combinations that are not implemented (instead of silently
    ignoring them): for --arch resmlp every option in RESMLP_UNSUPPORTED."""
    if getattr(args, "arch", "mlp") == "resmlp":
        unsupported = [name for name, is_set in RESMLP_UNSUPPORTED if is_set(args)]
        if unsupported:
            raise ValueError(f"--arch resmlp does not implement {', '.join(unsupported)} "
                             "(hpt.model.build_resmlp); use --arch mlp or drop these options")


def load_calib(args):
    """Calibration data for range_mode calib (None, None otherwise).

    Returns (calib, result_calib): calib is a list with one dict per dense layer ("kernel", "rule",
    "absmax", and with --calib-what all also "bias", "acts") for hpt.model.build_mlp; result_calib
    is the summary stored in the result JSON. The file is written by a run with --save-calib.
    """
    if args.range_mode != "calib":
        return None, None
    calib_width = {0: args.d_base, -1: args.width}.get(args.calib_width, args.calib_width)
    calib_path = args.calib_file or os.path.join(PROJECT_DIR, args.calib_dir,
                                                 f"{args.arm}_D{calib_width}.npz")
    calib_npz = np.load(calib_path)
    calib = []
    for i in range(n_dense_layers(args)):
        kernel = calib_npz[f"kernel_{i}"]
        # the stored kernel may be a subsample, so prefer the saved true absmax if present
        entry = {"kernel": kernel, "rule": args.calib_rule,
                 "absmax": float(calib_npz[f"kernel_absmax_{i}"]) if f"kernel_absmax_{i}" in calib_npz.files
                 else float(np.abs(kernel).max())}
        if args.calib_what == "all":
            entry["bias"] = calib_npz[f"bias_{i}"]
            entry["acts"] = calib_npz[f"acts_{i}"] if f"acts_{i}" in calib_npz.files else None
        calib.append(entry)
    result_calib = {"file": calib_path, "width": calib_width, "what": args.calib_what,
                    "rule": args.calib_rule}
    return calib, result_calib


def build_model(args, n_out, calib=None):
    """The model of one run (also used by hpt.hls_export to rebuild a trained model).

    args: parsed hpt.train arguments. n_out: 5 (multiclass) or 1 (binary task).
    calib: output of load_calib (MLP only). Returns (model, layer_info).
    Raises ValueError for unimplemented option combinations (check_args).
    """
    from .model import build_mlp
    check_args(args)
    hgq = args.precision == "hgq"
    if hgq:
        from .hgq_layers import build_hgq_mlp
        from .model import layer_plan
        plan = layer_plan(args.arm, args.width, args.depth, args.d_base, args.hidden_dims,
                          n_out=n_out, umup_input_lr=args.umup_input_lr,
                          readout_zero_init=args.readout_zero_init, mup_readout=args.mup_readout,
                          hidden_lr_exp=args.hidden_lr_exp)
        model, layer_info = build_hgq_mlp(plan, args.hgq_beta, args.hgq_beta_exp, args.width,
                                          args.d_base, args.seed, bw_lr_mult=args.hgq_bw_lr_mult)
    elif args.arch == "resmlp":
        from .model import build_resmlp
        model, layer_info = build_resmlp(args.arm, args.width, args.depth, args.precision,
                                         args.scale_mode, args.d_base, args.seed, n_out=n_out,
                                         umup_input_lr=args.umup_input_lr,
                                         depth_scaling=args.depth_scaling, depth_base=args.depth_base,
                                         mup_readout=args.mup_readout,
                                         readout_zero_init=args.readout_zero_init,
                                         hidden_lr_exp=args.hidden_lr_exp,
                                         latent_scale=args.latent_scale)
    else:
        model, layer_info = build_mlp(args.arm, args.width, args.depth, args.precision,
                                      args.scale_mode, args.d_base, args.seed,
                                      umup_input_lr=args.umup_input_lr,
                                      readout_zero_init=args.readout_zero_init, calib=calib,
                                      mup_readout=args.mup_readout, norm=args.norm,
                                      use_bias=not args.no_bias, hidden_dims=args.hidden_dims,
                                      n_out=n_out, hidden_lr_exp=args.hidden_lr_exp,
                                      latent_scale=args.latent_scale)
    return model, layer_info


def main(argv=None):
    """Run one configuration end to end; returns the path of the result JSON."""
    args = parse_args(argv)
    if args.precision == "fp32":
        args.range_mode = "init"   # no quantisers -> irrelevant
    check_args(args)           # fail early on unimplemented option combinations
    cfg = {k: getattr(args, k) for k in CONFIG_KEYS}
    rid = run_id(cfg)          # also the prefix of the per-epoch log lines
    out_dir = os.path.join(args.out_dir, args.sweep)
    out_path = os.path.join(out_dir, rid + ".json")
    if os.path.exists(out_path) and not args.force:
        print(f"exists, skipping: {out_path}")
        return out_path

    import tensorflow as tf
    if args.threads > 0:
        tf.config.threading.set_intra_op_parallelism_threads(args.threads)
        tf.config.threading.set_inter_op_parallelism_threads(min(2, args.threads))
    from .data import load

    tf.random.set_seed(args.seed)
    np.random.seed(args.seed)
    data = load(args.data)
    Xtr, ytr, Xva, yva = data["X_train"], data["y_train"], data["X_val"], data["y_val"]
    binary = args.task != "multiclass"
    if binary:   # q/g vs W/Z/top, as the benchmark's main task
        classes = [str(c) for c in data["classes"]]
        signal_labels = np.array([classes.index(c) for c in ("w", "z", "t")])
        data["y_test"] = np.isin(data["y_test"], signal_labels).astype(np.int64)
        ytr, yva = (np.isin(a, signal_labels).astype(np.int64) for a in (ytr, yva))
    n_out = 1 if binary else 5

    calib, result_calib = load_calib(args)
    model, layer_info = build_model(args, n_out, calib)
    hgq = args.precision == "hgq"

    steps_per_epoch = len(Xtr) // args.batch_size     # the last partial batch is dropped

    total_steps = args.max_steps or steps_per_epoch * args.epochs
    n_epochs = math.ceil(total_steps / steps_per_epoch)

    # one Adam per LR multiplier group; LR is set every step via a shared factor variable.
    # (Separate optimizers rather than per-variable LRs: Keras 2 Adam has one LR per instance.)
    lr_groups = {}
    for v in model.trainable_variables:
        lr_groups.setdefault(float(v.lr_mult), []).append(v)
    optimizers = {m: tf.keras.optimizers.Adam(learning_rate=args.eta0 * m, beta_1=0.9, beta_2=0.999,
                                              epsilon=args.adam_eps) for m in lr_groups}
    # [(optimizer, base LR = eta0 * lr_mult, [variables]), ...]
    group_list = [(optimizers[m], args.eta0 * m, lr_groups[m]) for m in lr_groups]
    all_vars = [v for _, _, vs in group_list for v in vs]
    kernels = [l.kernel for l in model.dense_layers]
    if binary:
        bce_loss = tf.keras.losses.BinaryCrossentropy(from_logits=True)

        def loss_fn(y, logits):
            return bce_loss(tf.cast(y, tf.float32)[:, None], logits)
    else:
        loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    @tf.function
    def train_step(x, y, lr_factor_t):
        # lr_factor_t is passed as a tensor so the traced graph is reused for every step
        for opt, base_lr, _ in group_list:
            opt.learning_rate.assign(base_lr * lr_factor_t)
        with tf.GradientTape() as tape:
            loss = loss_fn(y, model(x, training=True))
            if hgq and model.losses:   # HGQ BOPs penalty and bit-width regularisers
                loss = loss + tf.add_n(model.losses)
        grads = tape.gradient(loss, all_vars)
        i = 0
        for opt, _, vs in group_list:
            opt.apply_gradients(zip(grads[i:i + len(vs)], vs))
            i += len(vs)
        if args.weight_decay > 0:   # independent weight decay on kernels (not scaled by the LR)
            for k in kernels:
                k.assign(k * (1.0 - args.weight_decay * lr_factor_t))
        return loss

    diag_step, diag_steps = None, set()
    if args.diag:
        from .diagnostics import make_diag_step
        diag_step = make_diag_step(model, group_list, loss_fn, hgq, args.weight_decay, kernels)
        diag_steps = set(range(min(10, total_steps))) | {
            s for s in (steps_per_epoch, 5 * steps_per_epoch, total_steps - 1) if s < total_steps}

    @tf.function
    def eval_batch(x, y):
        """(summed loss, number correct, class probabilities) of one batch."""
        logits = model(x, training=False)
        if binary:
            losses = tf.nn.sigmoid_cross_entropy_with_logits(tf.cast(y, tf.float32), logits[:, 0])
            acc = tf.cast(tf.equal(tf.cast(logits[:, 0] > 0, tf.int64), y), tf.float32)
            prob_signal = tf.nn.sigmoid(logits)
            # two-column probabilities so that auc_scores treats both tasks alike
            return (tf.reduce_sum(losses), tf.reduce_sum(acc),
                    tf.concat([1.0 - prob_signal, prob_signal], axis=1))
        losses = tf.keras.losses.sparse_categorical_crossentropy(y, logits, from_logits=True)
        acc = tf.cast(tf.equal(tf.argmax(logits, -1, output_type=tf.int64), y), tf.float32)
        return tf.reduce_sum(losses), tf.reduce_sum(acc), tf.nn.softmax(logits)

    def evaluate(X, Y, bs=8192, with_auc=False):
        """(loss, acc) or (loss, acc, auc_macro, auc_per_class)."""
        loss_sum, correct_sum, probs = 0.0, 0.0, []
        for i in range(0, len(X), bs):
            batch_loss, batch_correct, batch_probs = eval_batch(tf.constant(X[i:i + bs]),
                                                                tf.constant(Y[i:i + bs]))
            loss_sum += float(batch_loss)
            correct_sum += float(batch_correct)
            if with_auc:
                probs.append(batch_probs.numpy())
        if not with_auc:
            return loss_sum / len(X), correct_sum / len(X)
        auc, auc_per_class = auc_scores(Y, np.concatenate(probs))
        return loss_sum / len(X), correct_sum / len(X), auc, auc_per_class

    quantized_layers = [layer for layer in model.dense_layers if layer.kernel_quantizer is not None]

    def codes():
        """Current integer codes of every quantised kernel (for transition rates)."""
        return [layer.kernel_codes() for layer in quantized_layers]

    def changed_frac(a, b):
        """Per layer: fraction of weights whose code differs between code lists a and b."""
        return [float(tf.reduce_mean(tf.cast(tf.not_equal(old, new), tf.float32))) for old, new in zip(a, b)]

    def weight_stats():
        """Per layer: RMS of the stored and quantised kernel and the fraction of zero codes."""
        return [{"w_rms": float(tf.sqrt(tf.reduce_mean(layer.kernel ** 2))),
                 "wq_rms": float(tf.sqrt(tf.reduce_mean(layer.quantized_kernel() ** 2))),
                 "wq_zero_frac": float(tf.reduce_mean(tf.cast(tf.equal(layer.quantized_kernel(), 0.0),
                                                              tf.float32)))}
                for layer in model.dense_layers]

    # transition rates (Lee et al.): code changes per step, measured in tr_window-step windows that
    # start at 2 %, 25 %, 50 %, 75 % and 98 % of training (codes are only read inside the windows,
    # because reading them every step would be slow); a run shorter than one window has a single
    # window starting at step 0
    tr_starts = sorted({max(0, min(total_steps - args.tr_window, int(f * total_steps)))
                        for f in (0.02, 0.25, 0.5, 0.75, 0.98)}) if quantized_layers else []
    tr_windows = {s: [] for s in tr_starts}

    init_val_loss, init_val_acc = evaluate(Xva, yva)
    history = {"epoch": [], "step": [], "train_loss": [], "val_loss": [], "val_acc": [], "val_auc": [],
            "code_change_epoch": [], "weights": [], "evals": [], "bops": [], "kernel_bits": [],
            "diag": []}
    start_time = time.time()
    step = 0
    diverged = False
    max_train_loss = 0.0
    prev_epoch_codes = codes() if quantized_layers else None
    rng = np.random.default_rng(args.seed)
    # within-epoch evaluation points (batch counts), the epoch end is always evaluated
    mid_eval_steps = {round(j * steps_per_epoch / args.evals_per_epoch)
                      for j in range(1, max(1, args.evals_per_epoch))}
    for epoch in range(n_epochs):
        if epoch > 0 and args.scale_mode == "auto_epoch":
            from .model import refresh_epoch_scales
            refresh_epoch_scales(model)
        perm = rng.permutation(len(Xtr))
        run_loss, n_loss = 0.0, 0
        for batch_idx in range(steps_per_epoch):
            if step >= total_steps:
                break
            batch_rows = perm[batch_idx * args.batch_size:(batch_idx + 1) * args.batch_size]
            lr_scale = tf.constant(lr_factor(step, total_steps, args.warmup_frac, args.final_lr_frac,
                                             args.schedule), tf.float32)
            in_window = [s for s in tr_starts if s <= step < s + args.tr_window]
            if in_window:
                codes_before = codes()
            if step in diag_steps:
                loss, diag_record = diag_step(tf.constant(Xtr[batch_rows]), tf.constant(ytr[batch_rows]),
                                              lr_scale)
                history["diag"].append({"step": step, "epoch": epoch, "lr_factor": float(lr_scale),
                                        **diag_record})
            else:
                loss = float(train_step(tf.constant(Xtr[batch_rows]), tf.constant(ytr[batch_rows]), lr_scale))
            if in_window:
                tr_windows[in_window[0]].append(changed_frac(codes_before, codes()))
            step += 1
            if not math.isfinite(loss):
                diverged = True
                break
            if batch_idx + 1 in mid_eval_steps:
                mid_loss, mid_acc, mid_auc, _ = evaluate(Xva, yva, with_auc=True)
                history["evals"].append({"step": step, "epoch_frac": step / steps_per_epoch,
                                         "val_loss": mid_loss, "val_acc": mid_acc, "val_auc": mid_auc})
            run_loss += loss
            n_loss += 1
            max_train_loss = max(max_train_loss, loss)
        if diverged:
            break
        val_loss, val_acc, val_auc, val_auc_per_class = evaluate(Xva, yva, with_auc=True)
        if args.evals_per_epoch > 1:
            history["evals"].append({"step": step, "epoch_frac": step / steps_per_epoch,
                                     "val_loss": val_loss, "val_acc": val_acc, "val_auc": val_auc})
        history["val_auc"].append(val_auc)
        history["epoch"].append(epoch + 1)
        history["step"].append(step)
        history["train_loss"].append(run_loss / max(1, n_loss))
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["weights"].append(weight_stats())
        if hgq:   # as the benchmark's FreeBOPs / ResetMinMax callbacks (epoch end)
            history["bops"].append(model.bops())
            history["kernel_bits"].append([layer.kernel_bits_mean() for layer in model.dense_layers])
            model.reset_minmax()
        if quantized_layers:
            epoch_codes = codes()
            history["code_change_epoch"].append(changed_frac(prev_epoch_codes, epoch_codes))
            prev_epoch_codes = epoch_codes
        print(f"[{rid}] epoch {epoch + 1}/{n_epochs} step {step} train {run_loss / max(1, n_loss):.4f} "
              f"val {val_loss:.4f} acc {val_acc:.4f} ({time.time() - start_time:.0f}s)", flush=True)
        if not math.isfinite(val_loss):
            diverged = True
            break

    final_val_loss = history["val_loss"][-1] if (history["val_loss"] and not diverged) else float("nan")
    final_val_acc = history["val_acc"][-1] if (history["val_acc"] and not diverged) else float("nan")
    if not diverged and final_val_loss > init_val_loss:
        diverged = True  # trained to a worse state than init
    result = {
        "run_id": rid, "config": cfg, "layers": layer_info,
        "steps_per_epoch": steps_per_epoch, "total_steps": total_steps, "steps_done": step,
        "init_val_loss": init_val_loss, "init_val_acc": init_val_acc,
        "final_val_loss": final_val_loss, "final_val_acc": final_val_acc,
        "best_val_loss": min(history["val_loss"]) if history["val_loss"] else float("nan"),
        "best_val_acc": max(history["val_acc"]) if history["val_acc"] else float("nan"),
        "final_val_auc": history["val_auc"][-1] if (history["val_auc"] and not diverged) else float("nan"),
        # val_auc_per_class is bound whenever history["val_auc"] is non-empty (an epoch finished)
        "final_val_auc_per_class": val_auc_per_class if (history["val_auc"] and not diverged) else None,
        "max_train_loss": max_train_loss, "diverged": diverged,
        "final_bops": history["bops"][-1] if history["bops"] else None,
        "history": history,
        "calibration": result_calib,
        "transition_rate": {"layers": [layer.name for layer in quantized_layers],
                            "windows": {str(s): v for s, v in tr_windows.items()}},
        "wall_time_s": time.time() - start_time,
        "env": {"host": socket.gethostname(), "python": platform.python_version(),
                "tf": tf.__version__, "threads": args.threads, "argv": sys.argv},
    }
    if not diverged:   # end-of-training scale statistics (does the network stay at unit scale?)
        _, pre = model(tf.constant(Xva[:8192]), return_hidden=True)
        result["final_stats"] = [{
            "pre_rms": float(tf.sqrt(tf.reduce_mean(z ** 2))), "pre_absmax": float(tf.reduce_max(tf.abs(z))),
            "w_rms": float(tf.sqrt(tf.reduce_mean(layer.kernel ** 2))),
            "w_absmax": float(tf.reduce_max(tf.abs(layer.kernel))),
            "b_absmax": float(tf.reduce_max(tf.abs(layer.bias))) if layer.use_bias else 0.0,
            # fraction of pre-activations at or above the top of the activation quantiser's range
            "act_clip_frac": (float(tf.reduce_mean(tf.cast(z >= model.act_qs[i].s, tf.float32)))
                              if i < len(model.act_qs) and model.act_qs[i] is not None else None),
        } for i, (layer, z) in enumerate(zip(model.dense_layers, pre))]
    if args.save_calib and not diverged:
        _, pre = model(tf.constant(Xva[:8192]), return_hidden=True)
        calib_arrays = {}
        subsample_rng = np.random.default_rng(0)
        for i, (layer, z) in enumerate(zip(model.dense_layers, pre)):
            flat_kernel = layer.kernel.numpy().ravel()
            calib_arrays[f"kernel_absmax_{i}"] = np.abs(flat_kernel).max()
            # keep files small at large width: a fixed random subsample is enough for the MSE fit
            calib_arrays[f"kernel_{i}"] = (flat_kernel if flat_kernel.size <= 1_000_000
                                           else subsample_rng.choice(flat_kernel, 1_000_000, replace=False))
            calib_arrays[f"bias_{i}"] = layer.bias.numpy()
            if i < len(pre) - 1:
                post_relu = np.maximum(z.numpy(), 0).ravel()
                calib_arrays[f"acts_{i}"] = (post_relu if post_relu.size <= 1_000_000
                                             else subsample_rng.choice(post_relu, 1_000_000, replace=False))
        os.makedirs(os.path.dirname(os.path.abspath(args.save_calib)), exist_ok=True)
        np.savez(args.save_calib, **calib_arrays)
        result["calib_saved"] = args.save_calib
    if args.save_model and not diverged:
        model_path = (os.path.join(out_dir, "models", rid + ".h5") if args.save_model == "auto"
                      else args.save_model)
        try:
            os.makedirs(os.path.dirname(os.path.abspath(model_path)), exist_ok=True)
        except FileExistsError:       # EOS can report a concurrent mkdir this way
            pass
        # HGQ: save the inner functional model, whose weight names hls_export reloads
        (model.inner if hgq else model).save_weights(model_path)
        result["model_saved"] = os.path.abspath(model_path)
    if args.eval_test and not diverged:
        (result["test_loss"], result["test_acc"], result["test_auc"],
         result["test_auc_per_class"]) = evaluate(data["X_test"], data["y_test"], with_auc=True)

    try:
        os.makedirs(out_dir, exist_ok=True)
    except FileExistsError:           # EOS can report a concurrent mkdir this way
        pass
    # write to a per-process temp file, then rename: readers (and the skip-if-exists check of a
    # concurrent job) never see a half-written JSON
    tmp_path = out_path + f".tmp{os.getpid()}"
    with open(tmp_path, "w") as fh:
        json.dump(result, fh, allow_nan=True)
    os.replace(tmp_path, out_path)
    print(f"wrote {out_path}  final val loss {final_val_loss:.4f} acc {final_val_acc:.4f} "
          f"diverged={diverged} ({time.time() - start_time:.0f}s)")
    return out_path


if __name__ == "__main__":
    main()
