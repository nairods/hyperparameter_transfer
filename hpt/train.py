"""Train one configuration and write a JSON result.

python -m hpt.train --arm mup --width 256 --precision fixed4 --eta0 0.01 --seed 0 --sweep phase1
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
    base = (f"{cfg['arm']}_D{cfg['width']}_L{cfg['depth']}_{cfg['precision']}_{cfg['scale_mode']}"
            f"_lr{cfg['eta0']:.4g}_s{cfg['seed']}")
    hcfg = dict(cfg)
    for k, default in HASH_OMIT_DEFAULTS.items():
        if hcfg.get(k, default) in (default, None):
            hcfg.pop(k, None)
    if cfg.get("arch", "mlp") == "resmlp":
        base = base.replace(f"_L{cfg['depth']}_", f"_R{cfg['depth']}{cfg['depth_scaling']}_")
    h = hashlib.sha1(json.dumps(hcfg, sort_keys=True).encode()).hexdigest()[:8]
    return f"{base}_{h}"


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
    warm = max(1, int(round(warmup_frac * total)))
    if step < warm:
        return (step + 1) / warm
    t = (step - warm) / max(1, total - warm)
    return final_frac + (1 - final_frac) * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))



def load_calib(args):
    """Calibration data for range_mode calib (None, None otherwise)."""
    if args.range_mode != "calib":
        return None, None
    cw = {0: args.d_base, -1: args.width}.get(args.calib_width, args.calib_width)
    cpath = args.calib_file or os.path.join(PROJECT_DIR, args.calib_dir, f"{args.arm}_D{cw}.npz")
    c = np.load(cpath)
    calib = []
    for i in range(args.depth + 1):
        k = c[f"kernel_{i}"]
        entry = {"kernel": k, "rule": args.calib_rule,
                 "absmax": float(c[f"kernel_absmax_{i}"]) if f"kernel_absmax_{i}" in c.files
                 else float(np.abs(k).max())}
        if args.calib_what == "all":
            entry["bias"] = c[f"bias_{i}"]
            entry["acts"] = c[f"acts_{i}"] if f"acts_{i}" in c.files else None
        calib.append(entry)
    result_calib = {"file": cpath, "width": cw, "what": args.calib_what, "rule": args.calib_rule}
    return calib, result_calib


def build_model(args, n_out, calib=None):
    """The model of one run (also used by hpt.hls_export to rebuild a trained model)."""
    from .model import build_mlp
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
                                         args.scale_mode, args.d_base, args.seed,
                                         umup_input_lr=args.umup_input_lr,
                                         depth_scaling=args.depth_scaling, depth_base=args.depth_base,
                                         mup_readout=args.mup_readout)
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
    args = parse_args(argv)
    if args.precision == "fp32":
        args.range_mode = "init"   # no quantisers -> irrelevant
    cfg = {k: getattr(args, k) for k in CONFIG_KEYS}
    rid = run_id(cfg)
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
    from .model import build_mlp

    tf.random.set_seed(args.seed)
    np.random.seed(args.seed)
    d = load(args.data)
    Xtr, ytr, Xva, yva = d["X_train"], d["y_train"], d["X_val"], d["y_val"]
    binary = args.task != "multiclass"
    if binary:   # q/g vs W/Z/top, as the benchmark's main task
        classes = [str(c) for c in d["classes"]]
        sig = np.array([classes.index(c) for c in ("w", "z", "t")])
        d["y_test"] = np.isin(d["y_test"], sig).astype(np.int64)
        ytr, yva = (np.isin(a, sig).astype(np.int64) for a in (ytr, yva))
    n_out = 1 if binary else 5

    calib, result_calib = load_calib(args)
    model, layer_info = build_model(args, n_out, calib)
    hgq = args.precision == "hgq"

    steps_per_epoch = len(Xtr) // args.batch_size

    total_steps = args.max_steps or steps_per_epoch * args.epochs
    n_epochs = math.ceil(total_steps / steps_per_epoch)

    # one Adam per LR multiplier group; LR is set every step via a shared factor variable
    groups = {}
    for v in model.trainable_variables:
        groups.setdefault(float(v.lr_mult), []).append(v)
    opts = {m: tf.keras.optimizers.Adam(learning_rate=args.eta0 * m, beta_1=0.9, beta_2=0.999,
                                        epsilon=args.adam_eps) for m in groups}
    group_list = [(opts[m], args.eta0 * m, groups[m]) for m in groups]
    all_vars = [v for _, _, vs in group_list for v in vs]
    kernels = [l.kernel for l in model.dense_layers]
    if binary:
        _bce = tf.keras.losses.BinaryCrossentropy(from_logits=True)

        def loss_fn(y, logits):
            return _bce(tf.cast(y, tf.float32)[:, None], logits)
    else:
        loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    @tf.function
    def train_step(x, y, lr_factor_t):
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
            s_ for s_ in (steps_per_epoch, 5 * steps_per_epoch, total_steps - 1) if s_ < total_steps}

    @tf.function
    def eval_batch(x, y):
        logits = model(x, training=False)
        if binary:
            l = tf.nn.sigmoid_cross_entropy_with_logits(tf.cast(y, tf.float32), logits[:, 0])
            acc = tf.cast(tf.equal(tf.cast(logits[:, 0] > 0, tf.int64), y), tf.float32)
            p1 = tf.nn.sigmoid(logits)
            return tf.reduce_sum(l), tf.reduce_sum(acc), tf.concat([1.0 - p1, p1], axis=1)
        l = tf.keras.losses.sparse_categorical_crossentropy(y, logits, from_logits=True)
        acc = tf.cast(tf.equal(tf.argmax(logits, -1, output_type=tf.int64), y), tf.float32)
        return tf.reduce_sum(l), tf.reduce_sum(acc), tf.nn.softmax(logits)

    def evaluate(X, Y, bs=8192, with_auc=False):
        """(loss, acc) or (loss, acc, auc_macro, auc_per_class)."""
        ls, accs, probs = 0.0, 0.0, []
        for i in range(0, len(X), bs):
            l, a, p = eval_batch(tf.constant(X[i:i + bs]), tf.constant(Y[i:i + bs]))
            ls += float(l)
            accs += float(a)
            if with_auc:
                probs.append(p.numpy())
        if not with_auc:
            return ls / len(X), accs / len(X)
        auc, auc_pc = auc_scores(Y, np.concatenate(probs))
        return ls / len(X), accs / len(X), auc, auc_pc

    qlayers = [l for l in model.dense_layers if l.kernel_quantizer is not None]

    def codes():
        return [l.kernel_codes() for l in qlayers]

    def changed_frac(a, b):
        return [float(tf.reduce_mean(tf.cast(tf.not_equal(x, y), tf.float32))) for x, y in zip(a, b)]

    def weight_stats():
        return [{"w_rms": float(tf.sqrt(tf.reduce_mean(l.kernel ** 2))),
                 "wq_rms": float(tf.sqrt(tf.reduce_mean(l.quantized_kernel() ** 2))),
                 "wq_zero_frac": float(tf.reduce_mean(tf.cast(tf.equal(l.quantized_kernel(), 0.0),
                                                              tf.float32)))}
                for l in model.dense_layers]

    tr_starts = sorted({min(total_steps - args.tr_window, max(0, int(f * total_steps)))
                        for f in (0.02, 0.25, 0.5, 0.75, 0.98)}) if qlayers else []
    tr_windows = {s: [] for s in tr_starts}

    init_val_loss, init_val_acc = evaluate(Xva, yva)
    hist = {"epoch": [], "step": [], "train_loss": [], "val_loss": [], "val_acc": [], "val_auc": [],
            "code_change_epoch": [], "weights": [], "evals": [], "bops": [], "kernel_bits": [],
            "diag": []}
    t0 = time.time()
    step = 0
    diverged = False
    max_train_loss = 0.0
    prev_epoch_codes = codes() if qlayers else None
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
        for b in range(steps_per_epoch):
            if step >= total_steps:
                break
            idx = perm[b * args.batch_size:(b + 1) * args.batch_size]
            f_lr = tf.constant(lr_factor(step, total_steps, args.warmup_frac, args.final_lr_frac,
                                         args.schedule), tf.float32)
            in_window = [s for s in tr_starts if s <= step < s + args.tr_window]
            if in_window:
                before = codes()
            if step in diag_steps:
                loss, rec = diag_step(tf.constant(Xtr[idx]), tf.constant(ytr[idx]), f_lr)
                hist["diag"].append({"step": step, "epoch": epoch, "lr_factor": float(f_lr), **rec})
            else:
                loss = float(train_step(tf.constant(Xtr[idx]), tf.constant(ytr[idx]), f_lr))
            if in_window:
                tr_windows[in_window[0]].append(changed_frac(before, codes()))
            step += 1
            if not math.isfinite(loss):
                diverged = True
                break
            if b + 1 in mid_eval_steps:
                el, ea, eu, _ = evaluate(Xva, yva, with_auc=True)
                hist["evals"].append({"step": step, "epoch_frac": step / steps_per_epoch,
                                      "val_loss": el, "val_acc": ea, "val_auc": eu})
            run_loss += loss
            n_loss += 1
            max_train_loss = max(max_train_loss, loss)
        if diverged:
            break
        vl, va, vu, vu_pc = evaluate(Xva, yva, with_auc=True)
        if args.evals_per_epoch > 1:
            hist["evals"].append({"step": step, "epoch_frac": step / steps_per_epoch,
                                  "val_loss": vl, "val_acc": va, "val_auc": vu})
        hist["val_auc"].append(vu)
        hist["epoch"].append(epoch + 1)
        hist["step"].append(step)
        hist["train_loss"].append(run_loss / max(1, n_loss))
        hist["val_loss"].append(vl)
        hist["val_acc"].append(va)
        hist["weights"].append(weight_stats())
        if hgq:   # as the benchmark's FreeBOPs / ResetMinMax callbacks (epoch end)
            hist["bops"].append(model.bops())
            hist["kernel_bits"].append([l.kernel_bits_mean() for l in model.dense_layers])
            model.reset_minmax()
        if qlayers:
            c = codes()
            hist["code_change_epoch"].append(changed_frac(prev_epoch_codes, c))
            prev_epoch_codes = c
        print(f"[{rid}] epoch {epoch + 1}/{n_epochs} step {step} train {run_loss / max(1, n_loss):.4f} "
              f"val {vl:.4f} acc {va:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if not math.isfinite(vl):
            diverged = True
            break

    final_val_loss = hist["val_loss"][-1] if (hist["val_loss"] and not diverged) else float("nan")
    final_val_acc = hist["val_acc"][-1] if (hist["val_acc"] and not diverged) else float("nan")
    if not diverged and final_val_loss > init_val_loss:
        diverged = True  # trained to a worse state than init
    result = {
        "run_id": rid, "config": cfg, "layers": layer_info,
        "steps_per_epoch": steps_per_epoch, "total_steps": total_steps, "steps_done": step,
        "init_val_loss": init_val_loss, "init_val_acc": init_val_acc,
        "final_val_loss": final_val_loss, "final_val_acc": final_val_acc,
        "best_val_loss": min(hist["val_loss"]) if hist["val_loss"] else float("nan"),
        "best_val_acc": max(hist["val_acc"]) if hist["val_acc"] else float("nan"),
        "final_val_auc": hist["val_auc"][-1] if (hist["val_auc"] and not diverged) else float("nan"),
        "final_val_auc_per_class": vu_pc if (hist["val_auc"] and not diverged) else None,
        "max_train_loss": max_train_loss, "diverged": diverged,
        "final_bops": hist["bops"][-1] if hist["bops"] else None,
        "history": hist,
        "calibration": result_calib,
        "transition_rate": {"layers": [l.name for l in qlayers],
                            "windows": {str(s): v for s, v in tr_windows.items()}},
        "wall_time_s": time.time() - t0,
        "env": {"host": socket.gethostname(), "python": platform.python_version(),
                "tf": tf.__version__, "threads": args.threads, "argv": sys.argv},
    }
    if not diverged:   # end-of-training scale statistics (does the network stay at unit scale?)
        _, pre = model(tf.constant(Xva[:8192]), return_hidden=True)
        result["final_stats"] = [{
            "pre_rms": float(tf.sqrt(tf.reduce_mean(z ** 2))), "pre_absmax": float(tf.reduce_max(tf.abs(z))),
            "w_rms": float(tf.sqrt(tf.reduce_mean(l.kernel ** 2))),
            "w_absmax": float(tf.reduce_max(tf.abs(l.kernel))),
            "b_absmax": float(tf.reduce_max(tf.abs(l.bias))) if l.use_bias else 0.0,
            "act_clip_frac": (float(tf.reduce_mean(tf.cast(z >= model.act_qs[i].s, tf.float32)))
                              if i < len(model.act_qs) and model.act_qs[i] is not None else None),
        } for i, (l, z) in enumerate(zip(model.dense_layers, pre))]
    if args.save_calib and not diverged:
        _, pre = model(tf.constant(Xva[:8192]), return_hidden=True)
        arrs = {}
        sub = np.random.default_rng(0)
        for i, (l, z) in enumerate(zip(model.dense_layers, pre)):
            k = l.kernel.numpy().ravel()
            arrs[f"kernel_absmax_{i}"] = np.abs(k).max()
            # keep files small at large width: a fixed random subsample is enough for the MSE fit
            arrs[f"kernel_{i}"] = k if k.size <= 1_000_000 else sub.choice(k, 1_000_000, replace=False)
            arrs[f"bias_{i}"] = l.bias.numpy()
            if i < len(pre) - 1:
                a_ = np.maximum(z.numpy(), 0).ravel()
                arrs[f"acts_{i}"] = a_ if a_.size <= 1_000_000 else sub.choice(a_, 1_000_000, replace=False)
        os.makedirs(os.path.dirname(os.path.abspath(args.save_calib)), exist_ok=True)
        np.savez(args.save_calib, **arrs)
        result["calib_saved"] = args.save_calib
    if args.save_model and not diverged:
        mpath = (os.path.join(out_dir, "models", rid + ".h5") if args.save_model == "auto"
                 else args.save_model)
        try:
            os.makedirs(os.path.dirname(os.path.abspath(mpath)), exist_ok=True)
        except FileExistsError:       # EOS can report a concurrent mkdir this way
            pass
        (model.inner if hgq else model).save_weights(mpath)
        result["model_saved"] = os.path.abspath(mpath)
    if args.eval_test and not diverged:
        (result["test_loss"], result["test_acc"], result["test_auc"],
         result["test_auc_per_class"]) = evaluate(d["X_test"], d["y_test"], with_auc=True)

    try:
        os.makedirs(out_dir, exist_ok=True)
    except FileExistsError:           # EOS can report a concurrent mkdir this way
        pass
    tmp = out_path + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(result, f, allow_nan=True)
    os.replace(tmp, out_path)
    print(f"wrote {out_path}  final val loss {final_val_loss:.4f} acc {final_val_acc:.4f} "
          f"diverged={diverged} ({time.time() - t0:.0f}s)")
    return out_path


if __name__ == "__main__":
    main()
