"""Condor jobs for study 6's emulation: one hpt.hls_eval per trained model with a saved model.

python -m sweeps.make_hls_eval hls_width [hls_bench_lr hls_bench ...]
-> sweeps/hls_eval_<sweep>.args (chunks in sweeps/chunks/hls_eval_<sweep>/), results in
   results/hls_eval/<sweep>/<run id>.json. Models already evaluated or diverged are skipped.

Pipeline position: after the training sweeps of sweeps/make_hls.py have finished; the .args file is
submitted like the other sweeps (condor/), and analysis/hls_degradation.py reads the results.
Evaluations are packed into chunks of at most CHUNK_BUDGET_S estimated seconds (first-fit decreasing on
est_cost); each chunk becomes one condor job whose job flavour is chosen from its estimated duration.
Like make_sweep.write_jobs, it refuses to rewrite the chunks while condor has queued jobs of
hls_eval_<sweep> (override: HPT_FORCE_REWRITE=1).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sweeps.make_sweep import CHUNK_BUDGET_S, FLAVOUR, PROJECT, check_not_queued  # noqa: E402

N_TEST = 166000
N_POLICIES = 9                       # auto, standard, default16, scan12..24 (exact apart)
HLS4ML_MAC_PER_S = 1.5e7   # hls4ml predict on lxbatch (measured; ~5e7 on lxplus)


def macs(cfg):
    """Multiply-accumulates per event of the MLP described by a run config."""
    width = int(cfg["width"])
    hidden_dims = cfg.get("hidden_dims") or ""
    if hidden_dims:
        dims = [max(1, round(int(h) * width / 64)) for h in hidden_dims.split(",")]
    else:
        dims = [width] * int(cfg.get("depth", 3))
    n_out = 1 if cfg.get("task", "multiclass") != "multiclass" else 5
    sizes = [16] + dims + [n_out]
    return sum(a * b for a, b in zip(sizes[:-1], sizes[1:]))


def est_cost(cfg):
    """seconds of one hls_eval (calibrated on lxplus: hls4ml predict ~5e7 MAC/s, compile ~5 s,
    emulator ~3e9 MAC/s (conservative), slow path (FP32 under narrow policies) ~2e9 products/s;
    hls4ml cross-check of default16 and scan12 only)."""
    m = macs(cfg)
    t = 90                                            # start-up, model load, Python predictions
    if cfg["precision"] == "hgq":
        return t + 30 + min(1200, N_TEST * m / HLS4ML_MAC_PER_S)
    n_pol = N_POLICIES
    width = int(cfg["width"])
    # log2(width) even <=> width = 4^k
    if cfg["arm"] == "umup" and not cfg.get("hidden_dims") and int(round((width).bit_length() - 1)) % 2 == 0:
        n_pol *= 2                                    # sqrt(2/fan_in) not a power of two: fixed + float
    t += 5 + min(60, min(50000, N_TEST) * m / HLS4ML_MAC_PER_S)                   # exact check
    per_policy = 3 + N_TEST * m / 3e9                           # emulation (measured ~5e9 MAC/s)
    if cfg["precision"] == "fp32":
        per_policy += min(N_TEST * m, 1e11) / 2e9
    check = 2 * (n_pol // N_POLICIES) * (6 + min(20, 20000 * m / HLS4ML_MAC_PER_S))  # default16, scan12
    return t + n_pol * per_policy + check


def main(sweeps):
    """Write the chunk files and the .args file of every sweep name in `sweeps`."""
    for sweep in sweeps:
        res_dir = os.path.join(PROJECT, "results", sweep)
        out_dir = os.path.join(PROJECT, "results", "hls_eval", sweep)
        done = set(os.listdir(out_dir)) if os.path.isdir(out_dir) else set()
        todo, n_models, n_diverged = [], 0, 0
        for f in sorted(os.listdir(res_dir)):
            if not f.endswith(".json"):
                continue
            result = json.load(open(os.path.join(res_dir, f)))
            if not result.get("model_saved"):
                n_diverged += bool(result.get("diverged"))
                continue
            n_models += 1
            if f in done:                             # hls_eval output has the same file name
                continue
            line = f"--module hpt.hls_eval --result {os.path.join(res_dir, f)} --out-dir {out_dir}"
            todo.append((est_cost(result["config"]), line))
        # first-fit decreasing bin packing into chunks of at most CHUNK_BUDGET_S seconds
        todo.sort(key=lambda t: -t[0])
        chunks = []                                   # [estimated seconds, [job lines]]
        for cost, line in todo:
            for chunk in chunks:
                if chunk[0] + cost <= CHUNK_BUDGET_S:
                    chunk[0] += cost
                    chunk[1].append(line)
                    break
            else:
                chunks.append([cost, [line]])
        name = f"hls_eval_{sweep}"
        check_not_queued(name)                        # queued jobs would read the rewritten chunks
        chunk_dir = os.path.join(PROJECT, "sweeps", "chunks", name)
        os.makedirs(chunk_dir, exist_ok=True)
        for f in os.listdir(chunk_dir):               # drop stale chunks of a previous call
            os.remove(os.path.join(chunk_dir, f))
        lines = []
        for i, (cost, chunk_lines) in enumerate(chunks):
            path = os.path.join(chunk_dir, f"{i:04d}.txt")
            with open(path, "w") as fh:
                fh.write("\n".join(chunk_lines) + "\n")
            flavour = FLAVOUR or ("longlunch" if cost < 1.5 * 3600 else "workday" if cost < 6 * 3600
                                  else "tomorrow")
            lines.append(f"{flavour} --chunk {path}")
        out = os.path.join(PROJECT, "sweeps", name + ".args")
        with open(out, "w") as fh:
            fh.write("\n".join(lines) + ("\n" if lines else ""))
        print(f"{name}: {n_models} saved models ({n_diverged} diverged runs without), {len(todo)} to evaluate in "
              f"{len(chunks)} jobs (~{sum(c[0] for c in chunks) / 3600:.0f} slot-hours) -> {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
