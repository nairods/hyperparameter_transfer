"""Condor jobs for study 6's emulation: one hpt.hls_eval per trained model with a saved model.

python -m sweeps.make_hls_eval hls_width [hls_bench_lr hls_bench ...]
-> sweeps/hls_eval_<sweep>.args (chunks in sweeps/chunks/hls_eval_<sweep>/), results in
   results/hls_eval/<sweep>/<run id>.json. Models already evaluated or diverged are skipped.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sweeps.make_sweep import CHUNK_BUDGET_S, FLAVOUR, PROJECT  # noqa: E402

N_TEST = 166000
N_POLICIES = 9                       # auto, standard, default16, scan12..24 (exact apart)
HLS4ML_MAC_PER_S = 1.5e7   # hls4ml predict on lxbatch (measured; ~5e7 on lxplus)


def macs(cfg):
    w = int(cfg["width"])
    hd = cfg.get("hidden_dims") or ""
    if hd:
        dims = [max(1, round(int(h) * w / 64)) for h in hd.split(",")]
    else:
        dims = [w] * int(cfg.get("depth", 3))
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
    w = int(cfg["width"])
    if cfg["arm"] == "umup" and not cfg.get("hidden_dims") and int(round((w).bit_length() - 1)) % 2 == 0:
        n_pol *= 2                                    # sqrt(2/fan_in) not a power of two: fixed + float
    t += 5 + min(60, min(50000, N_TEST) * m / HLS4ML_MAC_PER_S)                   # exact check
    per = 3 + N_TEST * m / 3e9                                  # emulation (measured ~5e9 MAC/s)
    if cfg["precision"] == "fp32":
        per += min(N_TEST * m, 1e11) / 2e9
    check = 2 * (n_pol // N_POLICIES) * (6 + min(20, 20000 * m / HLS4ML_MAC_PER_S))  # default16, scan12
    return t + n_pol * per + check


def main(sweeps):
    for sweep in sweeps:
        res_dir = os.path.join(PROJECT, "results", sweep)
        out_dir = os.path.join(PROJECT, "results", "hls_eval", sweep)
        done = set(os.listdir(out_dir)) if os.path.isdir(out_dir) else set()
        todo, n_models, n_div = [], 0, 0
        for f in sorted(os.listdir(res_dir)):
            if not f.endswith(".json"):
                continue
            r = json.load(open(os.path.join(res_dir, f)))
            if not r.get("model_saved"):
                n_div += bool(r.get("diverged"))
                continue
            n_models += 1
            if f in done:
                continue
            line = f"--module hpt.hls_eval --result {os.path.join(res_dir, f)} --out-dir {out_dir}"
            todo.append((est_cost(r["config"]), line))
        todo.sort(key=lambda t: -t[0])
        chunks = []
        for cost, line in todo:
            for ch in chunks:
                if ch[0] + cost <= CHUNK_BUDGET_S:
                    ch[0] += cost
                    ch[1].append(line)
                    break
            else:
                chunks.append([cost, [line]])
        name = f"hls_eval_{sweep}"
        chunk_dir = os.path.join(PROJECT, "sweeps", "chunks", name)
        os.makedirs(chunk_dir, exist_ok=True)
        for f in os.listdir(chunk_dir):
            os.remove(os.path.join(chunk_dir, f))
        lines = []
        for i, (cost, ls) in enumerate(chunks):
            path = os.path.join(chunk_dir, f"{i:04d}.txt")
            with open(path, "w") as fh:
                fh.write("\n".join(ls) + "\n")
            flav = FLAVOUR or ("longlunch" if cost < 1.5 * 3600 else "workday" if cost < 6 * 3600 else "tomorrow")
            lines.append(f"{flav} --chunk {path}")
        out = os.path.join(PROJECT, "sweeps", name + ".args")
        with open(out, "w") as fh:
            fh.write("\n".join(lines) + ("\n" if lines else ""))
        print(f"{name}: {n_models} saved models ({n_div} diverged runs without), {len(todo)} to evaluate in "
              f"{len(chunks)} jobs (~{sum(c[0] for c in chunks) / 3600:.0f} slot-hours) -> {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
