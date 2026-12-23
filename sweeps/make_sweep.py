"""Expand a sweep config (configs/<name>.json) into an HTCondor args file, skipping finished runs.

Purpose
    Turn a declarative grid (arms x widths x precisions x ... x learning rates) into the list of
    `python -m hpt.train ...` command lines that still have to run, pack those command lines into
    chunks of roughly HPT_CHUNK_H hours, and write one HTCondor job per chunk.

Input: a config JSON (schema in configs/README.md):
{
  "sweep": "phase1_fp32",
  "grid": {"arm": [...], "width": [...], "precision": [...], "scale_mode": [...], "seed": [...]},
  "eta0": {"<arm>": {"center": 2e-3, "k_min": -8, "k_max": 8, "step": 0.5}},   # eta0 = center * 2^(k*step)
  "fixed": {"epochs": 15},                         # any other hpt.train option
  "max_width_per_arm": {"sp": 2048},               # optional
  "extra_grids": [{"grid": {...}, "eta0": {...}}]  # optional additional blocks (same "fixed")
}

Outputs
    sweeps/<sweep>.args            one line per condor job: "<JobFlavour> --chunk <chunk file>"
    sweeps/chunks/<sweep>/NNNN.txt one hpt.train command line (without "python -m hpt.train") per run
    stdout                         "<sweep>: N runs in grid, M done, K to run in J jobs (~H slot-hours) -> <args>"
                                   (other tooling greps the "runs in grid" line: keep its format)

Usage
    python sweeps/make_sweep.py configs/phase1_fp32.json   ->  sweeps/phase1_fp32.args
    python -m sweeps.make_sweep configs/phase1_fp32.json [OUT_DIR] [--force]
    condor/submit.sh sweeps/phase1_fp32.args

Environment
    HPT_CHUNK_H        target estimated CPU hours per condor job (default 5)
    HPT_FLAVOUR        force one JobFlavour for every job (e.g. "tomorrow" when resubmitting stragglers)
    HPT_FORCE_REWRITE  "1": rewrite the job lists even if condor_q shows queued / running jobs of the
                       sweep (same as --force), see check_not_queued

The helpers write_jobs, to_cli, check_not_queued, PROJECT, CHUNK_BUDGET_S and FLAVOUR are imported
by the other sweeps/make_*.py generators, so their names and behaviour are part of the interface.
"""
import argparse
import itertools
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hpt.train import CONFIG_KEYS, parse_args, run_id  # noqa: E402

FLAVOUR = os.environ.get("HPT_FLAVOUR")  # force a JobFlavour, e.g. for resubmissions
# Estimated CPU seconds per condor job. Many short runs are packed into one job ("chunk") because
# every job pays a fixed start-up cost (fetching and unpacking the ~GB env tarball, see condor/run.sh)
# and because the schedd copes better with tens of jobs than with thousands.
CHUNK_BUDGET_S = float(os.environ.get("HPT_CHUNK_H", "5")) * 3600   # estimated CPU seconds per condor job (runs are packed into chunks)


def est_cost(width, epochs, precision="fp32", arch="mlp", depth=3):
    """Estimated wall seconds of one run on a 4-core lxbatch slot, including ~20 s python/TF start-up.
    Calibrated on phase1/phase2 (fp32 D=2048 ~3400 s; quantised D=1024 ~1050 s, D=64 ~65 s) and on
    resmlp timings at D=128 (L=32: fp32 ~0.15 s/step, fixed4 ~0.4 s/step, overhead dominated).

    The estimate is only used to pack runs into chunks and to pick a JobFlavour (wall-time class),
    so it needs to be right within a factor ~1.5, not exact. Model: a constant per-run overhead plus
    a term proportional to width^2 (the D x D hidden matmuls dominate), scaled linearly with the
    number of epochs relative to the 15-epoch calibration runs. Quantised runs (any precision other
    than fp32) are slower because of the fake-quantisation ops. Residual MLPs scale linearly with
    the number of blocks (depth). If you change the protocol substantially (batch size, model
    shape), re-calibrate the constants from the run times of a small pilot sweep (cf. wd_pilot).
    """
    is_quantised = precision != "fp32"
    # cost_15_epochs: estimated seconds of a 15-epoch run, excluding the ~20 s process start-up
    if arch == "resmlp":     # calibrated on wd_pilot (D 64..1024 x L 2..32, lxbatch)
        # Note: the leading 20 duplicates the start-up term added in the return statement below (and
        # is scaled with epochs / 15). It is deliberately left in: the resmlp constants were fitted
        # with it, so the estimates (and hence the chunking of existing sweeps) stay as calibrated.
        cost_15_epochs = 20 + (13 * depth + 5.5e-4 * width ** 2 * depth if is_quantised
                               else 6 * depth + 4.3e-4 * width ** 2 * depth)
    elif is_quantised:
        cost_15_epochs = 60 + 0.0009 * width ** 2
    else:
        cost_15_epochs = 30 + 0.0008 * width ** 2
    return 20 + cost_15_epochs * epochs / 15


def eta_grid(spec):
    """Learning rates of one arm: center * 2^(k * step) for integer k = k_min, ..., k_max.

    A geometric grid centred on a guess of the optimum: with step 0.5 neighbouring points are
    sqrt(2) apart, and k_min = -10, k_max = 10 covers +-5 octaves (21 points). Values are rounded to
    6 significant digits so that the same grid point always gives the same --eta0 string (and hence
    the same run id), independently of floating-point noise in 2**x.
    """
    k_bounds = []
    for key in ("k_min", "k_max"):
        k = spec[key]
        # k counts grid steps; the step size itself is "step". Integral floats (10.0) are accepted.
        if isinstance(k, bool) or not (isinstance(k, int) or (isinstance(k, float) and k.is_integer())):
            raise ValueError(f"eta0 grid: {key} must be an integer (it counts grid steps of size "
                             f"'step'), got {k!r} in {spec}")
        k_bounds.append(int(k))
    k_min, k_max = k_bounds
    return [float(f"{spec['center'] * 2 ** (k * spec.get('step', 0.5)):.6g}") for k in range(k_min, k_max + 1)]


def to_cli(cfg):
    """Turn a dict of hpt.train options into argv tokens: {"scale_mode": "auto"} -> ["--scale-mode", "auto"].

    Booleans become bare flags (True -> "--flag", False -> omitted); None values are omitted.
    """
    cli_tokens = []
    for option, value in cfg.items():
        flag = "--" + option.replace("_", "-")
        if isinstance(value, bool):
            if value:
                cli_tokens.append(flag)
        elif value is not None:
            cli_tokens += [flag, str(value)]
    return cli_tokens


def expand(conf):
    """Yield one dict of hpt.train options per run of the config (Cartesian product x eta grid).

    The main block ("grid" + "eta0") and every entry of "extra_grids" are expanded independently:
    all combinations of the block's grid values, and for each combination the eta grid of its arm.
    "fixed" options are applied to every block, but a key that also appears in a block's grid wins.
    Combinations wider than max_width_per_arm[arm] are dropped. Duplicates (the same run listed in
    two blocks) are removed later by write_jobs via the run id.
    """
    grid = conf["grid"]
    blocks = [{"grid": grid, "eta0": conf["eta0"]}] + conf.get("extra_grids", [])
    for block in blocks:
        grid_keys = list(block["grid"])
        for combo in itertools.product(*(block["grid"][key] for key in grid_keys)):
            grid_point = dict(zip(grid_keys, combo))
            if grid_point["width"] > conf.get("max_width_per_arm", {}).get(grid_point["arm"], 10 ** 9):
                continue
            for eta in eta_grid(block["eta0"][grid_point["arm"]]):
                yield {**conf.get("fixed", {}), **grid_point, "eta0": eta}


# repository root (parent of sweeps/); results/, sweeps/ and sweeps/chunks/ are resolved against it
PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# condor/submit.sh submits sweeps/<name>.args with batch name "hpt_<name>" (condor_submit -batch-name)
BATCH_PREFIX = "hpt_"


def check_not_queued(sweep, force=False):
    """Refuse (SystemExit) to rewrite the job lists of `sweep` while condor still has jobs of it.

    Queued jobs read their chunk file (sweeps/chunks/<sweep>/NNNN.txt) only when they start, and a
    retried job (max_retries in condor/sweep.sub) reads it again, so rewriting the chunks under
    queued, running or held jobs silently changes what they run. The jobs are found with
    `condor_q` (your own jobs on the default schedd) by their batch name "hpt_<sweep>", the name
    condor/submit.sh gives them. `sweep` is the base name of the args file (sweeps/<sweep>.args).

    Override with force=True (--force of the generators) or HPT_FORCE_REWRITE=1 in the environment,
    e.g. after `condor_rm` or when the queued jobs are meant to pick up the new chunks. If condor_q
    is not available or fails (e.g. not on an lxplus node), a note is printed to stderr and the
    check passes. Messages go to stderr so that the generators' stdout is unchanged.
    """
    if force or os.environ.get("HPT_FORCE_REWRITE") == "1":
        return
    batch_name = BATCH_PREFIX + sweep
    # ClassAd string literal: escape backslashes and quotes (sweep names normally contain neither)
    batch_literal = batch_name.replace("\\", "\\\\").replace('"', '\\"')
    command = ["condor_q", "-constraint", f'JobBatchName =?= "{batch_literal}"',
               "-af", "ClusterId", "ProcId", "JobStatus"]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as error:   # not installed, timed out, ...
        print(f"note: could not check for queued condor jobs of {batch_name} ({error}); "
              f"rewriting the job lists of {sweep} anyway", file=sys.stderr)
        return
    if result.returncode != 0:
        print(f"note: condor_q failed (exit code {result.returncode}: {result.stderr.strip()[:300]}); "
              f"could not check for queued condor jobs of {batch_name}, rewriting the job lists of "
              f"{sweep} anyway", file=sys.stderr)
        return
    jobs = [line.split() for line in result.stdout.splitlines() if line.strip()]
    if not jobs:
        return
    # JobStatus codes: 1 idle, 2 running, 3 removed, 4 completed, 5 held, 6 transferring output, 7 suspended
    status_names = {"1": "idle", "2": "running", "5": "held"}
    counts = {}
    for job in jobs:
        status = status_names.get(job[2] if len(job) > 2 else "", "other")
        counts[status] = counts.get(status, 0) + 1
    clusters = sorted({job[0] for job in jobs})
    sys.exit(f"{sweep}: refusing to rewrite sweeps/chunks/{sweep}/: condor_q shows {len(jobs)} job(s) "
             f"of batch {batch_name} ({', '.join(f'{n} {s}' for s, n in sorted(counts.items()))}; "
             f"cluster(s) {' '.join(clusters)}). Queued jobs read their chunk file only when they "
             f"start (and again on a retry), so they would run the new chunks instead of theirs.\n"
             f"Wait until they have finished, or condor_rm {' '.join(clusters)}, then regenerate. To "
             f"rewrite anyway, pass --force or set HPT_FORCE_REWRITE=1.")


def write_jobs(sweep, runs, out_dir=None, force=False):
    """Pack runs into condor chunks and write sweeps/<sweep>.args. Skips runs whose result exists.

    runs: iterable of dicts of hpt.train options (without --sweep). Returns (n_total, n_todo, n_jobs).
    force: rewrite the job lists even if condor_q shows jobs of the sweep (see check_not_queued).

    A run is "done" when results/<sweep>/<run_id>.json exists. hpt.train writes that file only at
    the end of a run, so crashed / evicted runs have no JSON and are picked up again simply by
    re-running the generator and resubmitting. The run id is computed exactly as hpt.train does it
    (by parsing the same command line), so it is stable across re-generations.

    Note: the chunk directory sweeps/chunks/<sweep>/ is emptied and rewritten on every call. To
    protect queued jobs, which read their chunk file only when they start, write_jobs first calls
    check_not_queued and exits if condor_q shows jobs of the sweep (unless force / HPT_FORCE_REWRITE=1).
    """
    check_not_queued(sweep, force)
    result_dir = os.path.join(PROJECT, "results", sweep)
    finished_files = set(os.listdir(result_dir)) if os.path.isdir(result_dir) else set()
    todo, n_total, seen_run_ids = [], 0, set()
    for run_options in runs:
        cli = to_cli(run_options) + ["--sweep", sweep]
        args = parse_args(cli)                      # same defaults as the actual run
        cfg = {key: getattr(args, key) for key in CONFIG_KEYS}
        this_run_id = run_id(cfg)
        if this_run_id in seen_run_ids:          # identical config listed twice
            continue
        seen_run_ids.add(this_run_id)
        n_total += 1
        if this_run_id + ".json" in finished_files:
            continue
        todo.append((est_cost(args.width, args.epochs, args.precision, args.arch, args.depth), " ".join(cli)))
    # pack runs into chunks of ~CHUNK_BUDGET_S (first-fit decreasing), one condor job per chunk:
    # take the runs from longest to shortest and put each into the first chunk that still has room.
    # A run longer than the budget gets a chunk of its own.
    todo.sort(key=lambda item: -item[0])
    chunks = []                                 # each chunk: [estimated seconds, [command lines]]
    for cost, cli in todo:
        for chunk in chunks:
            if chunk[0] + cost <= CHUNK_BUDGET_S:
                chunk[0] += cost
                chunk[1].append(cli)
                break
        else:
            chunks.append([cost, [cli]])
    chunk_dir = os.path.join(PROJECT, "sweeps", "chunks", sweep)
    os.makedirs(chunk_dir, exist_ok=True)
    for stale_name in os.listdir(chunk_dir):    # remove chunk files of the previous generation
        os.remove(os.path.join(chunk_dir, stale_name))
    lines = []
    for chunk_index, (chunk_cost, chunk_clis) in enumerate(chunks):
        path = os.path.join(chunk_dir, f"{chunk_index:04d}.txt")
        with open(path, "w") as chunk_file:
            chunk_file.write("\n".join(chunk_clis) + "\n")
        # CERN JobFlavour = max wall time: longlunch 2 h, workday 8 h, tomorrow 1 day. The thresholds
        # leave head room because est_cost is approximate and lxbatch nodes differ in speed.
        flavour = FLAVOUR or ("longlunch" if chunk_cost < 1.5 * 3600
                              else "workday" if chunk_cost < 6 * 3600 else "tomorrow")
        lines.append(f"{flavour} --chunk {path}")
    out = os.path.join(out_dir or os.path.join(PROJECT, "sweeps"), sweep + ".args")
    with open(out, "w") as args_file:
        args_file.write("\n".join(lines) + ("\n" if lines else ""))
    total_slot_hours = sum(chunk[0] for chunk in chunks) / 3600
    print(f"{sweep}: {n_total} runs in grid, {n_total - len(todo)} done, {len(todo)} to run in "
          f"{len(chunks)} jobs (~{total_slot_hours:.0f} slot-hours) -> {out}")
    return n_total, len(todo), len(chunks)


def main(argv=None):
    """Command line: expand configs/<name>.json and write <out_dir or sweeps/>/<sweep>.args."""
    parser = argparse.ArgumentParser(
        description="Expand a sweep config into HTCondor job lists (sweeps/<sweep>.args + "
                    "sweeps/chunks/<sweep>/), skipping runs whose result JSON exists.")
    parser.add_argument("config", help="sweep config, e.g. configs/wd_grid.json (schema: configs/README.md)")
    parser.add_argument("out_dir", nargs="?", default=None,
                        help="directory for the .args file (default: sweeps/); chunks always go to sweeps/chunks/")
    parser.add_argument("--force", action="store_true",
                        help="rewrite the job lists even if condor_q shows queued / running jobs of this "
                             "sweep (same as HPT_FORCE_REWRITE=1)")
    args = parser.parse_args(argv)
    with open(args.config) as config_file:
        conf = json.load(config_file)
    return write_jobs(conf["sweep"], expand(conf), args.out_dir, force=args.force)


if __name__ == "__main__":
    main()
