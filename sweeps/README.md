# Sweep generators

Scripts that turn an experiment definition into HTCondor jobs. All of them end in
`make_sweep.write_jobs`, which

0. refuses to run (exits with an explanation) if `condor_q` shows jobs of the sweep, i.e. with
   batch name `hpt_<sweep>` (see [below](#do-not-regenerate-a-sweep-while-its-jobs-are-queued)),
1. computes each run's id exactly as `hpt.train` does (by parsing the same command line),
2. drops duplicates and **skips runs whose `results/<sweep>/<run_id>.json` already exists**,
3. estimates each remaining run's wall time with `est_cost` and packs the runs into chunks of about
   `HPT_CHUNK_H` hours (first-fit decreasing),
4. writes one command line per run to `sweeps/chunks/<sweep>/NNNN.txt` and one line per chunk,
   `<JobFlavour> --chunk <chunk file>`, to `sweeps/<sweep>.args`,
5. prints `"<sweep>: N runs in grid, M done, K to run in J jobs (~H slot-hours) -> <args file>"`.

`sweeps/*.args` and `sweeps/chunks/` are generated files and are git-ignored.

| script | generates | inputs |
|---|---|---|
| `make_sweep.py` | any LR-grid sweep defined by a config | `configs/<name>.json` (schema: [`configs/README.md`](../configs/README.md)) |
| `make_extra_seeds.py` | more seeds at the +-K grid points around each fitted eta* of an existing sweep (same sweep name) | `results/<sweep>/` |
| `make_transfer_eval.py` | `transfer_eval`: every width trained at the eta* tuned at D=32 and at its own eta*, with test-set evaluation | results of the LR sweeps |
| `make_scale_stats.py` | `[v2_]scale_stats`: muP / u-muP at eta*, logging end-of-training scale statistics | `plots/[v2_]phase{1,2}_*/optimum_all.csv` |
| `make_calib.py` | `v2_calib`: FP32 models at each width's eta*, saved for `v2_latent_repick` | `plots/v2_phase1_fp32/optimum_all.csv` |
| `make_hls.py`, `make_hls_eval.py` | study 6 (hls4ml export / emulation), see [`docs/hls_pipeline.md`](../docs/hls_pipeline.md) | |

Run them from the repository root, with the project's Python environment (they import `hpt` and,
for the ones that read results, `analysis`). Both `python sweeps/make_sweep.py ...` and
`python -m sweeps.make_sweep ...` work; `--help` lists the options. Every generator that calls
`write_jobs` accepts `--force` (see below).

## Generate and submit a sweep

```bash
python -m sweeps.make_sweep configs/wd_grid.json
#   wd_grid: 2376 runs in grid, 0 done, 2376 to run in <J> jobs (~<H> slot-hours) -> .../sweeps/wd_grid.args
condor/submit.sh sweeps/wd_grid.args        # see condor/README.md
condor_q                                    # monitor
```

Useful environment variables (read at import time of `make_sweep.py`):

| variable | default | effect |
|---|---|---|
| `HPT_CHUNK_H` | `5` | target estimated hours per condor job; smaller -> more, shorter jobs |
| `HPT_FLAVOUR` | unset | force one JobFlavour for all jobs; otherwise per chunk: < 1.5 h `longlunch`, < 6 h `workday`, else `tomorrow` |
| `HPT_FORCE_REWRITE` | unset | `1`: rewrite the job lists even if condor still has jobs of the sweep (same as `--force`) |

```bash
HPT_CHUNK_H=1 HPT_FLAVOUR=workday python -m sweeps.make_sweep configs/wd_grid.json
```

## Resubmitting missing runs

Each run writes its result JSON only when it has finished (atomically, via a temporary file), so a
run that crashed, was evicted or hit the wall-time limit leaves nothing behind. To fill the gaps
once the jobs of a sweep have finished, simply regenerate and resubmit:

```bash
python -m sweeps.make_sweep configs/wd_grid.json   # "... <M> done, <K> to run in <J> jobs ..."
HPT_FLAVOUR=tomorrow python -m sweeps.make_sweep configs/wd_grid.json   # if jobs hit the time limit
condor/submit.sh sweeps/wd_grid.args
```

Runs that diverged *do* write a result (with `"diverged": true`) and are not rerun. `hpt.train`
itself also skips a run whose JSON exists, so a run that ends up in two jobs is computed once.

### Do not regenerate a sweep while its jobs are queued

`write_jobs` deletes and rewrites `sweeps/chunks/<sweep>/`, and queued jobs read their chunk file
only when they start (a retried job reads it again), so they would run a different chunk (or fail
to find theirs). The same holds for `make_extra_seeds.py`, which writes into the args file and
chunk directory of the sweep it extends. `write_jobs` therefore first asks `condor_q` for your jobs
with batch name `hpt_<sweep>` (the name `condor/submit.sh` gives them) and, if there are any (idle,
running or held), exits without touching the job lists:

```
wd_grid: refusing to rewrite sweeps/chunks/wd_grid/: condor_q shows 12 job(s) of batch hpt_wd_grid (...)
```

Wait for the jobs to finish (or `condor_rm` them), then regenerate. To rewrite anyway, pass
`--force` or set `HPT_FORCE_REWRITE=1`. If `condor_q` is not installed or fails (e.g. off lxplus,
or the schedd does not answer), a note is printed to stderr and the job lists are written. The
check sees only the jobs of the schedd `condor_q` queries by default (on lxplus: your schedd).
`make_hls_eval.py` writes its chunks itself; it can call `make_sweep.check_not_queued` the same way.

## The cost model (`est_cost`)

`est_cost(width, epochs, precision, arch, depth)` estimates the wall seconds of one run on a 4-core
lxbatch slot: a constant per-run overhead plus a term proportional to `width^2` (the D x D hidden
matmuls dominate), scaled linearly with `epochs / 15`, larger for quantised precisions, and linear
in the number of residual blocks for `arch=resmlp`. The constants were fitted to measured run times
(phase1/phase2 for MLPs, the `wd_pilot` sweep for residual MLPs). For residual MLPs the ~20 s
start-up appears twice (once inside the fitted 15-epoch cost, once as the per-run overhead); this is
kept on purpose because the resmlp constants were fitted that way. The estimate only drives chunk
packing and the JobFlavour choice, so a factor ~1.5 accuracy is enough. When adding a new kind of
model whose run time differs a lot, run a small timing pilot (cf. `configs/wd_pilot.json`) and
recalibrate; otherwise chunks may exceed their JobFlavour's wall-time limit.
