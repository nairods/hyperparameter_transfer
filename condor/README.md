# HTCondor on CERN lxplus

| file | role |
|---|---|
| `submit.sh` | submits `sweeps/<sweep>.args`, one job per line |
| `sweep.sub` | HTCondor submit description used by `submit.sh` |
| `run.sh` | job wrapper executed on the worker node |
| `site.env.example` | template for the site-specific settings `site.env` (git-ignored) |

Job lists (`sweeps/<sweep>.args` and `sweeps/chunks/<sweep>/`) are produced by the generators in
[`../sweeps/`](../sweeps/README.md).

## One-time setup

1. **Site settings.** `cp condor/site.env.example condor/site.env` and edit:

   | variable | meaning |
   |---|---|
   | `HPT_PROJECT` | the checkout as the batch nodes see it (EOS fuse path, e.g. `/eos/home-X/USER/hyperparameter_transfer`); jobs `cd` here, read the code and write `results/` |
   | `HPT_XRD_BASE` | xrootd URL of the same directory, e.g. `root://eosuser.cern.ch//eos/user/X/USER/hyperparameter_transfer` (note the double slash and the `/eos/user/X/...` form) |
   | `HPT_ENV_TARBALL` | conda-pack tarball, relative to `HPT_XRD_BASE` (default `env/hpt-env.tar.gz`) |
   | `HPT_LOGDIR` | where submit inputs and logs go; **must be on AFS**, default `~/hpt_condor_logs` |

   `site.env` is sourced by bash (`VAR=value`, no spaces). `HPT_CHUNK_H` / `HPT_FLAVOUR` are read
   by the sweep generator, not here; export them in your shell when generating a sweep.

2. **Packed environment.** Build a conda-pack tarball of the project environment and put it at
   `$HPT_PROJECT/$HPT_ENV_TARBALL`:

   ```bash
   pip install --target /tmp/cpack conda-pack
   PYTHONPATH=/tmp/cpack python -c "import sys; from conda_pack.cli import main; \
     sys.argv=['conda-pack','-n','hpt','-o','env/hpt-env.tar.gz']; main()"
   ```

   Rebuild it whenever packages in the environment change (the code itself is not in the tarball:
   jobs run the checkout under `HPT_PROJECT`).

3. **Dataset.** `python -m hpt.data` writes `data/jets_hlf.npz`; jobs copy it from
   `$HPT_XRD_BASE/data/jets_hlf.npz`.

## Submitting

```bash
python -m sweeps.make_sweep configs/<name>.json      # -> sweeps/<name>.args
condor/submit.sh sweeps/<name>.args
#   N job(s) submitted to cluster C.
#   submitted N jobs from .../sweeps/<name>.args, logs in ~/hpt_condor_logs/<name>
condor_q                                              # batch name hpt_<name>
```

`submit.sh` copies `run.sh`, `sweep.sub`, `site.env` and the args file (as `jobs.args`) into
`$HPT_LOGDIR/<name>/` and runs `condor_submit` there. Each args line is
`<JobFlavour> --chunk <chunk file>`; `sweep.sub` turns the first word into `+JobFlavour` and the
rest into the arguments of `run.sh`. Jobs request 4 CPUs and 6 GB of memory and are retried up to
twice (`max_retries`) if `run.sh` exits non-zero.

If an args file is empty (everything done) `submit.sh` prints `nothing to submit`. Without
`condor/site.env` it stops before submitting anything (`sweep.sub` always transfers `site.env`, and
`run.sh` needs `HPT_PROJECT` / `HPT_XRD_BASE` from it): create it from `site.env.example` first.

## What `run.sh` does on the worker node

1. Sources `site.env` (transferred next to `run.sh` by condor).
2. Sleeps 0-30 s (so the jobs of a cluster do not all hit xrootd in the same second), then copies
   the env tarball and the dataset to the job's local scratch directory (`$_CONDOR_SCRATCH_DIR`)
   with `xrdcp`, retrying up to 5 times; unpacks the env, activates it and runs `conda-unpack`.
3. Sets the thread counts (`HPT_THREADS`, `OMP_NUM_THREADS`, `TF_NUM_INTRAOP_THREADS`) to the
   slot's CPU count, disables `.pyc` writing into the shared checkout, and `cd`s to `HPT_PROJECT`.
4. For `--chunk FILE`, runs every line of (a local copy of) the chunk file as
   `python -m hpt.train <line> --data <local dataset>`, each with up to 3 attempts. A line starting
   with `--module M` runs `python -m M` instead (used for `hpt.hls_eval`, see
   `sweeps/make_hls_eval.py`). Without `--chunk`, the arguments are treated as a single such line.
   A line is split into arguments at spaces and tabs only: no quoting, no glob expansion (`[64]` or
   `*` stay literal), so an argument cannot contain whitespace. Blank lines are skipped; a last
   line without a trailing newline is ignored (the generators always end the file with one). The
   runs get `/dev/null` as stdin, so they cannot consume the rest of the chunk file.
5. Prints `end <date>, failed runs: <n>` and exits 1 if any run failed, so condor retries the job;
   runs that already wrote their result are skipped on the retry.

Results are written by `hpt.train` directly to `$HPT_PROJECT/results/<sweep>/<run_id>.json`
through the EOS fuse mount.

## Logs

`$HPT_LOGDIR/<sweep>/` (default `~/hpt_condor_logs/<sweep>/`):

- `<cluster>.<proc>.out` / `.err`: stdout / stderr of each job (host, timings, per-run output,
  `attempt N failed for: ...` messages)
- `<cluster>.log`: the HTCondor event log of the cluster
- `run.sh`, `sweep.sub`, `site.env`, `jobs.args`: the exact inputs of the last submission of that sweep

## lxplus gotchas

- **No `/eos` paths in submit files.** The standard lxplus schedds refuse submit descriptions whose
  executable, log/output/error or queue-from file is on EOS. That is why `submit.sh` copies
  everything to AFS first. Paths that only appear inside job *arguments* (the chunk files) are
  fine: jobs read and write EOS through the fuse mount at run time.
- **TensorFlow import from EOS gives `EIO`.** About 100 jobs importing TensorFlow from a conda env on
  the EOS fuse mount at the same time fail with `OSError: [Errno 5] Input/output error` (and start
  very slowly). Hence the conda-pack tarball copied with `xrdcp` and unpacked on local scratch.
  The dataset is copied the same way.
- **Chunking.** Every job fetches (~1 GB) and unpacks the env before its first run, so many short runs are packed into one
  job of about `HPT_CHUNK_H` hours (default 5). The JobFlavour (`longlunch` 2 h, `workday` 8 h,
  `tomorrow` 1 day) is chosen per chunk from the estimated cost; force one with `HPT_FLAVOUR` when
  jobs hit the wall-time limit.
- **Do not regenerate a sweep while its jobs are queued or running**: the chunk files are rewritten
  and queued jobs would pick up the new contents. The generators check this with `condor_q` (batch
  name `hpt_<sweep>`) and refuse unless given `--force` / `HPT_FORCE_REWRITE=1`, see
  [`../sweeps/README.md`](../sweeps/README.md#do-not-regenerate-a-sweep-while-its-jobs-are-queued).
- **Kerberos / AFS.** Submit from lxplus with a valid Kerberos ticket (`klist`; renew with `kinit`).
  HTCondor at CERN forwards your credentials to the jobs, which need them to write their logs on
  AFS and to read/write EOS. Jobs submitted with an expired ticket can fail to access AFS / EOS.
- **pytest is not in the `fb-keras2` env**: see [`../tests/README.md`](../tests/README.md).
