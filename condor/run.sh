#!/bin/bash
# HTCondor wrapper: run one training configuration (arguments are passed to hpt.train; a line
# starting with "--module hpt.hls_eval" runs that module instead).
# The conda env (conda-pack tarball) and the dataset are copied to local scratch with xrdcp
# instead of read through the EOS fuse mount: ~100 jobs importing TF from EOS at once gives EIO.
# site settings (HPT_PROJECT, HPT_XRD_BASE, HPT_ENV_TARBALL): condor/site.env, copied next to this
# script by submit.sh (see condor/site.env.example)
#
# Usage (normally only by condor, one invocation per line of sweeps/<sweep>.args, see sweep.sub):
#   run.sh --chunk /path/to/sweeps/chunks/<sweep>/NNNN.txt   run every command line of a chunk file
#   run.sh --arm mup --width 256 --eta0 0.008 ...           run a single hpt.train configuration
#   run.sh --module hpt.hls_eval --result ... --out-dir ... run another module (see sweeps/make_hls_eval.py)
# Each chunk line has the form of the single-run arguments (optionally starting with --module): it is
# split into arguments at spaces / tabs only (no quoting, no glob expansion), so an argument cannot
# contain whitespace.
#
# What happens on the worker node:
#   1. source site.env (transferred by condor into the job's working directory)
#   2. xrdcp the conda-pack env tarball and the dataset to the job's local scratch directory, unpack
#      the env and run conda-unpack (fixes the hard-coded prefixes of the packed env)
#   3. cd to the project checkout on EOS (code is read and results are written through the fuse
#      mount: results/<sweep>/<run_id>.json) and run each configuration, retrying failures
#   4. exit 1 if any run of the chunk failed (condor then retries the job, max_retries in
#      sweep.sub; runs that already wrote their JSON are skipped by hpt.train on the retry)
# stdout/stderr go to $HPT_LOGDIR/<sweep>/<cluster>.<proc>.out/.err on AFS (see sweep.sub).
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
[ -f "$SCRIPT_DIR/site.env" ] && source "$SCRIPT_DIR/site.env"
PROJECT=${HPT_PROJECT:?set HPT_PROJECT in condor/site.env}
XRD_BASE=${HPT_XRD_BASE:?set HPT_XRD_BASE in condor/site.env}
ENV_TARBALL=${HPT_ENV_TARBALL:-env/hpt-env.tar.gz}
# condor provides a per-job local scratch directory (cleaned up after the job); mktemp for local tests
SCRATCH_DIR=${_CONDOR_SCRATCH_DIR:-$(mktemp -d)}
N_CPUS=${_CONDOR_NUM_CPUS:-4}
# limit TF / OpenMP threads to the slot's CPUs (request_cpus in sweep.sub); hpt.train reads HPT_THREADS
export HPT_THREADS=$N_CPUS OMP_NUM_THREADS=$N_CPUS TF_NUM_INTRAOP_THREADS=$N_CPUS TF_CPP_MIN_LOG_LEVEL=2
# do not write __pycache__ into the shared checkout on EOS from hundreds of jobs at once
export PYTHONDONTWRITEBYTECODE=1
echo "host $(hostname) cpus $N_CPUS start $(date)"

fetch() {  # fetch <remote> <local>, with retries
  # xrootd occasionally refuses or drops transfers under load: retry with a random back-off
  for attempt in 1 2 3 4 5; do xrdcp -s -f "$1" "$2" && return 0; sleep $((20 + RANDOM % 60)); done
  return 1
}
# stagger the start: jobs of one cluster often start at the same second and would all hit xrootd at once
sleep $((RANDOM % 30))
fetch "$XRD_BASE/$ENV_TARBALL" "$SCRATCH_DIR/env.tgz" || { echo "env fetch failed" >&2; exit 1; }
mkdir -p "$SCRATCH_DIR/env" && tar xzf "$SCRATCH_DIR/env.tgz" -C "$SCRATCH_DIR/env" && rm -f "$SCRATCH_DIR/env.tgz"
source "$SCRATCH_DIR/env/bin/activate" && conda-unpack
fetch "$XRD_BASE/data/jets_hlf.npz" "$SCRATCH_DIR/jets_hlf.npz" || { echo "data fetch failed" >&2; exit 1; }
echo "env ready $(date)"

cd "$PROJECT" || exit 1
run_one() {  # run_one [--module <python module>] <module arguments...>; up to 3 attempts
  local module=hpt.train
  # --module switch: lets a chunk line run something other than hpt.train (e.g. hpt.hls_eval)
  # with the same env set-up; it must be the first token of the line
  if [ "$1" = "--module" ]; then module=$2; shift 2; fi
  for attempt in 1 2 3; do
    # --data points the module at the local copy of the dataset instead of data/ on EOS; stdin from
    # /dev/null so that nothing the module runs can read (and consume) the chunk file of the loop below
    python -m "$module" "$@" --data "$SCRATCH_DIR/jets_hlf.npz" < /dev/null && return 0
    echo "attempt $attempt failed for: $*" >&2
    sleep $((30 + RANDOM % 60))
  done
  return 1
}
if [ "$1" = "--chunk" ]; then
  # work on a local copy of the chunk file (it lives on EOS and may be regenerated meanwhile)
  cp "$2" "$SCRATCH_DIR/chunk.txt" || exit 1
  n_failed=0
  set -f   # no pathname expansion anywhere below (the array expansion is quoted anyway)
  # one run per line: read -a splits the line at spaces / tabs (default IFS) into an array, without
  # glob expansion; blank lines give an empty array and are skipped
  while read -r -a run_args; do
    [ "${#run_args[@]}" -eq 0 ] && continue
    run_one "${run_args[@]}" || n_failed=$((n_failed + 1))
  done < "$SCRATCH_DIR/chunk.txt"
  echo "end $(date), failed runs: $n_failed"
  [ "$n_failed" = "0" ] || exit 1
  exit 0
fi
run_one "$@" && { echo "end $(date)"; exit 0; }
exit 1
