#!/bin/bash
# Usage: condor/submit.sh sweeps/<name>.args   (logs + submit inputs on AFS: ~/hpt_condor_logs/<name>)
#
# Submits one HTCondor job per line of the args file (lines "<JobFlavour> --chunk <chunk file>",
# written by sweeps/make_sweep.py and the other sweeps/make_*.py generators).
#
# Why the copying: on lxplus the standard schedds refuse submit files whose executable, log or
# input paths are on /eos. So run.sh, sweep.sub, site.env and the job list are copied to a
# per-sweep directory under $HPT_LOGDIR (default ~/hpt_condor_logs, on AFS) and condor_submit runs
# from there. The chunk files themselves stay on EOS: run.sh reads them through the fuse mount on
# the worker node. That is fine: only the files the schedd itself handles (executable, log/output/
# error, transfer_input_files) must avoid /eos; paths inside the job arguments are plain strings.
#
# Prints condor_submit's "N job(s) submitted to cluster C." line, then
# "submitted N jobs from <args file>, logs in <dir>". Needs a valid Kerberos ticket (kinit) so the
# jobs can read/write AFS and EOS with your credentials.
set -e
CONDOR_DIR=$(dirname "$(readlink -f "$0")")      # this script's directory (condor/ of the checkout)
if [ "$#" -ne 1 ]; then echo "usage: condor/submit.sh sweeps/<name>.args" >&2; exit 1; fi
if [ ! -f "$1" ]; then echo "error: args file $1 not found" >&2; exit 1; fi
# sweep.sub always transfers site.env to the job and run.sh needs HPT_PROJECT etc. from it: without it
# every job would fail on the worker node, so stop here instead
if [ ! -f "$CONDOR_DIR/site.env" ]; then
  echo "error: $CONDOR_DIR/site.env not found: create condor/site.env from site.env.example" \
       "(HPT_PROJECT=..., HPT_XRD_BASE=..., see condor/README.md)" >&2
  exit 1
fi
ARGS_FILE=$(readlink -f "$1")
SWEEP_NAME=$(basename "$ARGS_FILE" .args)        # condor batch name hpt_<name> (sweeps/make_sweep.py checks it)
source "$CONDOR_DIR/site.env"
LOGDIR=${HPT_LOGDIR:-$HOME/hpt_condor_logs}/$SWEEP_NAME
mkdir -p "$LOGDIR"
N_JOBS=$(grep -c . "$ARGS_FILE" || true)          # non-empty lines (grep -c exits 1 on zero matches)
if [ "$N_JOBS" = "0" ]; then echo "nothing to submit"; exit 0; fi
# copies, not links: the submitted jobs must not change if the checkout is edited afterwards
cp "$CONDOR_DIR/run.sh" "$LOGDIR/run.sh"; chmod +x "$LOGDIR/run.sh"
cp "$CONDOR_DIR/site.env" "$LOGDIR/site.env"
cp "$ARGS_FILE" "$LOGDIR/jobs.args"
cp "$CONDOR_DIR/sweep.sub" "$LOGDIR/sweep.sub"
cd "$LOGDIR"
# LOGDIR is passed as a submit-file macro: sweep.sub refers to $(LOGDIR) for all its paths
condor_submit -batch-name "hpt_$SWEEP_NAME" LOGDIR="$LOGDIR" sweep.sub
echo "submitted $N_JOBS jobs from $ARGS_FILE, logs in $LOGDIR"
