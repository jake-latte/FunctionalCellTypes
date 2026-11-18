#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════════════
#  FunctionalCellTypes — the large_data preset (N = 64 .. 1024 at fixed nu, alpha) as an array
#
#  The same array job as jobs/fct_exp.sh: one array task trains one setting
#  (`python -m fct exp run ROOT --index $TASK --stage train`), so the five N of the preset are
#  tasks 0..4. This file only fixes its own job name, log prefix and resources.
#
#  Usage and environment overrides are those of jobs/fct_exp.sh:
#    python -m fct exp init ROOT --preset large_data         # once, writes ROOT/exp.json
#    bash jobs/large_data.sh ROOT --dry-run [--index X]      # print the sbatch command
#    bash jobs/large_data.sh ROOT --submit [--index X]       # X = N (one setting) or A:B (A .. B-1)
#    bash jobs/large_data.sh ROOT --list | --status
#
#  Resources. One GPU on the default gpu partition: any GPU except the excluded sm_61 (Quadro P5000) nodes. The cost of
#  a setting grows like N^3 (the forward and backward passes are P x D x N products, with P and
#  D proportional to N), so N = 1024 sets the limit and the smaller settings finish in a fraction
#  of it. The preset trains in float32 (see its description for why that is safe). Measured on
#  an NVIDIA RTX 4500 Ada (24 GB), B = 8, N = 1024 (P = 2048, D = 1024), SGLD:
#    - 0.0178 s per epoch (float64 on the same card: 0.32 s), peak GPU memory 0.67 GB;
#    - the spectrum monitor, 8 members: 0.27 s on the first call, then about 0.015 s, 20 calls
#      (monitor_int 1000);
#    - checkpoints (save_int 5000) and final.pt: a few seconds in all;
#    - the 101 posterior samples (sample_int 100) are 101 file writes per task: 67 MB each, 6.8 GB
#      at N = 1024 and about 9 GB per experiment on ROOT's disk, negligible against the 1 h limit;
#    - so 20000 epochs take about 6 minutes (356 s of epochs plus about 10 s of the rest).
#  The limit is 1 h, three times that rounded up to a whole hour, one limit for every task (the
#  smaller N take minutes). Margin on the slowest eligible card: a Quadro RTX 5000 (sm_75, about
#  11 TFLOPS float32) is about 3.5 times slower than the 4500 Ada, roughly 20 min at N = 1024,
#  so 1 h is still about 3 times. If a task does not finish, `exp run` resumes from its latest
#  checkpoint: resubmit with `--index 4`. float32 matrix products must not run as TF32 (about
#  1e-3 precision on Ampere and newer): nothing in fct enables it, and
#  tests/test_large_data_exp.py::test_float32_training_does_not_enable_tf32 guards that.
#  CPUs and memory: the GPU does the work, the host only drives it and writes checkpoints, so
#  4 CPUs and 8 GB (the CUDA context and torch take a few GB; the data and checkpoints under
#  0.2 GB) are modest and ample.
#
#  The #SBATCH header below is read by sbatch from this file, which is the one submitted. SLURM
#  runs it directly per array task (ROOT as its only argument).
# ═══════════════════════════════════════════════════════════════════════════════

# --array, --output and --error are passed by --submit (see jobs/fct_exp.sh).
#SBATCH -J large-data
#SBATCH -p gpu
#SBATCH --gres=gpu:1
# Exclude the Quadro P5000s (sm_61); this torch build supports sm_75+ only.
#SBATCH --exclude=gpu-380-10,gpu-380-12,gpu-380-14
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH -t 0-01:00

# SLURM executes a copy of this file from its spool directory, so inside a task the project
# is the one --submit passed in FCT_PROJECT; interactively it is derived from this file.
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
PROJECT="${FCT_PROJECT:-$(dirname "$(dirname "${SELF}")")}"

export FCT_LOG_NAME=large_data
export FCT_ENTRY="${PROJECT}/jobs/large_data.sh"
exec bash "${PROJECT}/jobs/fct_exp.sh" "$@"
