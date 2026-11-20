#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════════════
#  FunctionalCellTypes — the linear_variants_finite preset (3 tasks x N = 128 .. 1024 at
#  P = 256, D_in = D_out = 16) as an array
#
#  The same array job as jobs/fct_exp.sh: one array task trains one setting
#  (`python -m fct exp run ROOT --index $TASK --stage train`), so the 12 settings of the preset are
#  tasks 0..11 (task slowest: index = 4 * task + N index, N = 128, 256, 512, 1024). This file
#  only fixes its own job name, log prefix and resources.
#
#  Usage and environment overrides are those of jobs/fct_exp.sh:
#    python -m fct exp init ROOT --preset linear_variants_finite     # once, writes ROOT/exp.json
#    bash jobs/linear_variants_finite.sh ROOT --dry-run [--index X]  # print the sbatch command
#    bash jobs/linear_variants_finite.sh ROOT --submit [--index X]   # X = i (one setting) or A:B
#    bash jobs/linear_variants_finite.sh ROOT --list | --status
#
#  ROOT must have been made from this preset: the wrapper cannot check it (exp.json does not
#  record its preset), so confirm with --dry-run that the array is 0-11 (12 settings).
#
#  Resources. One GPU on the default gpu partition, any GPU except the excluded sm_61 (Quadro
#  P5000) nodes. 134800 epochs per setting (115 prior relaxation times at the fixed SGLD step
#  N lr = 0.0128), float32, B = 8. The data are P = 256 by D = 16 whatever N, so the cost grows
#  only linearly in N and the run is launch-bound. Measured on an NVIDIA RTX 4500 Ada (24 GB), by
#  timing 300 and 900 epochs of task (i) with `exp run` and differencing: 0.0019, 0.0023, 0.0004
#  and 0.0009 s per epoch at N = 128, 256, 512 and 1024, below the resolution of a 600-epoch
#  difference (startup alone is about 5 s), so 0.0025 s per epoch bounds them all:
#    - 134800 epochs take at most about 340 s, 6 minutes, with the mir monitor (135 calls), the 13
#      checkpoints and the 101 posterior samples (a member has 2 N D = 32 N parameters: 0.13 MB
#      a sample at N = 1024) each negligible.
#  The limit is 1 h for every task, about ten times the bound. The slowest eligible card (a
#  Quadro RTX 5000, sm_75) is at most 3.5 times slower, so 1 h still holds with margin. If a task
#  does not finish, `exp run` resumes from its latest checkpoint (every 10000 epochs): resubmit
#  with `--index i`.
#  CPUs and memory: the GPU does the work, the host only drives it, so 4 CPUs and 8 GB are ample.
#
#  The #SBATCH header below is read by sbatch from this file, which is the one submitted. SLURM
#  runs it directly per array task (ROOT as its only argument).
# ═══════════════════════════════════════════════════════════════════════════════

# --array, --output and --error are passed by --submit (see jobs/fct_exp.sh).
#SBATCH -J linear-variants-finite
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

export FCT_LOG_NAME=linear_variants_finite
export FCT_ENTRY="${PROJECT}/jobs/linear_variants_finite.sh"
exec bash "${PROJECT}/jobs/fct_exp.sh" "$@"
