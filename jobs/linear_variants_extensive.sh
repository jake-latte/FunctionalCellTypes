#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════════════
#  FunctionalCellTypes — the linear_variants_extensive preset (3 tasks x N = 64 .. 1024 at
#  nu = alpha = 2, P and D proportional to N) as an array
#
#  The same array job as jobs/fct_exp.sh: one array task trains one setting
#  (`python -m fct exp run ROOT --index $TASK --stage train`), so the 15 settings of the preset are
#  tasks 0..14 (task slowest: index = 5 * task + N index, N = 64, 128, 256, 512, 1024). This file
#  only fixes its own job name, log prefix and resources.
#
#  Usage and environment overrides are those of jobs/fct_exp.sh:
#    python -m fct exp init ROOT --preset linear_variants_extensive   # once, writes ROOT/exp.json
#    bash jobs/linear_variants_extensive.sh ROOT --dry-run [--index X]  # print the sbatch command
#    bash jobs/linear_variants_extensive.sh ROOT --submit [--index X]   # X = i (one setting) or A:B
#    bash jobs/linear_variants_extensive.sh ROOT --list | --status
#
#  ROOT must have been made from this preset: the wrapper cannot check it (exp.json does not
#  record its preset), so confirm with --dry-run that the array is 0-14 (15 settings).
#
#  Resources. One GPU on the default gpu partition, any GPU except the excluded sm_61 (Quadro
#  P5000) nodes. 134800 epochs per setting (115 prior relaxation times at the fixed SGLD step
#  N lr = 0.0128), float32, B = 8. Measured on an NVIDIA RTX 4500 Ada (24 GB), by timing 300 and
#  900 epochs of task (i) with `exp run` and differencing:
#    - N = 1024 (P = 2048, D = 1024): 0.0171 s per epoch (jobs/large_data.sh measured 0.0178);
#    - N = 512: about 0.0035 s per epoch; N <= 256: 0.0013 to 0.0022 s per epoch, launch-bound
#      and below the resolution of a 600-epoch difference; 0.004 s per epoch bounds them all;
#    - the mir monitor (monitor_int 1000, 135 calls) and the 13 checkpoints (save_int 10000) cost
#      about 0.1 s each at most; the 101 posterior samples are 101 file writes, 67 MB each at
#      N = 1024 (6.8 GB per setting), negligible;
#    - disk: 101 float32 samples per setting, 9.0 GB per task over the five N (as large_data:
#      26 MB, 106 MB, 0.42 GB, 1.7 GB and 6.8 GB), so about 27 GB for the 3 tasks, plus the
#      checkpoints; ROOT needs that much free, above the 20 GB default budget of train.max_sample_bytes
#      only in total, since the budget is per setting;
#    - so N = 1024 takes 134800 x 0.0171 s = 2305 s, about 38 minutes plus a few minutes of
#      startup and writes, and every N <= 512 takes under 10 minutes.
#  The limit is 3 h for every task. Margin on the slowest eligible card, a Quadro RTX 5000 (sm_75,
#  about 3.5 times slower than the 4500 Ada): about 2.2 h at N = 1024, so 3 h holds. If a task
#  does not finish, `exp run` resumes from its latest checkpoint (every 10000 epochs): resubmit
#  with `--index i`. float32 matrix products must not run as TF32: nothing in fct enables it
#  (tests/test_large_data_exp.py::test_float32_training_does_not_enable_tf32).
#  CPUs and memory: the GPU does the work, the host drives it and writes checkpoints and samples,
#  so 4 CPUs and 8 GB are ample.
#
#  The #SBATCH header below is read by sbatch from this file, which is the one submitted. SLURM
#  runs it directly per array task (ROOT as its only argument).
# ═══════════════════════════════════════════════════════════════════════════════

# --array, --output and --error are passed by --submit (see jobs/fct_exp.sh).
#SBATCH -J linear-variants-extensive
#SBATCH -p gpu
#SBATCH --gres=gpu:1
# Exclude the Quadro P5000s (sm_61); this torch build supports sm_75+ only.
#SBATCH --exclude=gpu-380-10,gpu-380-12,gpu-380-14
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH -t 0-03:00

# SLURM executes a copy of this file from its spool directory, so inside a task the project
# is the one --submit passed in FCT_PROJECT; interactively it is derived from this file.
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
PROJECT="${FCT_PROJECT:-$(dirname "$(dirname "${SELF}")")}"

export FCT_LOG_NAME=linear_variants_extensive
export FCT_ENTRY="${PROJECT}/jobs/linear_variants_extensive.sh"
exec bash "${PROJECT}/jobs/fct_exp.sh" "$@"
