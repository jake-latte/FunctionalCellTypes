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
#  Resources. The cost of a setting grows like N^3 (the forward and backward passes are
#  P x D x N products, with P and D proportional to N), so the largest setting sets the limit;
#  the smaller ones finish in a fraction of it (about 1/8 per halving of N). Measured on a
#  32-thread CPU at B = 8, float64, per epoch: 0.017 s at N = 128, 0.047 s at 256, 0.26 s at 512,
#  about 1.5 s at 1024. n_epochs = 20000, so N = 1024 takes about 8 h on that CPU, N = 512 about
#  1.5 h and N <= 256 under 20 min. No GPU timing was taken (the timing host has none), so the
#  GPU figure is an assumption: a data-centre GPU does float64 matrix products several times
#  faster than that CPU, and a consumer one may not, hence 12 h, the largest setting's CPU time
#  plus half. If N = 1024 does not finish, `exp run` resumes from its latest checkpoint
#  (save_int 5000): resubmit with `--index 4`. Memory: B = 8 networks of two N x D matrices plus
#  the P x D data at N = 1024 are under 1 GB, and the spectrum monitor's decompositions of
#  P x N maps add a few GB, so 16 GB is ample.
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
#SBATCH --mem=16G
#SBATCH -t 0-12:00

# SLURM executes a copy of this file from its spool directory, so inside a task the project
# is the one --submit passed in FCT_PROJECT; interactively it is derived from this file.
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
PROJECT="${FCT_PROJECT:-$(dirname "$(dirname "${SELF}")")}"

export FCT_LOG_NAME=large_data
export FCT_ENTRY="${PROJECT}/jobs/large_data.sh"
exec bash "${PROJECT}/jobs/fct_exp.sh" "$@"
