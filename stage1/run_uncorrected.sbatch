#!/bin/bash
#SBATCH -J kairos-none
#SBATCH -A group-davidnidever
#SBATCH -p unsafe
#SBATCH --requeue
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH -o /home/group/davidnidever/kairos/logs/%x-%A_%a.out
# Uncorrected single-cluster fits: one line of the task list per array task.  Restartable.
# LIST=tasks.txt sbatch --array=1-N run_uncorrected.sbatch
set -uo pipefail
S=/home/group/davidnidever/kairos; P=/home/group/davidnidever/popjax
export PYTHONNOUSERSITE=1 PYTHONPATH=$S/stage1:$S/${SOLVER:-mock7}:$HOME/projects/dlnpyutils JAX_PLATFORMS=cpu
BIN="${BIN:---mf-sig 1.0 --q-sig 2.0 --low-q}"          # binary model (see options.py); the same for every step
read -ra T <<< "$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$LIST")"
$P/env/bin/python $S/stage1/uncorrected.py "${T[@]}" --root $S/${ROOT:-clusters17} --mist $P/work_tracks/mist_v12_eepgrid_d002.npz \
  --parsec $S/grids/parsec_gaia2mass.npz --bc $S/grids/bc_gaia2mass.npz --start $S/${START:-out17_none} --outdir $S/${OUT:-out17_none_ql} $BIN
