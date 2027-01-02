#!/bin/bash
#SBATCH -J kairos-band
#SBATCH -A group-davidnidever
#SBATCH -p unsafe
#SBATCH --requeue
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 06:00:00
#SBATCH -o /home/group/davidnidever/kairos/logs/%x-%A_%a.out
# Band test: one line of the task list per array task.  Restartable (finished outputs are skipped).
# LIST=tasks.txt sbatch --array=1-N run_band.sbatch
# LEFT="3 4" leaves out J and H only
set -uo pipefail
S=/home/group/davidnidever/kairos; P=/home/group/davidnidever/popjax
export PYTHONNOUSERSITE=1 PYTHONPATH=$S/stage1:$S/${SOLVER:-mock7}:$HOME/projects/dlnpyutils JAX_PLATFORMS=cpu
BIN="${BIN:---mf-sig 1.0 --q-sig 2.0 --low-q}"          # binary model (see options.py); the same for every step
read -ra T <<< "$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$LIST")"
$P/env/bin/python $S/stage1/band_test.py "${T[@]}" --root $S/${ROOT:-clusters17} --mist $P/work_tracks/mist_v12_eepgrid_d002.npz \
  --parsec $S/grids/parsec_gaia2mass.npz --bc $S/grids/bc_gaia2mass.npz --fits $S/${FITS:-out17_final} --none $S/${NONE:-out17_none} --gaia $S/${GAIA:-out17_band} --outdir $S/${OUT:-out17_band} --left ${LEFT:-3 4 5} $BIN
