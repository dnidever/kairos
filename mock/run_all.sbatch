#!/bin/bash
#SBATCH -J kairos-dev
#SBATCH -A group-davidnidever
#SBATCH -p unsafe
#SBATCH --requeue
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 06:00:00
#SBATCH -o /home/group/davidnidever/kairos/logs/%x-%A_%a.out
# Mock test: 8 cases x 8 seeds = tasks 0-63.
# Other cases: CASES="A_fix B_fix" sbatch --array=0-15 run_all.sbatch.  Restartable (finished outputs are skipped).
set -uo pipefail
S=/home/group/davidnidever/kairos; P=/home/group/davidnidever/popjax
export PYTHONNOUSERSITE=1 PYTHONPATH=$S/mock2:$HOME/projects/dlnpyutils JAX_PLATFORMS=cpu
C=(${CASES:-control none A B A_age B_age A_mh B_mh}); N=${#C[@]}
I=$SLURM_ARRAY_TASK_ID
$P/env/bin/python $S/mock2/run_mock.py ${C[$((I % N))]} $((I / N)) --mist $P/work_tracks/mist_v12_eepgrid_d002.npz \
  --parsec $P/work_parsec/fine/parsec_hb.npz --bc $P/work_tracks/bc_decam.npz --basti $P/work_basti/parsec_hb.npz --outdir $S/out --verbose ${ARGS:-}
