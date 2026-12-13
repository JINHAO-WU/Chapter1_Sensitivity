#!/bin/bash
#SBATCH --job-name=enso-tuning
#SBATCH --account=orchid
#SBATCH --partition=orchid
#SBATCH --qos=orchid
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --array=0
#SBATCH --requeue

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source "${ENSO_PYTORCH_ENV:-$HOME/nb_envs/pytorch}/bin/activate"
python_env=$(dirname "$(dirname "$(readlink -f "$(command -v python)")")")
export LD_LIBRARY_PATH="$python_env/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
status=0
python -B Five_Window_Full_Detrending/run_jasmin_task.py || status=$?
if [[ $status -eq 75 ]]; then
    job="$SLURM_JOB_ID"
    if [[ -n ${SLURM_ARRAY_JOB_ID:-} ]]; then
        job="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    fi
    scontrol requeue "$job"
else
    exit "$status"
fi

