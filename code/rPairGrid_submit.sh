#!/bin/bash
#SBATCH -J pairGrid                # job name (overridden by -J in submit_pairGrid.sh)
#SBATCH -N 1
#SBATCH --exclude=server1
#SBATCH --cpus-per-task=1          # serial simulation, one strip of 1000 parameter sets
#SBATCH --mem 1500                 # measured MaxRSS ~650 MB per task (test job 133892)
#SBATCH -t 0-01:30                 # measured ~11.5 min per task (~0.66 s/set)
#SBATCH --export=ALL
#SBATCH -o /dev/null               # logs are redirected below into <run>/<env>/Jobs
#SBATCH -e /dev/null

# One array task of the pairwise parameter-grid landscape (see setupPairGrid.m).
# Usage (submit_pairGrid.sh, written by setupPairGrid.m, has the full commands):
#   sbatch -J pg_unstr --array=1-210%100 rPairGrid_submit.sh <run folder> <env>
#   <run folder>  folder name under output/sim/, e.g. 20261119_pairGrid_Qdghl
#   <env>         unstr or str

SIM_DIR=/mnt/pve/Homes/rishika/behavioralAnalysis/matlabModelFitting/output/sim
CODE_DIR=/mnt/pve/Homes/rishika/behavioralAnalysis/matlabModelFitting/code

RUN=$1
ENV=$2
RUN_DIR=$SIM_DIR/$RUN
if [ -z "$RUN" ] || [ -z "$ENV" ] || [ ! -f "$RUN_DIR/setup.mat" ]; then
    echo "usage: rPairGrid_submit.sh <run folder> <env>; $RUN_DIR/setup.mat must exist" \
        > $SIM_DIR/pairGrid_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_FAILED.err
    exit 1
fi

JOB_DIR=$RUN_DIR/$ENV/Jobs
mkdir -p $JOB_DIR
exec > $JOB_DIR/${SLURM_JOB_NAME}_${SLURM_ARRAY_TASK_ID}_${SLURM_ARRAY_JOB_ID}.${SLURMD_NODENAME}.out \
    2> $JOB_DIR/${SLURM_JOB_NAME}_${SLURM_ARRAY_TASK_ID}_${SLURM_ARRAY_JOB_ID}.${SLURMD_NODENAME}.err

###############################################################################
# Environment
###############################################################################

export MLM_LICENSE_FILE=27000@matlab-tah.serc.iisc.ernet.in

MATLAB_ROOT=/mnt/pve/Homes/MATLAB/R2025b
MATLAB_BIN=$MATLAB_ROOT/bin/matlab

export MATLAB_NUM_THREADS=1
export OMP_NUM_THREADS=1

###############################################################################
# Run MATLAB
###############################################################################

cd $CODE_DIR

$MATLAB_BIN -nodisplay -nosplash -nodesktop -singleCompThread \
    -batch "runPairGridChunk('$RUN_DIR','$ENV',${SLURM_ARRAY_TASK_ID})"
