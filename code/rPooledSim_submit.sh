#!/bin/bash
#SBATCH -J pooledSim         #job_name
#SBATCH -N 1                 # number of nodes
#SBATCH -c 1                 # number of cores (one model per array task, no parallelism within a task)
#SBATCH --mem 16000          # memory for all cores
#SBATCH -t 1-00:00           # time (D-HH:MM)
#SBATCH --export=ALL
#SBATCH -o %x_%a_%A.%N.%j.out     # STDOUT
#SBATCH -e %x_%a_%A.%N.%j.err     # STDERR

# Simulate the models of runPooledModelSims.m's modelList on the pooled expert rats (ub + sb),
# one model per array task (--array=1-5: Q, Qd, Qdh, Qdhl, Qdghl).
# $1 is the output folder name under output/sim/, e.g.
#   mkdir -p $BASE/output/sim/20261216_pooled_models/Jobs && cd $_
#   sbatch --array=1-5 ../../../../code/rPooledSim_submit.sh 20261216_pooled_models
# Plot the results locally with plotPooledModels.m (matlab code folder).

###############################################################################
# Environment
###############################################################################

export MLM_LICENSE_FILE=27000@matlab-tah.serc.iisc.ernet.in

MATLAB_ROOT=/mnt/pve/Homes/MATLAB/R2025b
MATLAB_BIN=$MATLAB_ROOT/bin/matlab

# Respect Slurm CPU allocation
export MATLAB_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

###############################################################################
# Run MATLAB
###############################################################################

BASE=/mnt/pve/Homes/rishika/behavioralAnalysis/matlabModelFitting
cd $BASE/code

# -batch: non-interactive, exits when done, non-zero exit code on error (task marked FAILED)
$MATLAB_BIN -batch "runPooledModelSims('$BASE/data/','$BASE/output/r_fits/','$BASE/output/sim/$1/', ${SLURM_ARRAY_TASK_ID})"
