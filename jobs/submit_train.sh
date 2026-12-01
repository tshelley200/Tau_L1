#!/bin/bash
# Submit one SLURM job per line of a job list (as a job array).
#
#   jobs/submit_train.sh                       # uses jobs/train_jobs.txt
#   jobs/submit_train.sh jobs/my_jobs.txt      # another list
#   jobs/submit_train.sh configs/study1/*.yaml # one job per YAML config (job name = file name without .yaml)
#   DRY_RUN=1 jobs/submit_train.sh             # only print the commands, submit nothing
#
# Resources (partition, GPU, memory, time) and folders come from jobs/settings.sh. Change them for one submission
# on the command line, e.g.   PARTITION=gpu_test MEM=16G TIME=0-01:00 jobs/submit_train.sh configs/test/*.yaml

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$REPO_DIR/jobs/settings.sh"

# YAML configs given? -> write them as a job list ("<name> --config <file>") and submit that
if [[ "$1" == *.yaml || "$1" == *.yml ]]; then
    mkdir -p "$LOG_DIR"
    YAML_LIST="$LOG_DIR/yaml_jobs_$(date +%Y%m%d_%H%M%S).txt"
    for f in "$@"; do
        [ -f "$f" ] || { echo "Config not found: $f"; exit 1; }
        echo "$(basename "${f%.*}") --config $(realpath "$f")" >> "$YAML_LIST"
    done
    set -- "$YAML_LIST"
fi

JOB_LIST=$(realpath "${1:-$REPO_DIR/jobs/train_jobs.txt}")
[ -f "$JOB_LIST" ] || { echo "Job list not found: $JOB_LIST"; exit 1; }

LINES=$(sed 's/#.*//' "$JOB_LIST" | awk 'NF')
N=$(echo "$LINES" | awk 'NF' | wc -l)
[ "$N" -gt 0 ] || { echo "No jobs in $JOB_LIST"; exit 1; }

# names must be unique (they become the model file names)
DUP=$(echo "$LINES" | awk '{print $1}' | sort | uniq -d)
[ -z "$DUP" ] || { echo "Duplicate job names in $JOB_LIST: $DUP"; exit 1; }

echo "$N job(s) from $JOB_LIST  ->  models in $MODEL_DIR"
echo "Each job: partition=$PARTITION, GPUs=$GPUS, CPUs=$CPUS, memory=$MEM, time=$TIME  |  MLflow: $MLFLOW_TRACKING_URI"
echo "$LINES" | awk '{printf "  %2d  %s\n", NR, $1}'

if [ "${DRY_RUN:-0}" = "1" ]; then
    for i in $(seq 1 "$N"); do
        REPO_DIR=$REPO_DIR JOB_LIST=$JOB_LIST SLURM_ARRAY_TASK_ID=$i DRY_RUN=1 bash "$REPO_DIR/jobs/train_array.sbatch" | tail -1
    done
    exit 0
fi

mkdir -p "$LOG_DIR" "$MODEL_DIR"

# create the MLflow experiments now, once: many jobs starting together can't safely create the same one themselves
EXPS=$(basename "$MODEL_DIR")
for c in $(echo "$LINES" | grep -oE -- '--config +[^ ]+' | awk '{print $2}'); do
    e=$(grep -E '^mlflow_experiment:' "$c" | awk '{print $2}' | tr -d "'\"")
    if [ -n "$e" ] && [ "$e" != "null" ]; then EXPS="$EXPS $e"; fi
done
EXPS="$EXPS $(echo "$LINES" | grep -oE -- '--mlflow_experiment +[^ ]+' | awk '{print $2}')"
if [ -n "$PYTHON_BIN" ]; then
    "$PYTHON_BIN" "$REPO_DIR/merged_training/tracking.py" "$MLFLOW_TRACKING_URI" $(echo $EXPS | tr ' ' '\n' | sort -u) \
        || echo "WARNING: could not create the MLflow experiments in advance"
fi
GRES=""; [ "${GPUS:-0}" -gt 0 ] && GRES="--gres=gpu:$GPUS"   # GPUS=0: CPU-only jobs
sbatch --array=1-"$N"%"$MAX_PARALLEL" \
       --partition="$PARTITION" $GRES --cpus-per-task="$CPUS" --mem="$MEM" --time="$TIME" \
       --output="$LOG_DIR/%x_%A_%a.out" \
       --export=ALL,REPO_DIR="$REPO_DIR",JOB_LIST="$JOB_LIST" \
       "$REPO_DIR/jobs/train_array.sbatch"
echo "Logs: $LOG_DIR/tau_train_<jobid>_<line>.out   |   check status: squeue -u \$USER"
