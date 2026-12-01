#!/bin/bash
#SBATCH -J tau_train
# One task of a job array = one line of the job list. Don't submit this file directly: use jobs/submit_train.sh
# (it sets the partition / GPU / memory / time from jobs/settings.sh and tells this script which list to read).

source "$REPO_DIR/jobs/settings.sh"

# --- pick line number $SLURM_ARRAY_TASK_ID of the list (comments and empty lines removed) ---
LINE=$(sed 's/#.*//' "$JOB_LIST" | awk 'NF' | sed -n "${SLURM_ARRAY_TASK_ID}p")
read -r NAME ARGS <<< "$LINE"
if [ -z "$NAME" ]; then echo "No line $SLURM_ARRAY_TASK_ID in $JOB_LIST"; exit 1; fi

# sample folders from settings.sh, unless the job's YAML config sets them itself; the model always goes to $MODEL_DIR/<name>.h5
CONFIG=$(echo "$ARGS" | grep -oE -- '--config +[^ ]+' | awk '{print $2}')
DIRS=""
if [ -z "$CONFIG" ] || ! grep -qE "^sig_dirs:" "$CONFIG"; then DIRS="$DIRS --sig_dirs $SIG_DIRS"; fi
for s in bkg qcd; do
    VAR=${s^^}_DIR
    if [ -z "$CONFIG" ] || ! grep -qE "^${s}_dir:" "$CONFIG"; then DIRS="$DIRS --${s}_dir ${!VAR}"; fi
done
PY=${PYTHON_BIN:-python}
CMD="$PY -u training.py$DIRS --model_out $MODEL_DIR/$NAME.h5 $ARGS"
echo "[$(date)] job $SLURM_ARRAY_TASK_ID: $NAME"
echo "$CMD"
if [ "${DRY_RUN:-0}" = "1" ]; then exit 0; fi   # DRY_RUN=1: only print the command

# --- software environment: the env's python by full path (PYTHON_BIN), else module + activate ---
if [ -z "$PYTHON_BIN" ]; then
    module load python
    source activate "$ENV_NAME"
fi
export TF_CPP_MIN_LOG_LEVEL=2   # hide TensorFlow's harmless info messages
# stop early, with a clear message, if this python is not the training environment
if ! "$PY" -c "import uproot, tensorflow, qkeras" >/dev/null 2>&1; then
    echo "ERROR: $(command -v "$PY" || echo "$PY") is not the '$ENV_NAME' environment (cannot import uproot / tensorflow / qkeras)."
    echo "       Set PYTHON_BIN in jobs/settings.sh to that environment's python, e.g. ~/.conda/envs/$ENV_NAME/bin/python"
    exit 1
fi

cd "$REPO_DIR/merged_training"
eval "$CMD"   # eval: so quoted lists like --extra_inputs "[0-5]" arrive as one argument
RC=$?
echo "[$(date)] done (exit code $RC)"
exit $RC   # so SLURM marks the job FAILED if training crashed
