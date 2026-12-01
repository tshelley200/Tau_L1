# =====================================================================
# Shared settings for the SLURM job scripts. EDIT THIS FILE, not the scripts.
# Every value can also be changed for one submission on the command line, e.g.
#     PARTITION=gpu_test TIME=0-01:00 jobs/submit_train.sh configs/study1/*.yaml
# =====================================================================

# --- where things live ---
DATA=/n/holystore01/LABS/iaifi_lab/Users/tshelley2002/L1NNTau                     # input ntuples (every .root file is read)
SIG_DIRS=${SIG_DIRS:-"$DATA/VBFHToTauTau_PU200 $DATA/VBFHToTauTau_ext_PU200 $DATA/GluGluHToTauTau_PU200 $DATA/GluGluHHTo2B2Tau_PU200"}  # signal: pooled
BKG_DIR=${BKG_DIR:-$DATA/MinBias_PU200}
QCD_DIR=${QCD_DIR:-$DATA/QCD_Pt15To3000_PU200}
MODEL_DIR=${MODEL_DIR:-/n/holystore01/LABS/iaifi_lab/Lab/phlab-l1nntau/models/$USER/study1}  # trained models (one study = one folder)
PLOT_DIR=${PLOT_DIR:-/n/holystore01/LABS/iaifi_lab/Lab/phlab-l1nntau/plots/$USER/study1}     # plots
LOG_DIR=${LOG_DIR:-$REPO_DIR/logs}                                                           # job logs

# --- MLflow: every training is logged here (experiment name = the MODEL_DIR folder name, e.g. study1) ---
export MLFLOW_TRACKING_URI=${MLFLOW_TRACKING_URI:-file:/n/holystore01/LABS/iaifi_lab/Lab/phlab-l1nntau/mlruns}

# --- software ---
ENV_NAME=${ENV_NAME:-tau_nn}    # conda/mamba environment (see README "Installation")
# the environment's python, called by its full path (no "activate" needed, which can fail inside jobs).
# Default: ~/.conda/envs/$ENV_NAME/bin/python if it exists; empty -> "module load python" + "source activate $ENV_NAME"
if [ -z "$PYTHON_BIN" ] && [ -x "$HOME/.conda/envs/$ENV_NAME/bin/python" ]; then PYTHON_BIN=$HOME/.conda/envs/$ENV_NAME/bin/python; fi

# --- SLURM resources for each training job ---
#   use                                   PARTITION  GPUS  CPUS  MEM   TIME
#   quick test (few files / epochs)       gpu_test   1     4     16G   0-01:00   (max 12 h, max 2 jobs at once)
#   normal training (all files)           gpu        1     4     32G   0-04:00   (default)
#   big inputs (CNN, many channels/grid)  gpu        1     8     64G   0-12:00
#   no GPU (much slower)                  shared     0     8     32G   1-00:00
# Training uses ONE GPU: GPUS > 1 only wastes your share. gpu_requeue also works (often starts sooner), but the job
# can be stopped and restarted from scratch.
PARTITION=${PARTITION:-gpu}
GPUS=${GPUS:-1}                 # 0 = CPU-only job
CPUS=${CPUS:-4}
MEM=${MEM:-32G}
TIME=${TIME:-0-04:00}           # days-hours:minutes; the job is stopped when it runs out
MAX_PARALLEL=${MAX_PARALLEL:-10}   # at most this many jobs of one submission run at the same time
