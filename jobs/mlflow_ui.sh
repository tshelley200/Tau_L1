#!/bin/bash
# Start the MLflow web page for all tracked trainings. Run it on a COMPUTE node, not the login node:
#     salloc -p test -c 2 --mem 4G -t 0-04:00
#     jobs/mlflow_ui.sh            (or: jobs/mlflow_ui.sh 5123  to pick the port)
# It prints one ssh command: run that on your laptop, then open http://localhost:<port> in your browser.
# Stop the page with Ctrl-C. (The notebook can also show the runs as a table, without this page.)

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$REPO_DIR/jobs/settings.sh"

PORT=${1:-$((5000 + RANDOM % 1000))}
NODE=$(hostname)
module load python >/dev/null 2>&1
source activate "$ENV_NAME"

echo "MLflow store: $MLFLOW_TRACKING_URI"
echo
echo "On your LAPTOP, run (and keep it open):"
echo "    ssh -NL $PORT:$NODE:$PORT $USER@login.rc.fas.harvard.edu"
echo "then open  http://localhost:$PORT  in your browser."
echo
mlflow ui --backend-store-uri "$MLFLOW_TRACKING_URI" --host 0.0.0.0 --port "$PORT"
