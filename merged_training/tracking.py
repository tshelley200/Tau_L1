"""MLflow tracking for training.py: one MLflow run per training, holding
  - every training option (params) and some tags (user, node, SLURM job, model file),
  - the per-epoch curves (loss, ID loss, pT loss, AUC, learning rate; train and val),
  - final numbers (best val loss, unweighted val ROC AUC, epochs, time, ...),
  - the model file and its _config.json (artifacts).
If mlflow is missing or the tracking store can't be reached, training still runs (with a warning)."""
import os
import sys
import time
import random
import socket
import getpass

# shared store for the lab (a folder; MLflow writes one sub-folder per experiment / run)
DEFAULT_URI = "file:/n/holystore01/LABS/iaifi_lab/Lab/phlab-l1nntau/mlruns"


def get_or_create_experiment(mlflow, name, attempts=8):
    """Experiment id for this name, creating it if needed. Safe when several jobs start at once: on a clash it waits
    a random moment and looks again (MLflow's file store can't create one experiment from many processes at once)."""
    for attempt in range(attempts):
        try:
            exp = mlflow.get_experiment_by_name(name)
            if exp is not None:
                return exp.experiment_id
            return mlflow.create_experiment(name)
        except Exception:
            if attempt == attempts - 1:
                raise
            time.sleep(1 + attempt + random.random() * 2)


def metric_name(key):
    """Keras log key -> short metric name that is the same for every model ('val_' prefix kept).
    (Output names differ between models, and pruning renames layers, so match by ending.)"""
    val = key.startswith("val_")
    k = (key[4:] if val else key).lower()
    if k == "lr":
        name = "lr"
    elif k == "loss":
        name = "loss"
    elif "charge_output" in k:
        name = "charge_loss" if k.endswith("_loss") else "charge_acc_weighted" if k.endswith("accuracy") else None
        if name is None:
            return None
    elif k.endswith("pt_output_loss"):
        name = "pt_loss"
    elif k.endswith("_loss"):
        name = "id_loss"
    elif k.endswith("auc"):
        name = "id_auc_weighted"      # Keras AUC computed WITH the training weights (depends on --pt_weighting)
    elif k.endswith("accuracy"):
        name = "id_acc_weighted"
    else:
        return None
    return ("val_" if val else "") + name


class Tracker:
    """Does nothing unless --mlflow is on and MLflow starts; every MLflow call is protected, so tracking
    problems never stop a training."""

    def __init__(self, args=None):
        self.on, self.mlflow = False, None
        if args is None or not args.mlflow:
            return
        try:
            import mlflow
        except ImportError:
            print("WARNING: mlflow is not installed -> this run is NOT tracked "
                  "(pip install 'mlflow>=2.17,<3', or use --no-mlflow to silence this)")
            return
        self.mlflow = mlflow
        uri = args.mlflow_uri or os.environ.get("MLFLOW_TRACKING_URI") or DEFAULT_URI
        # default experiment = the model folder (e.g. models/<user>/study1 -> "study1"), so one study = one experiment
        experiment = args.mlflow_experiment or os.path.basename(os.path.dirname(os.path.abspath(args.model_out)))
        self.run_name = os.path.splitext(os.path.basename(args.model_out))[0]
        try:
            mlflow.set_tracking_uri(uri)
            exp_id = get_or_create_experiment(mlflow, experiment)
            run = mlflow.start_run(run_name=self.run_name, experiment_id=exp_id)   # explicit id: never lands in Default
            if run.info.experiment_id != exp_id:
                raise RuntimeError("run started in experiment %s instead of %s" % (run.info.experiment_id, exp_id))
            mlflow.set_tag("experiment_name", experiment)   # the intended experiment, in case runs ever need moving
            self.on = True
            print("MLflow: experiment '%s', run '%s' (store: %s)" % (experiment, self.run_name, uri))
        except Exception as e:
            print("WARNING: MLflow could not start (%s) -> this run is NOT tracked" % e)

    def _safe(self, fn):
        if not self.on:
            return
        try:
            fn()
        except Exception as e:
            print("WARNING: MLflow logging failed (%s); training continues" % e)

    def log_setup(self, cfg, model_out):
        """All training options as params, plus tags to find the run again."""
        params = {k: str(v)[:500] for k, v in cfg.items()}
        tags = {"user": getpass.getuser(), "host": socket.gethostname(), "model_out": os.path.abspath(model_out),
                "model_fn": cfg.get("model_fn", "")}
        if "SLURM_JOB_ID" in os.environ:
            tags["slurm_job"] = os.environ.get("SLURM_ARRAY_JOB_ID", os.environ["SLURM_JOB_ID"]) + \
                ("_" + os.environ["SLURM_ARRAY_TASK_ID"] if "SLURM_ARRAY_TASK_ID" in os.environ else "")
            tags["slurm_partition"] = os.environ.get("SLURM_JOB_PARTITION", "")
        self._safe(lambda: (self.mlflow.log_params(params), self.mlflow.set_tags(tags)))

    def log_params(self, params):
        self._safe(lambda: self.mlflow.log_params({k: str(v)[:500] for k, v in params.items()}))

    def log_metrics(self, metrics, step=None):
        self._safe(lambda: self.mlflow.log_metrics({k: float(v) for k, v in metrics.items()}, step=step))

    def log_artifact(self, path):
        self._safe(lambda: self.mlflow.log_artifact(path))

    def callback(self):
        """Keras callback: log the epoch's metrics (and the learning rate) at the end of every epoch."""
        import tensorflow as tf
        tracker = self

        class _EpochLogger(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                logs = dict(logs or {})
                if "lr" not in logs:
                    logs["lr"] = float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))
                m = {metric_name(k): v for k, v in logs.items() if metric_name(k)}
                tracker.log_metrics(m, step=epoch + 1)

        return _EpochLogger()

    def end(self, status="FINISHED"):
        if self.on:
            self._safe(lambda: self.mlflow.end_run(status=status))
            self.on = False


if __name__ == "__main__":
    # create MLflow experiments up front (used before submitting many jobs, so they don't race to create them):
    #   python tracking.py <store uri> <experiment> [<experiment> ...]
    import mlflow
    mlflow.set_tracking_uri(sys.argv[1])
    for name in sys.argv[2:]:
        print("MLflow experiment ready: %s (id %s)" % (name, get_or_create_experiment(mlflow, name)))
