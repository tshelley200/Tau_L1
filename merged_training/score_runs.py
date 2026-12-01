"""Score trained models on the TEST split and log the numbers into their MLflow runs, so runs_table() can rank by them.

Per model (same definitions as plot.py):
  test_roc_auc        tau vs MinBias
  test_id_loss        ID loss without weights (binary cross-entropy), comparable across runs
  eff_<R>kHz          efficiency at the model's highest-efficiency point with a di-tau rate of R kHz (default 28)
  turnon<F>_<R>kHz    gen pT where the efficiency reaches F% (--turnon_frac, default 80) of its plateau, at the
                      lowest-turn-on R kHz point (error-function fit, as in plot.py)
  wp_eff_score/pt, wp_turnon_score/pt   the cuts of those two working points
  pt_median, pt_resolution   corrected pT / gen pT for test taus (models with a pT output)
  dpt_vs_cmssw, dgenpt_vs_cmssw   mean distance of the model's R kHz line to the deployed NN's, at the same score cuts:
                      in corrected pT and in equivalent gen pT (95% of plateau). Negative = below = lower thresholds
  dgenpt_vs_cmssw_below   share of score cuts where the model's gen-pT line is below the deployed NN's

  python score_runs.py --experiment scan_gamma_weight                 # every finished run not scored yet
  python score_runs.py --experiment scan_gamma_weight --runs a b c    # only these run names
"""
import time
import argparse
from types import SimpleNamespace
import mlflow
from mlflow.entities import Metric
from sklearn.metrics import log_loss, roc_auc_score
import plot as P            # working-point code shared with the plots
from utils import *
from tracking import DEFAULT_URI


def parse_args():
    p = argparse.ArgumentParser(description="Score finished runs on the test split and log test numbers to MLflow")
    p.add_argument("--experiment", required=True)
    # run names to score (default: every FINISHED run of the experiment)
    p.add_argument("--runs", nargs="*", default=None)
    # also re-score runs that already have test numbers
    p.add_argument("--rescore", action="store_true")
    p.add_argument("--mlflow_uri", default=None)
    p.add_argument("--ditau_rate", type=float, default=28.)
    p.add_argument("--turnon_frac", type=float, default=0.80)
    p.add_argument("--turnon_method", default="fit", choices=["fit", "crossing"])
    p.add_argument("--plateau_gen_pt", type=float, default=80.)
    p.add_argument("--n_minbias_events", type=int, default=None)
    return p.parse_args()


def load_test(cfg, args):
    """Test split + everything the scores need, loaded once per group of models with the same data settings."""
    files = resolve_files(cfg, samples=("sig", "bkg"), verbose=False)
    test = create_train_test_data(cfg, split="test", files=files)
    y = test["Y_jetID"]
    n_used, n_in_tree = test["event_counts"]["bkg"]
    n_events = count_events(files["bkg"], args.n_minbias_events) * (n_used / n_in_tree) * cfg["test_frac"]
    bkg = y == 0
    _, inv = np.unique(test["event_id"][bkg], axis=0, return_inverse=True)
    ev_inv = np.full(len(y), -1)
    ev_inv[bkg] = np.asarray(inv).reshape(-1)
    eff_in = P.efficiency_inputs(args, cfg, files, test, y)
    # the deployed NN's lines (corrected pT and equivalent gen pT), once per test load
    ref = None
    if np.isfinite(test["cmssw_score"]).all() and np.isfinite(test["ptcorr"]).all():
        line = P.ditau_lines(args, cfg, y, [test["cmssw_score"]], [test["ptcorr"]], ev_inv, n_events)["lines"]
        ref = dict(line=line[0], gline=P.gen_lines(args, line, eff_in, [test["cmssw_score"]], [test["ptcorr"]])[0]
                   if eff_in is not None else None)
    print("Test split: %i taus, %i MinBias candidates, %.0f MinBias events (1 event = %.2f kHz)"
          % ((y == 1).sum(), bkg.sum(), n_events, MINBIAS_RATE_KHZ / n_events))
    return dict(test=test, y=y, n_events=n_events, ev_inv=ev_inv, eff_in=eff_in, ref=ref)


def score_model(path, cfg, data, args, name):
    test, y = data["test"], data["y"]
    X = build_inputs(test, cfg)
    if cfg["model_fn"] == "plain_dense_network":
        X = joblib.load(model_paths(path)[1]).transform(X)
    model = load_qmodel(path, compile=False)
    score, _, corrected = predict_model(model, X, cfg, test["reco_pt"])
    score = np.asarray(score).reshape(-1)
    cpt = corrected if corrected is not None else test["reco_pt"]
    rate = "%gkHz" % args.ditau_rate
    m = {"test_roc_auc": roc_auc_score(y, score),
         "test_id_loss": log_loss(y, np.clip(score, 1e-7, 1 - 1e-7))}
    # working points on the model's own di-tau line
    dl = P.ditau_lines(args, cfg, y, [score], [cpt], data["ev_inv"], data["n_events"])
    if data["eff_in"] is not None and len(dl["lines"][0]):
        w = P.choose_working_points(args, dl["lines"], data["eff_in"], [score], [cpt], [name])[0]
        m.update({"eff_" + rate: w["max_eff"]["eff"], "wp_eff_score": w["max_eff"]["score"], "wp_eff_pt": w["max_eff"]["pt"],
                  "turnon%g_" % round(100 * args.turnon_frac) + rate: w["turnon"]["turnon"], "wp_turnon_score": w["turnon"]["score"],
                  "wp_turnon_pt": w["turnon"]["pt"]})
    # distance of the model's line to the deployed NN's (same score cuts; negative = below)
    if data["ref"] is not None and len(dl["lines"][0]):
        d = P.line_delta(dl["lines"][0], data["ref"]["line"])
        if d:
            m["dpt_vs_cmssw"] = d[0]
        if data["ref"]["gline"] is not None:
            g = P.line_delta(P.gen_lines(args, dl["lines"], data["eff_in"], [score], [cpt])[0], data["ref"]["gline"])
            if g:
                m.update({"dgenpt_vs_cmssw": g[0], "dgenpt_vs_cmssw_below": g[3]})
    # pT response (only models with a pT output)
    if corrected is not None:
        r = corrected[y == 1] / test["gen_pt"][y == 1]
        q16, q50, q84 = np.percentile(r, [16, 50, 84])
        m.update({"pt_median": q50, "pt_resolution": (q84 - q16) / 2 / q50})
    return {k: float(v) for k, v in m.items() if np.isfinite(v)}


def main(args):
    mlflow.set_tracking_uri(args.mlflow_uri or os.environ.get("MLFLOW_TRACKING_URI") or DEFAULT_URI)
    client = mlflow.tracking.MlflowClient()
    exp = client.get_experiment_by_name(args.experiment)
    if exp is None:
        raise ValueError("No MLflow experiment '%s'" % args.experiment)
    runs = mlflow.search_runs(experiment_ids=[exp.experiment_id], filter_string="attributes.status = 'FINISHED'",
                              output_format="list", order_by=["attributes.start_time DESC"])
    latest = {}
    for r in runs:                                  # newest finished run per name
        latest.setdefault(r.data.tags.get("mlflow.runName"), r)
    names = args.runs if args.runs else sorted(latest)
    todo = []
    for n in names:
        r = latest.get(n)
        if r is None:
            print("skip %s: no finished run with this name in '%s'" % (n, args.experiment)); continue
        if "test_roc_auc" in r.data.metrics and not args.rescore:
            continue
        path = r.data.tags.get("model_out")
        if not path or not os.path.exists(path):
            print("skip %s: model file not found (%s)" % (n, path)); continue
        cfg = normalize_data_cfg(load_config(path))
        cfg["eta_max"] = min(cfg["eta_max"], P.PLOT_ETA_MAX)     # same test range as plot.py's default (|eta| < 2.1)
        todo.append((n, r, path, cfg))
    print("%i run(s) to score (%i already scored or skipped)" % (len(todo), len(names) - len(todo)))

    # one test-set load per group of runs with the same data settings
    groups = {}
    for item in todo:
        key = tuple(str(item[3].get(k)) for k in P.SETTINGS + ["n_particles"])
        groups.setdefault(key, []).append(item)
    for key, items in groups.items():
        t0 = time.time()
        data = load_test(items[0][3], SimpleNamespace(**vars(args), map_pt_max=100.))
        print("loaded test data in %.1f min" % ((time.time() - t0) / 60))
        a = SimpleNamespace(**vars(args), map_pt_max=100.)
        for i, (n, r, path, cfg) in enumerate(items):
            t1 = time.time()
            try:
                m = score_model(path, cfg, data, a, n)
            except Exception as e:
                print("FAILED %s: %s" % (n, e)); continue
            now = int(time.time() * 1000)
            client.log_batch(r.info.run_id, metrics=[Metric(k, v, now, 0) for k, v in m.items()])
            print("[%i/%i] %s (%.0f s): %s" % (i + 1, len(items), n, time.time() - t1,
                  ", ".join("%s %.3f" % (k, v) for k, v in m.items() if not k.startswith("wp_"))))
    print("Done. In the notebook: runs_table('%s', sort_by='eff_%gkHz')" % (args.experiment, args.ditau_rate))


if __name__ == "__main__":
    main(parse_args())
