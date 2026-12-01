"""Comparison plots on the test split. One PNG per kind of plot; regions (all / barrel / endcap) side by side:
  roc.png              ROC curves
  rate_vs_eff.png      single-tau rate vs efficiency; one row per pT cut (training cut, --rate_pt_cuts)
  pt_response.png      pT / gen pT (raw L1, each NN, deployed NN)
  pt_distribution.png  gen pT (grey) and each NN's corrected pT
  rate_maps.png        di-tau rate vs (min NN score, min pT), one map per model; stars = --ditau_rate (28 kHz)
  rate_map_stars.png   the 28 kHz stars of all models on one plot
  rate_map_stars_gen.png  the same with the equivalent gen pT threshold (--turnon_frac of plateau, default 80%) on the y axis
  rate_line_vs_cmssw.csv  each model's 28 kHz line minus the deployed NN's (corrected pT and gen pT)
  efficiency_max_eff.png  efficiency vs gen pT and vs gen eta, each model at its highest-efficiency 28 kHz point
  efficiency_turnon.png   the same at each model's lowest-turn-on 28 kHz point
  efficiency_ditau.png    di-tau events (both taus pass): vs subleading gen pT and vs gen eta, each model at its
                          lowest-turn-on 28 kHz point; rows: no charge requirement, opposite charges, same charges
  efficiency_ditau_cone.png   the same, with tau charge = summed charge within dR < --charge_cone of the seed
  (single-tau and di-tau efficiency plots also have a column vs reco pT = the corrected L1 pT the trigger cuts on)
  ditau_map_{sum,min}_{reco,gen}.png   28 kHz di-tau lines for a cut on the SUM / MIN of the two NN scores, vs the
                          lower corrected L1 pT or the equivalent subleading gen pT (di-tau turn-on)
  efficiency_regions.png, efficiency_regions_ditau.png   efficiency vs gen pT in the barrel / endcap separately
  efficiency_ditau_linear.png   di-tau efficiency at the linear ID cut (score > a - b x pT, pT > x <= 20 GeV)
  efficiency_no_nn.png    single tau and di-tau efficiency with NO NN cuts (the tau just has an L1 candidate)
  efficiency_working_points.png   single tau: one row per way of choosing the cuts at the 28 kHz di-tau rate:
                          highest efficiency, lowest turn-on, highest plateau, highest turn-on efficiency,
                          pT-dependent score cut (two regions)
Every efficiency plot also shows the "No NN" curve (L1 candidate exists, no score or pT cut).
pT cuts use the NN-corrected pT for models with a pT output (raw L1 pT otherwise; deployed NN: its 'ptcorr')."""
import os
import re
import argparse
from scipy.stats import beta
from scipy.optimize import curve_fit
from scipy.special import erf, erfinv
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from utils import *

# NN score cuts scanned for the rate curve (fine steps near 1, where the useful working points are)
TAU_SCORE_EDGES = np.array([round(i, 2) for i in np.arange(0, 0.8, 0.01).tolist()] +
                           [round(i, 4) for i in np.arange(0.9, 1, 0.0001)] + [1])
# line style: 10 distinct colors (CMS-recommended Petroff 10), then the colors repeat with dashed, dotted,
# dash-dot lines, so no two curves look the same. The deployed CMSSW NN is always black dashed.
LINE_WIDTH = 2.5   # default of --linewidth
COLORS = ["#3f90da", "#ffa90e", "#bd1f01", "#94a4a2", "#832db6", "#a96b59", "#e76300", "#b9ac70", "#717581", "#92dadd"]
MARKERS = ["*", "s", "^", "D", "v", "P", "X", "<", ">", "h"]
CMSSW_LABEL = "CMSSW NN (deployed)"
PANEL = (5.6, 5.0)   # size of one panel (inches)
# smaller fonts than the CMS style's defaults, so panels side by side don't overlap
plt.rcParams.update({"font.size": 13, "axes.labelsize": 15, "axes.titlesize": 13, "xtick.labelsize": 12,
                     "ytick.labelsize": 12, "legend.fontsize": 11, "figure.titlesize": 14})

PLOT_ETA_MAX = 2.1      # default upper |eta| of the test set (unless --eta_max): the models' own eta_max, at most this
SETTINGS = ["pt_cut", "pt_max", "eta_min", "eta_max", "train_frac", "val_frac", "test_frac", "seed", "data_seed",
            "sig_dirs", "bkg_dir", "n_sig_events", "n_bkg_events"]
# settings that decide which events are in the test set: a model trained with other values may have trained on them
SPLIT_SETTINGS = ["train_frac", "val_frac", "test_frac", "seed", "data_seed", "sig_dirs", "bkg_dir"]


def parse_args():
    p = argparse.ArgumentParser(description="Comparison plots on the test split (see the top of this file)")
    # models to compare (each needs the <name>_config.json written by training.py)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--labels", nargs="+", required=True)
    p.add_argument("--plot_dir", default="../plots/")
    # also draw the NN that runs in CMSSW today (its score and corrected pT are stored in the ntuples)
    p.add_argument("--cmssw_baseline", action=argparse.BooleanOptionalAction, default=True)
    # thickness of all curves
    p.add_argument("--linewidth", type=float, default=LINE_WIDTH)

    # ----- what to plot -----
    # extra rows of the rate-vs-efficiency plot: cuts on the corrected pT (GeV). The training pT cut is always row 1
    p.add_argument("--rate_pt_cuts", nargs="+", type=float, default=[35., 75.])
    # di-tau rate (kHz) of the stars and of every model's working points
    p.add_argument("--ditau_rate", type=float, default=28.)
    # turn-on: gen pT where the efficiency reaches turnon_frac x its plateau. fit (default): from an error-function fit
    # of efficiency vs gen pT; crossing: first 2-GeV bin that reaches it (plateau = efficiency for gen pT > plateau_gen_pt)
    p.add_argument("--turnon_frac", type=float, default=0.80)
    p.add_argument("--turnon_method", default="fit", choices=["fit", "crossing"])
    p.add_argument("--plateau_gen_pt", type=float, default=80.)
    # efficiency vs eta: only true taus with gen pT above this (GeV)
    p.add_argument("--eff_gen_pt", type=float, default=60.)
    # pT-dependent score cut (efficiency_working_points.png): score > s_low below L1 pT P, score > s_high above it,
    # plus one L1 pT cut x that sets the di-tau rate to --ditau_rate. Scanned: every P here, s_low and s_high in
    # steps of two_region_score_step (s_high <= s_low). Best = highest --two_region_metric: overall (single-tau
    # efficiency, all taus) | plateau (efficiency for gen pT > --plateau_gen_pt) | turnon (lowest turn-on)
    # "highest turn-on efficiency" working point: most taus found with gen pT in this range (GeV)
    p.add_argument("--turnon_region", nargs=2, type=float, default=[20., 60.])
    # efficiency_ditau_cone.png: tau charge = sign of the summed charge of the charged particles within this dR of the seed
    p.add_argument("--charge_cone", type=float, default=0.1)
    p.add_argument("--two_region_P", nargs="+", type=float, default=[30., 40., 50., 60.])
    p.add_argument("--two_region_metric", default="overall", choices=["overall", "plateau", "turnon"])
    p.add_argument("--two_region_score_step", type=float, default=0.05)
    # linear ID cut (efficiency_working_points.png, efficiency_ditau_linear.png): score > a - b x L1 pT and L1 pT > x,
    # x <= linear_max_pt, set by the di-tau rate. Scanned: a in [0, 2], b in [0, linear_max_slope] (per GeV).
    # Best = highest --linear_metric (as --two_region_metric)
    p.add_argument("--linear_max_pt", type=float, default=20.)
    p.add_argument("--linear_metric", default="overall", choices=["overall", "plateau", "turnon"])
    p.add_argument("--linear_a_step", type=float, default=0.05)
    p.add_argument("--linear_b_step", type=float, default=0.0025)
    p.add_argument("--linear_max_slope", type=float, default=0.04)
    # top of the rate maps' pT axis (GeV)
    p.add_argument("--map_pt_max", type=float, default=100.)

    # ----- test-set data, cuts and split; default None = the first model's config (so they match training) -----
    p.add_argument("--sig_dirs", nargs="+", default=None)
    for name in ["bkg_dir", "n_sig_events", "n_bkg_events"]:
        p.add_argument("--" + name, default=None)
    p.add_argument("--data_seed", type=int, default=None)
    for name in ["pt_cut", "pt_max", "eta_min", "eta_max", "train_frac", "val_frac", "test_frac"]:
        p.add_argument("--" + name, type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    # total MinBias events processed; default: counted from the 'ntuple/tree' of the selected MinBias files
    p.add_argument("--n_minbias_events", type=int, default=None)
    return p.parse_args()


# ============================== styles and figure helpers ==============================
def line_style(i, label="", width=None):
    """Plot style of curve number i (same model -> same style in every plot)."""
    width = LINE_WIDTH if width is None else width
    if label == CMSSW_LABEL:
        return dict(color="black", linestyle="--", linewidth=width)
    return dict(color=COLORS[i % len(COLORS)], linestyle=["-", "--", ":", "-."][(i // len(COLORS)) % 4], linewidth=width)


def marker(i, label=""):
    return "o" if label == CMSSW_LABEL else MARKERS[i % len(MARKERS)]


def panels(n, ncols=None):
    """Figure with n panels side by side (wrapped into rows of ncols)."""
    ncols = ncols or n
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(PANEL[0] * ncols, PANEL[1] * nrows), squeeze=False,
                             layout="constrained")
    axes = axes.flatten()
    for ax in axes[n:]:
        ax.set_visible(False)
    return fig, axes[:n]


def cms_label(ax):
    hep.cms.text("Phase 2 Simulation", ax=ax, fontsize=12)
    try:
        hep.cms.lumitext("PU 200 (14 TeV)", ax=ax, fontsize=11)
    except (AttributeError, TypeError):  # mplhep >= 1.0 removed lumitext
        pass


def legend_right(fig, handles, labels, title=None):
    """One legend for the whole figure, outside, right of the panels."""
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize="small", frameon=False,
               title=title, title_fontsize="small", handlelength=1.6)


def legend_small(ax, loc):
    """Small legend inside one panel (when the entries differ per panel, e.g. AUC values), in an empty corner."""
    ax.legend(loc=loc, fontsize=9, frameon=True, framealpha=0.7, edgecolor="none", handlelength=1.4)


def save(fig, plot_dir, name, tight=True):
    path = os.path.join(plot_dir, name)
    if tight and fig.get_layout_engine() is None:
        fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=110)
    plt.close(fig)
    print("Wrote", path)


def region_title(lo, hi):
    return r"$%g \leq |\eta| < %g$" % (lo, hi)


# ============================== numbers ==============================
def per_event_max(values, inv, n_groups):
    out = np.full(n_groups, -np.inf)
    np.maximum.at(out, inv, values)
    return out


def rate_curve(score_sig, n_sig_den, score_bkg, bkg_inv, n_events):
    """Efficiency = taus passing / n_sig_den (per tau); rate = MinBias events where ANY candidate passes (per event)."""
    s_sorted = np.sort(score_sig)
    eff = (len(s_sorted) - np.searchsorted(s_sorted, TAU_SCORE_EDGES, side="right")) / max(n_sig_den, 1)
    if len(score_bkg):
        _, inv = np.unique(bkg_inv, return_inverse=True)
        ev_max = np.sort(per_event_max(score_bkg, inv, inv.max() + 1))
        n_pass = len(ev_max) - np.searchsorted(ev_max, TAU_SCORE_EDGES, side="right")
    else:
        n_pass = np.zeros(len(TAU_SCORE_EDGES))
    return eff, n_pass / n_events * MINBIAS_RATE_KHZ


def second_pts(pt, ev_inv, keep):
    """For each MinBias event with >= 2 kept candidates: the 2nd-highest pT (sorted). A di-tau trigger with cut x
    fires in an event if its 2nd-highest pT > x."""
    p, e = pt[keep], ev_inv[keep]
    if len(p) < 2:
        return np.array([])
    order = np.lexsort((-p, e))
    p, e = p[order], e[order]
    start = np.r_[True, e[1:] != e[:-1]]
    first = np.maximum.accumulate(np.where(start, np.arange(len(e)), 0))
    return np.sort(p[(np.arange(len(e)) - first) == 1])


def clopper_pearson(k, n, cl=0.683):
    """Efficiency k/n with its 68% Clopper-Pearson interval (lower, upper errors); nan where n = 0."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        eff = np.where(n > 0, k / np.maximum(n, 1), np.nan)
        a = (1 - cl) / 2
        lo = np.where(k > 0, beta.ppf(a, k, n - k + 1), 0.)
        hi = np.where(k < n, beta.ppf(1 - a, k + 1, n - k), 1.)
    return eff, np.nan_to_num(eff - lo), np.nan_to_num(hi - eff)


def unique_taus(event_id, gen_pt):
    """Index of one candidate per true tau (event + gen pT identify it)."""
    key = np.concatenate([event_id, np.round(gen_pt * 100).astype(np.uint64)[:, None]], axis=1)
    _, first = np.unique(key, axis=0, return_index=True)
    return np.sort(first)


# ============================== main ==============================
def main(args):
    global LINE_WIDTH
    LINE_WIDTH = args.linewidth
    if len(args.models) != len(args.labels):
        raise ValueError("--models and --labels must have the same length")
    cfgs = [normalize_data_cfg(load_config(m)) for m in args.models]

    # --- test settings: command line, else the first model's config ---
    test_cfg = dict(cfgs[0])
    if args.eta_max is None:
        test_cfg["eta_max"] = min(test_cfg["eta_max"], PLOT_ETA_MAX)
    for k in SETTINGS:
        if getattr(args, k) is not None:
            test_cfg[k] = getattr(args, k)
    for m, c in zip(args.models, cfgs):
        for k in SPLIT_SETTINGS:
            if c.get(k) != test_cfg.get(k):
                print("WARNING: %s was trained with %s = %s (test uses %s); its test set may overlap its training set" % (m, k, c[k], test_cfg[k]))
        # warn when the test range goes beyond what the model was trained on (e.g. a barrel-only model on |eta| < 2.1)
        for k, outside in [("pt_cut", c["pt_cut"] > test_cfg["pt_cut"]), ("pt_max", c["pt_max"] < test_cfg["pt_max"]),
                           ("eta_min", c["eta_min"] > test_cfg["eta_min"]), ("eta_max", c["eta_max"] < test_cfg["eta_max"])]:
            if outside:
                print("WARNING: %s was trained with %s = %s, but is evaluated with %s = %s (the first model's value, "
                      "--%s, or the plot default |eta| < %g): part of the test range is outside its training range"
                      % (m, k, c[k], k, test_cfg[k], k, PLOT_ETA_MAX))
    print("Test cuts: %g < L1 pT < %g GeV, %g <= |eta| < %g. Rates count only candidates inside these cuts."
          % (test_cfg["pt_cut"], test_cfg["pt_max"], test_cfg["eta_min"], test_cfg["eta_max"]))
    test_cfg["n_particles"] = max(c["n_particles"] for c in cfgs)   # load the most particles any model uses
    os.makedirs(args.plot_dir, exist_ok=True)

    # --- load the test split (sig + MinBias) ---
    files = resolve_files(test_cfg, samples=("sig", "bkg"))
    test = create_train_test_data(test_cfg, split="test", files=files)
    y, aeta, reco_pt = test['Y_jetID'], np.abs(test['eta']), test['reco_pt']

    # MinBias events in the test split = all processed events x fraction of events used x test fraction
    # (events without a candidate can't fire; using N of the events in the files keeps that fraction of them)
    n_used, n_in_tree = test["event_counts"]["bkg"]
    n_test_events = count_events(files["bkg"], args.n_minbias_events) * (n_used / n_in_tree) * test_cfg["test_frac"]
    print("MinBias events in the test split: %.0f (1 event = %.2f kHz)" % (n_test_events, MINBIAS_RATE_KHZ / n_test_events))

    # --- run every model on the test set ---
    labels, scores, corr_pts = [], [], []
    for path, label, cfg in zip(args.models, args.labels, cfgs):
        X_test = build_inputs(test, cfg)
        if cfg["model_fn"] == "plain_dense_network":
            X_test = joblib.load(model_paths(path)[1]).transform(X_test)
        model = load_qmodel(path, compile=False)
        id_score, pt_factor, corrected = predict_model(model, X_test, cfg, reco_pt)
        labels.append(label); scores.append(id_score); corr_pts.append(corrected)

    # --- the NN deployed in CMSSW today (score = 'chargedIso' branch, corrected pT = 'ptcorr') ---
    if args.cmssw_baseline and np.isfinite(test['cmssw_score']).all():
        labels.append(CMSSW_LABEL); scores.append(test['cmssw_score'])
        corr_pts.append(test['ptcorr'] if np.isfinite(test['ptcorr']).all() else None)

    # pT used for every pT cut: corrected pT, or raw L1 pT for models without a pT output
    cut_pts = [c if c is not None else reco_pt for c in corr_pts]
    cut_labels = [l if c is not None else l + " (raw pT)" for l, c in zip(labels, corr_pts)]
    no_pt = [l for l, c in zip(labels, corr_pts) if c is None]
    if no_pt:
        print("No pT output (trained without --pt_regress): %s -> raw L1 pT is used for their pT cuts, "
              "and they are not in the pT plots" % ", ".join(no_pt))

    # --- save test-set outputs for your own plots ---
    for label, score, corr in zip(labels, scores, corr_pts):
        npz = os.path.join(args.plot_dir, re.sub(r"[^A-Za-z0-9_.-]+", "_", label) + "_test.npz")
        np.savez(npz, id_score=score, corrected_pt=corr if corr is not None else np.full_like(score, np.nan),
                 reco_pt=reco_pt, ptcorr_cmssw=test['ptcorr'], gen_pt=test['gen_pt'], gen_eta=test['gen_eta'],
                 eta=test['eta'], label=y, event_id=test['event_id'])

    # --- regions: always 'all'; barrel and endcap separately if the range crosses |eta| = 1.5 ---
    lo_all, hi_all = test_cfg["eta_min"], test_cfg["eta_max"]
    regions = [("all", np.ones_like(y, bool), lo_all, hi_all)]
    if lo_all < BARREL_ETA < hi_all:
        regions += [("barrel", aeta < BARREL_ETA, lo_all, BARREL_ETA), ("endcap", aeta >= BARREL_ETA, BARREL_ETA, hi_all)]

    # MinBias candidates: event index per row (for per-event rates)
    bkg_rows = y == 0
    _, bkg_inv_all = np.unique(test['event_id'][bkg_rows], axis=0, return_inverse=True)
    ev_inv = np.full(len(y), -1)
    ev_inv[bkg_rows] = np.asarray(bkg_inv_all).reshape(-1)

    plot_roc(args, regions, y, scores, labels)
    plot_rate_vs_eff(args, test_cfg, regions, y, scores, cut_pts, cut_labels, ev_inv, n_test_events)
    plot_pt_response(args, regions, y, test, reco_pt, corr_pts, labels)
    plot_pt_distribution(args, regions, y, test, corr_pts, labels)
    dl = ditau_lines(args, test_cfg, y, scores, cut_pts, ev_inv, n_test_events)
    eff_in = efficiency_inputs(args, test_cfg, files, test, y)
    wps = choose_working_points(args, dl["lines"], eff_in, scores, cut_pts, cut_labels) if eff_in else None
    plot_rate_maps(args, dl, wps, cut_labels)
    plot_pair_maps(args, y, scores, cut_pts, ev_inv, n_test_events, eff_in, cut_labels)
    glines = gen_lines(args, dl["lines"], eff_in, scores, cut_pts) if eff_in else None
    if glines is not None:
        plot_stars_gen(args, glines, wps, cut_labels)
    if CMSSW_LABEL in labels:
        compare_to_cmssw(args, dl["lines"], glines, labels, cut_labels)
    if eff_in:
        plot_efficiency(args, eff_in, wps, scores, cut_pts, cut_labels)
        two_region = choose_two_region(args, y, scores, cut_pts, ev_inv, n_test_events, eff_in, cut_labels, wps)
        linear = choose_linear(args, y, scores, cut_pts, ev_inv, n_test_events, eff_in, cut_labels, wps)
        plot_efficiency_working_points(args, eff_in, wps, two_region, scores, cut_pts, cut_labels, linear)
        plot_efficiency_no_nn(args, eff_in)
        plot_efficiency_regions(args, eff_in, wps, scores, cut_pts, cut_labels)
        plot_efficiency_ditau(args, eff_in, wps, scores, cut_pts, cut_labels, y, ev_inv, n_test_events,
                              candidate_charge(test))
        plot_efficiency_ditau(args, eff_in, wps, scores, cut_pts, cut_labels, y, ev_inv, n_test_events,
                              candidate_charge_cone(test, args.charge_cone), rule="cone", fname="efficiency_ditau_cone.png")
        plot_efficiency_ditau(args, eff_in, wps, scores, cut_pts, cut_labels, y, ev_inv, n_test_events,
                              candidate_charge(test), fname="efficiency_ditau_linear.png", linear=linear)
    print("Plots written to", args.plot_dir)


# ============================== the plots ==============================
def plot_roc(args, regions, y, scores, labels):
    fig, axes = panels(len(regions))
    for ax, (rname, rmask, lo, hi) in zip(axes, regions):
        for i, (score, label) in enumerate(zip(scores, labels)):
            ym, sm = y[rmask], score[rmask]
            if len(np.unique(ym)) < 2:
                continue
            fpr, tpr, _ = roc_curve(ym, sm)
            auc_ = auc(fpr, tpr)
            print("%s [%s] AUC %.3f" % (label, rname, auc_))
            ax.plot(fpr, tpr, label="%s (AUC = %.3f)" % (label, auc_), **line_style(i, label))
        ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
        ax.set_title(region_title(lo, hi))
        legend_small(ax, "lower right")
    save(fig, args.plot_dir, "roc.png", tight=False)


def plot_rate_vs_eff(args, test_cfg, regions, y, scores, cut_pts, cut_labels, ev_inv, n_test_events):
    """Rows: corrected-pT cut; columns: regions. Efficiency = taus with corrected pT > cut and score > t, divided by
    ALL test taus of the region (the same denominator for every model and row)."""
    pt_rows = [test_cfg["pt_cut"]] + sorted(c for c in set(args.rate_pt_cuts) if c > test_cfg["pt_cut"])
    nr, nc = len(pt_rows), len(regions)
    fig, axes = plt.subplots(nr, nc, figsize=(PANEL[0] * nc, PANEL[1] * nr), squeeze=False, layout="constrained")
    for r, ptc in enumerate(pt_rows):
        for c, (rname, rmask, lo, hi) in enumerate(regions):
            ax = axes[r, c]
            sig_den = rmask & (y == 1)
            for i, (score, cpt, label) in enumerate(zip(scores, cut_pts, cut_labels)):
                sig = sig_den & (cpt > ptc)
                bkg = rmask & (y == 0) & (cpt > ptc)
                eff, rate = rate_curve(score[sig], sig_den.sum(), score[bkg], ev_inv[bkg], n_test_events)
                ax.plot(eff, rate, label=label, **line_style(i, label))
            ax.set_yscale("log"); ax.set_ylim(0.1, 1e3); ax.set_xlim(0, 1)
            ax.set_xlabel(r"$\tau_h$ efficiency")
            ax.set_ylabel(r"Single $\tau_h$ rate [kHz]")
            ax.set_title(r"%s,  $p_T^{corr} > %g$ GeV" % (region_title(lo, hi), ptc))
    h, l = axes[0, 0].get_legend_handles_labels()
    legend_right(fig, h, l, title="MinBias rate; efficiency over all test taus")
    save(fig, args.plot_dir, "rate_vs_eff.png")


def plot_pt_response(args, regions, y, test, reco_pt, corr_pts, labels):
    curves = [("L1 (raw)", reco_pt, dict(color="black", linestyle="-", linewidth=LINE_WIDTH))] + \
             [(l, c, line_style(i, l)) for i, (l, c) in enumerate(zip(labels, corr_pts)) if c is not None]
    if len(curves) < 2:
        return
    fig, axes = panels(len(regions))
    for ax, (rname, rmask, lo, hi) in zip(axes, regions):
        sig = rmask & (y == 1)
        if not sig.any():
            continue
        for name, pt_vals, style in curves:
            r = pt_vals[sig] / test['gen_pt'][sig]
            q16, q50, q84 = np.percentile(r, [16, 50, 84])
            ax.hist(r, bins=60, range=(0, 3), histtype='step', density=True, **style,
                    label="%s (median %.2f, res. %.2f)" % (name, q50, (q84 - q16) / 2 / q50))
        ax.set_xlabel(r"$p_T / p_T^{gen}$"); ax.set_ylabel("a.u.")
        ax.set_title(region_title(lo, hi))
        legend_small(ax, "upper right")
    save(fig, args.plot_dir, "pt_response.png")


def plot_pt_distribution(args, regions, y, test, corr_pts, labels):
    """Gen pT (filled grey) and each NN's corrected pT (thin steps), for the test taus."""
    curves = [(i, l, c) for i, (l, c) in enumerate(zip(labels, corr_pts)) if c is not None]
    if not curves:
        return
    fig, axes = panels(len(regions))
    bins = np.linspace(0, 300, 31)
    thin = max(0.8, 0.5 * LINE_WIDTH)
    for ax, (rname, rmask, lo, hi) in zip(axes, regions):
        sig = rmask & (y == 1)
        if not sig.any():
            continue
        ax.hist(test['gen_pt'][sig], bins=bins, density=True, histtype="stepfilled", color="#d3d3d3",
                label="Truth (gen)")
        for i, l, c in curves:
            ax.hist(c[sig], bins=bins, density=True, histtype="step", label=l + " (corrected)", **line_style(i, l, thin))
        ax.set_xlabel(r"$p_T$ [GeV]"); ax.set_ylabel("a.u.")
        ax.set_title(region_title(lo, hi))
    h, l = axes[0].get_legend_handles_labels()
    legend_right(fig, h, l)
    save(fig, args.plot_dir, "pt_distribution.png")


def ditau_lines(args, test_cfg, y, scores, cut_pts, ev_inv, n_test_events):
    """Per model: the di-tau rate map, and its 28 kHz line = for every score cut (steps of 0.01), the pT cut that
    gives the --ditau_rate. Di-tau rate = MinBias events with >= 2 candidates passing both cuts (test |eta| range)."""
    bkg = y == 0
    score_grid = np.round(np.arange(0, 1.0, 0.01), 2)
    pt_grid = np.arange(np.floor(test_cfg["pt_cut"]), args.map_pt_max + 1e-6, 1.)
    k_allowed = int(np.floor(args.ditau_rate * n_test_events / MINBIAS_RATE_KHZ))  # events allowed to fire
    to_rate = MINBIAS_RATE_KHZ / n_test_events
    maps, lines = [], []
    for score, cpt in zip(scores, cut_pts):
        grid = np.zeros((len(score_grid), len(pt_grid)))
        line = []
        for j, s in enumerate(score_grid):
            sec = second_pts(cpt, ev_inv, bkg & (score > s))
            grid[j] = (len(sec) - np.searchsorted(sec, pt_grid, side="right")) * to_rate
            if len(sec) > k_allowed:              # cut at the (k+1)-th highest 2nd pT -> at most k events fire
                x = sec[::-1][k_allowed]
                line.append((s, x, (len(sec) - np.searchsorted(sec, x, side="right")) * to_rate))
        maps.append(grid)
        lines.append(np.array(line).reshape(-1, 3))   # columns: score cut, pT cut, rate (kHz)
    return dict(maps=maps, lines=lines, score_grid=score_grid, pt_grid=pt_grid, to_rate=to_rate)


def efficiency_inputs(args, test_cfg, files, test, y):
    """True taus of the test signal events in the |eta| range (denominator, also those without an L1 candidate), and
    for every signal candidate the index of its true tau (a tau passes if ANY of its candidates passes)."""
    if not np.isfinite(test["gen_eta"][y == 1]).any():
        print("No geneta1 branch -> skipping working points and efficiency plots")
        return None
    gen = load_gen_taus(test_cfg, "test", files["sig"])
    lo, hi = test_cfg["eta_min"], test_cfg["eta_max"]
    acc = (np.abs(gen["gen_eta"]) >= lo) & (np.abs(gen["gen_eta"]) < hi)
    gen = {k: v[acc] for k, v in gen.items()}
    cand = np.where((y == 1) & (np.abs(test["gen_eta"]) >= lo) & (np.abs(test["gen_eta"]) < hi))[0]
    key = lambda ev, pt: np.concatenate([ev, np.round(pt * 100).astype(np.uint64)[:, None]], axis=1)
    _, inv = np.unique(np.concatenate([key(gen["event_id"], gen["gen_pt"]), key(test["event_id"][cand], test["gen_pt"][cand])]),
                       axis=0, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    pos = np.full(inv.max() + 1, -1)
    pos[inv[:len(gen["gen_pt"])]] = np.arange(len(gen["gen_pt"]))
    tau_of = pos[inv[len(gen["gen_pt"]):]]
    ok = tau_of >= 0
    return dict(gen_pt=gen["gen_pt"], gen_eta=gen["gen_eta"], event_id=gen["event_id"], cand=cand[ok], tau_of=tau_of[ok], hi=hi)


def tau_reco_pt(eff_in, cpt):
    """Per true tau: the corrected L1 pT (what the trigger cuts on) of its highest-pT matched candidate; NaN if none."""
    r = np.full(len(eff_in["gen_pt"]), np.nan)
    np.fmax.at(r, eff_in["tau_of"], cpt[eff_in["cand"]])
    return r


def candidate_charge_cone(test, dr=0.1):
    """Charge of each L1 tau candidate: sign of the summed charge of its charged particles (electron, muon, charged
    hadron) within dR < dr of the seed (dEta, dPhi of the stored particles). 0 if that sum is 0 or there are none."""
    X, q = test["X"], test["extra"][:, :, extra_feat_names.index("charge")]
    charged = ((X[:, :, 4] == 1) | (X[:, :, 5] == 1) | (X[:, :, 7] == 1)) & (X[:, :, 0] > 0)
    in_cone = np.hypot(X[:, :, 1], X[:, :, 2]) < dr
    return np.sign(np.where(charged & in_cone, q, 0.).sum(axis=1))


def candidate_charge(test):
    """Charge of each L1 tau candidate: the charge of its highest-pT charged particle (electron, muon, charged hadron;
    particles are stored highest pT first). That is the seed whenever the seed is charged, as in the firmware, which
    takes the tau charge from the seed. 0 if the cone has no charged particle (such candidates never count as
    opposite-charge). Uses only the particles the ntuples store."""
    X, q = test["X"], test["extra"][:, :, extra_feat_names.index("charge")]
    charged = (X[:, :, 4] == 1) | (X[:, :, 5] == 1) | (X[:, :, 7] == 1)
    first = np.argmax(charged, axis=1)
    return np.where(charged.any(axis=1), np.sign(q[np.arange(len(q)), first]), 0.)


def taus_passing_charge(eff_in, score, cpt, s, x, cand_q, ok_all=None):
    """Like taus_passing, plus each true tau's charge: that of its highest-pT passing candidate (0 if none passes).
    ok_all: bool per candidate (any cut rule) instead of score > s and pT > x."""
    c = eff_in["cand"]
    ok = ok_all[c] if ok_all is not None else (score[c] > s) & (cpt[c] > x)
    tau, pt, q = eff_in["tau_of"][ok], cpt[c][ok], cand_q[c][ok]
    passed = np.zeros(len(eff_in["gen_pt"]), bool)
    charge = np.zeros(len(eff_in["gen_pt"]))
    if len(tau):
        order = np.lexsort((-pt, tau))
        _, first = np.unique(tau[order], return_index=True)
        best = order[first]
        passed[tau[best]] = True
        charge[tau[best]] = q[best]
    return passed, charge


def ditau_events(eff_in):
    """Signal events with >= 2 true taus in the |eta| range: (leading, subleading) tau index per event (by gen pT)."""
    if not len(eff_in["gen_pt"]):
        return np.array([], int), np.array([], int)
    _, inv = np.unique(eff_in["event_id"], axis=0, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    order = np.lexsort((-eff_in["gen_pt"], inv))
    e = inv[order]
    start = np.r_[True, e[1:] != e[:-1]]
    rank = np.arange(len(e)) - np.maximum.accumulate(np.where(start, np.arange(len(e)), 0))
    lead, sub = order[rank == 0], order[rank == 1]
    return lead[np.isin(e[rank == 0], e[rank == 1])], sub


def ditau_rate_at(y, score, cpt, s, x, ev_inv, n_events, cand_q=None, charge="os", ok_all=None):
    """MinBias di-tau rate (kHz) of one cut pair: events with >= 2 passing candidates. With cand_q, only pairs with
    charge = 'os' (a passing positive AND a passing negative candidate) or 'ss' (>= 2 passing positives or >= 2
    passing negatives). Candidates with charge 0 never count in a charged pair."""
    m = (y == 0) & (ok_all if ok_all is not None else (score > s) & (cpt > x))
    e = ev_inv[m]
    if not len(e):
        return 0.
    if cand_q is None:
        n = (np.bincount(e) >= 2).sum()
    else:
        q = cand_q[m]
        pos = np.bincount(e[q > 0], minlength=e.max() + 1)
        neg = np.bincount(e[q < 0], minlength=e.max() + 1)
        n = ((pos > 0) & (neg > 0)).sum() if charge == "os" else ((pos >= 2) | (neg >= 2)).sum()
    return n / n_events * MINBIAS_RATE_KHZ


def taus_passing(eff_in, score, cpt, s, x):
    """Boolean per true tau: has a candidate with score > s and pT > x."""
    c = eff_in["cand"]
    passed = np.zeros(len(eff_in["gen_pt"]), bool)
    passed[eff_in["tau_of"][(score[c] > s) & (cpt[c] > x)]] = True
    return passed


def erf_turnon(p, plateau, mu, sigma):
    """Turn-on curve: plateau x the chance that a Gaussian-smeared measurement of true pT p passes a cut at mu."""
    return plateau * 0.5 * (1. + erf((p - mu) / (np.sqrt(2.) * sigma)))


def turnon_point(args, gen_pt, passed):
    """Gen pT where the efficiency reaches --turnon_frac of its plateau (--turnon_method fit or crossing). inf if not."""
    if args.turnon_method == "fit":
        t = turnon_fit(args, gen_pt, passed)
        if t is not None:
            return t
    return turnon_crossing(args, gen_pt, passed)      # fallback when the fit fails


def turnon_fit(args, gen_pt, passed, return_params=False):
    """Fit efficiency vs gen pT (2 GeV bins up to 150 GeV) with erf_turnon; turn-on = the gen pT where the fitted curve
    reaches turnon_frac x the fitted plateau = mu + sqrt(2) sigma erfinv(2 turnon_frac - 1). None if the fit fails."""
    bins = np.arange(0., 152., 2.)
    k, n = np.histogram(gen_pt[passed], bins)[0], np.histogram(gen_pt, bins)[0]
    ok = n > 0
    if ok.sum() < 5 or not passed.any():
        return None
    x, e, nn = (0.5 * (bins[1:] + bins[:-1]))[ok], k[ok] / n[ok], n[ok]
    err = np.sqrt((e * (1 - e) + 1. / nn) / nn)                # binomial, never 0
    high = gen_pt > args.plateau_gen_pt
    p0 = [max(passed[high].mean() if high.any() else e.max(), 1e-3), x[np.argmax(e >= 0.5 * e.max())], 10.]
    try:
        (pl, mu, sg), _ = curve_fit(erf_turnon, x, e, p0=p0, sigma=err, bounds=([0., -50., 0.5], [1., 400., 150.]),
                                    maxfev=5000)
    except (RuntimeError, ValueError):
        return None
    if pl <= 0:
        return None
    t = mu + np.sqrt(2.) * sg * erfinv(2. * args.turnon_frac - 1.)
    return (t, pl, mu, sg) if return_params else t


def turnon_crossing(args, gen_pt, passed):
    """Lowest gen pT where the efficiency (2 GeV bins, smoothed over 3 bins) reaches --turnon_frac of the plateau
    (efficiency for gen pT > --plateau_gen_pt). inf if never reached."""
    plateau_taus = gen_pt > args.plateau_gen_pt
    if not plateau_taus.any():
        return np.inf
    target = args.turnon_frac * passed[plateau_taus].mean()
    bins = np.arange(0, args.plateau_gen_pt + 2, 2.)
    k = np.convolve(np.histogram(gen_pt[passed], bins)[0], np.ones(3), "same")
    n = np.convolve(np.histogram(gen_pt, bins)[0], np.ones(3), "same")
    with np.errstate(invalid="ignore", divide="ignore"):
        e = np.where(n > 0, k / n, 0.)
    above = np.where(e >= target)[0]
    if target <= 0 or not len(above):
        return np.inf
    j = above[0]
    centers = 0.5 * (bins[1:] + bins[:-1])
    if j == 0:
        return centers[0]
    return np.interp(target, [e[j - 1], e[j]], [centers[j - 1], centers[j]])   # linear between the two bins


def choose_working_points(args, lines, eff_in, scores, cut_pts, cut_labels):
    """Three working points per model, all on its 28 kHz line (single-tau efficiency):
      max_eff: the point where the most true taus pass;
      turnon:  the point whose efficiency-vs-gen-pT reaches --turnon_frac (80%) of its plateau at the lowest gen pT;
      plateau: the point with the highest efficiency for gen pT > --plateau_gen_pt;
      turnon_eff: the point with the highest efficiency for gen pT in --turnon_region."""
    wps = []
    high = eff_in["gen_pt"] > args.plateau_gen_pt
    mid = turnon_region_mask(args, eff_in)
    for score, cpt, line, label in zip(scores, cut_pts, lines, cut_labels):
        best = {}
        for s, x, rate in line:
            passed = taus_passing(eff_in, score, cpt, s, x)
            eff, ton = passed.mean(), turnon_point(args, eff_in["gen_pt"], passed)
            plat = passed[high].mean() if high.any() else 0.
            w = dict(score=s, pt=x, rate=rate, eff=eff, turnon=ton, plateau=plat, turnon_eff=passed[mid].mean() if mid.any() else 0.)
            if "max_eff" not in best or eff > best["max_eff"]["eff"]:
                best["max_eff"] = w
            if "turnon" not in best or (ton, -eff) < (best["turnon"]["turnon"], -best["turnon"]["eff"]):
                best["turnon"] = w
            if "plateau" not in best or (plat, eff) > (best["plateau"]["plateau"], best["plateau"]["eff"]):
                best["plateau"] = w
            if "turnon_eff" not in best or (w["turnon_eff"], eff) > (best["turnon_eff"]["turnon_eff"], best["turnon_eff"]["eff"]):
                best["turnon_eff"] = w
        wps.append(best)
        for kind, w in best.items():
            print("%s working point [%s]: score > %.2f, pT > %.1f GeV -> di-tau %.1f kHz, efficiency %.3f, "
                  "%g%% turn-on at %.1f GeV" % (label, kind, w["score"], w["pt"], w["rate"], w["eff"], 100 * args.turnon_frac, w["turnon"]))
    return wps


WP_MARKERS = {"max_eff": dict(marker="o", label="highest efficiency"), "turnon": dict(marker="s", label="lowest turn-on"),
              "plateau": dict(marker="D", label="highest plateau"),
              "turnon_eff": dict(marker="^", label="highest turn-on efficiency")}   # all on the 28 kHz line (two_region isn't)


def plot_rate_maps(args, dl, wps, cut_labels):
    """One di-tau rate map per model (stars: the 28 kHz line every 0.05 in score; open markers: its working points),
    and all models' stars on one plot."""
    score_grid, pt_grid, to_rate = dl["score_grid"], dl["pt_grid"], dl["to_rate"]
    star_rows = lambda line: line[np.isclose((line[:, 0] * 100) % 5, 0) | np.isclose((line[:, 0] * 100) % 5, 5)]
    n = len(dl["maps"])
    fig, axes = panels(n, ncols=min(n, 4))
    vmax = max(m.max() for m in dl["maps"]) or 1.
    norm = LogNorm(vmin=max(to_rate, 1e-2), vmax=max(vmax, 10 * to_rate))
    s_edges, p_edges = np.r_[score_grid, 1.0], np.r_[pt_grid, pt_grid[-1] + 1]
    for i, (ax, grid, line, label) in enumerate(zip(axes, dl["maps"], dl["lines"], cut_labels)):
        mesh = ax.pcolormesh(s_edges, p_edges, np.ma.masked_equal(grid.T, 0), norm=norm, cmap="Spectral_r", shading="flat")
        st = star_rows(line)
        if len(st):
            ax.plot(st[:, 0], st[:, 1], "*", color="firebrick", markersize=11)
        for kind, w in ((k, w) for k, w in (wps[i] if wps else {}).items() if k in WP_MARKERS):
            ax.plot(w["score"], w["pt"], WP_MARKERS[kind]["marker"], markersize=14, markerfacecolor="none",
                    markeredgecolor="black", markeredgewidth=2)
        ax.set_xlim(0, 1); ax.set_ylim(pt_grid[0], args.map_pt_max)
        ax.set_xlabel("Min NN score"); ax.set_ylabel(r"Min $p_T$ [GeV]")
        ax.set_title(label)
    fig.colorbar(mesh, ax=list(axes), label=r"Di-$\tau_h$ rate [kHz]", pad=0.02)
    handles = [Line2D([], [], marker="*", color="firebrick", linestyle="none", markersize=11)]
    names = [r"%g kHz" % args.ditau_rate]
    if wps:
        for kind in WP_MARKERS:
            handles.append(Line2D([], [], marker=WP_MARKERS[kind]["marker"], markerfacecolor="none", markeredgecolor="black",
                                  linestyle="none", markersize=12))
            names.append("Working point: " + WP_MARKERS[kind]["label"])
    fig.legend(handles, names, loc="outside upper center", ncol=len(names), fontsize="small", frameon=False)
    fig.savefig(os.path.join(args.plot_dir, "rate_maps.png"), bbox_inches="tight", dpi=110)
    plt.close(fig)
    print("Wrote", os.path.join(args.plot_dir, "rate_maps.png"))

    # --- all models' stars on one plot (no colours of rate) ---
    fig, ax = plt.subplots(figsize=(PANEL[0] * 1.2, PANEL[1] * 1.1), layout="constrained")
    for i, (line, label) in enumerate(zip(dl["lines"], cut_labels)):
        st = star_rows(line)
        style = line_style(i, labels_raw(label), width=max(0.8, 0.4 * LINE_WIDTH))
        if len(st):
            ax.plot(st[:, 0], st[:, 1], marker=marker(i, labels_raw(label)), markersize=8, label=label, **style)
        for kind, w in ((k, w) for k, w in (wps[i] if wps else {}).items() if k in WP_MARKERS):
            ax.plot(w["score"], w["pt"], WP_MARKERS[kind]["marker"], markersize=13, markerfacecolor="none",
                    markeredgecolor=style["color"], markeredgewidth=1.8)
    ax.set_xlim(0, 1); ax.set_ylim(pt_grid[0], args.map_pt_max)
    ax.set_xlabel("Min NN score"); ax.set_ylabel(r"Min $p_T$ [GeV]")
    cms_label(ax)
    h, l = ax.get_legend_handles_labels()
    if wps:
        for kind in WP_MARKERS:
            h.append(Line2D([], [], marker=WP_MARKERS[kind]["marker"], markerfacecolor="none", markeredgecolor="grey",
                            linestyle="none", markersize=12))
            l.append("Working point: " + WP_MARKERS[kind]["label"])
    legend_right(fig, h, l, title=r"Cuts giving a di-$\tau_h$ rate of %g kHz" % args.ditau_rate)
    save(fig, args.plot_dir, "rate_map_stars.png")


def gen_lines(args, lines, eff_in, scores, cut_pts):
    """The same di-tau lines with gen pT on the y axis: each star (score > s, corrected pT > x) is translated to the gen pT
    where its efficiency reaches --turnon_frac (80%) of the plateau. Gen pT is the same truth for every model, so a model's
    pT calibration can't move its line. Stars whose turn-on never reaches that point are left out."""
    out = []
    for line, score, cpt in zip(lines, scores, cut_pts):
        pts = [(sc, turnon_point(args, eff_in["gen_pt"], taus_passing(eff_in, score, cpt, sc, x))) for sc, x, _ in line]
        out.append(np.array([(sc, g) for sc, g in pts if np.isfinite(g)]).reshape(-1, 2))
    return out


def line_delta(line, ref):
    """line minus ref (both: rows of [score cut, pT, ...]) at the score cuts both reach.
    Returns (mean, min, max, fraction below) or None if they share no score cut."""
    ref_y = {round(float(r[0]), 2): r[1] for r in ref}
    d = np.array([r[1] - ref_y[round(float(r[0]), 2)] for r in line if round(float(r[0]), 2) in ref_y])
    return (d.mean(), d.min(), d.max(), (d < 0).mean()) if len(d) else None


def compare_to_cmssw(args, lines, glines, labels, cut_labels):
    """Each model's di-tau line vs the deployed NN's, at the same score cuts: in corrected pT (the stars) and in
    equivalent gen pT. Negative = below the deployed line. Printed (most below in gen pT first), saved as CSV."""
    i_ref = labels.index(CMSSW_LABEL)
    rows = []
    for i, label in enumerate(cut_labels):
        if i == i_ref:
            continue
        reco = line_delta(lines[i], lines[i_ref])
        gen = line_delta(glines[i], glines[i_ref]) if glines is not None else None
        rows.append((label, reco, gen))
    key = lambda r: (r[2] or r[1] or (np.inf,))[0]
    rows.sort(key=key)
    fmt = lambda v: ("%+.2f,%+.2f,%+.2f,%.2f" % v) if v else ",,,"
    path = os.path.join(args.plot_dir, "rate_line_vs_cmssw.csv")
    with open(path, "w") as f:
        f.write("model,mean_dpt_GeV,min_dpt_GeV,max_dpt_GeV,fraction_below,"
                "mean_dgenpt_GeV,min_dgenpt_GeV,max_dgenpt_GeV,fraction_below_gen\n")
        for label, reco, gen in rows:
            f.write("%s,%s,%s\n" % (label, fmt(reco), fmt(gen)))
    print("\n%g kHz di-tau line vs the deployed NN, at the same score cuts (negative = below the deployed line):" % args.ditau_rate)
    print("  %-56s %24s   %24s" % ("", "corrected pT [GeV]", "equivalent gen pT [GeV]"))
    print("  %-56s %8s %6s %8s   %8s %6s %8s" % ("model", "mean", "min", "% below", "mean", "min", "% below"))
    show = lambda v: ("%+8.2f %+6.1f %7.0f%%" % (v[0], v[1], 100 * v[3])) if v else "%24s" % "-"
    for label, reco, gen in rows:
        print("  %-56s %s   %s" % (label[:56], show(reco), show(gen)))
    print("Wrote", path)


def plot_stars_gen(args, glines, wps, cut_labels):
    """Like rate_map_stars.png, with the equivalent gen pT (--turnon_frac of plateau) on the y axis."""
    fig, ax = plt.subplots(figsize=(PANEL[0] * 1.2, PANEL[1] * 1.1), layout="constrained")
    star = lambda g: g[np.isclose((g[:, 0] * 100) % 5, 0) | np.isclose((g[:, 0] * 100) % 5, 5)]
    for i, (g, label) in enumerate(zip(glines, cut_labels)):
        st = star(g)
        style = line_style(i, labels_raw(label), width=max(0.8, 0.4 * LINE_WIDTH))
        if len(st):
            ax.plot(st[:, 0], st[:, 1], marker=marker(i, labels_raw(label)), markersize=8, label=label, **style)
        if wps and "turnon" in wps[i] and np.isfinite(wps[i]["turnon"]["turnon"]):
            ax.plot(wps[i]["turnon"]["score"], wps[i]["turnon"]["turnon"], "s", markersize=13, markerfacecolor="none",
                    markeredgecolor=style["color"], markeredgewidth=1.8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Min NN score")
    ax.set_ylabel(r"Equivalent $p_T^{gen}$ threshold [GeV]")
    cms_label(ax)
    h, l = ax.get_legend_handles_labels()
    if wps:
        h.append(Line2D([], [], marker="s", markerfacecolor="none", markeredgecolor="grey", linestyle="none", markersize=12))
        l.append("Working point: lowest turn-on")
    legend_right(fig, h, l, title=r"Cuts giving a di-$\tau_h$ rate of %g kHz;" "\n"
                                  r"y = $p_T^{gen}$ where efficiency reaches %g%% of plateau" % (args.ditau_rate, 100 * args.turnon_frac))
    save(fig, args.plot_dir, "rate_map_stars_gen.png")


def labels_raw(label):
    return label[:-len(" (raw pT)")] if label.endswith(" (raw pT)") else label


def plot_efficiency(args, eff_in, wps, scores, cut_pts, cut_labels):
    """For each kind of working point, one figure: efficiency vs gen pT, vs gen eta (gen pT > --eff_gen_pt), and vs
    reco pT (the corrected L1 pT the trigger cuts on; taus with an L1 candidate).
    Each model at ITS OWN working point (both give the same di-tau rate, so the comparison is fair).
    Denominator: every true tau of the test signal events in the |eta| range (also those without an L1 candidate)."""
    hi = eff_in["hi"]
    gpt, geta = eff_in["gen_pt"], eff_in["gen_eta"]
    pt_bins, eta_bins = efficiency_bins(eff_in)
    plateau = gpt > args.eff_gen_pt
    den_pt, den_eta = np.histogram(gpt, pt_bins)[0], np.histogram(geta[plateau], eta_bins)[0]
    thin = max(0.8, 0.5 * LINE_WIDTH)
    files = {"max_eff": "efficiency_max_eff.png", "turnon": "efficiency_turnon.png"}
    titles = {"max_eff": r"Each model at its highest-efficiency point with a di-$\tau_h$ rate of %g kHz" % args.ditau_rate,
              "turnon": r"Each model at its lowest-turn-on point (%g%% of plateau) with a di-$\tau_h$ rate of %g kHz"
                        % (100 * args.turnon_frac, args.ditau_rate)}
    for kind in ["max_eff", "turnon"]:
        fig, axes = panels(3)
        for i, (score, cpt, label, wp) in enumerate(zip(scores, cut_pts, cut_labels, wps)):
            if kind not in wp:
                continue
            w = wp[kind]
            passed = taus_passing(eff_in, score, cpt, w["score"], w["pt"])
            style = line_style(i, labels_raw(label), thin)
            mk = dict(marker=marker(i, labels_raw(label)), markersize=4, capsize=0, elinewidth=thin)
            extra = ("efficiency %.2f" % w["eff"]) if kind == "max_eff" else \
                    ("%g%% at %.0f GeV" % (100 * args.turnon_frac, w["turnon"]))
            legend = r"%s: score > %.2f, $p_T$ > %.1f GeV (%s)" % (label, w["score"], w["pt"], extra)
            for col, (k, n, b) in enumerate(single_hists(args, eff_in, passed, tau_reco_pt(eff_in, cpt))):
                e, el, eh = clopper_pearson(k, n)
                axes[col].errorbar(0.5 * (b[1:] + b[:-1]), e, yerr=[el, eh], label=legend if col == 0 else None, **style, **mk)
        passed = taus_passing(eff_in, scores[0], cut_pts[0], -np.inf, -np.inf)   # No NN: the tau has an L1 candidate
        for col, (k, n, b) in enumerate(single_hists(args, eff_in, passed, tau_reco_pt(eff_in, cut_pts[0]))):
            e, el, eh = clopper_pearson(k, n)
            axes[col].errorbar(0.5 * (b[1:] + b[:-1]), e, yerr=[el, eh], label=NO_NN_LABEL if col == 0 else None,
                               **NO_NN_STYLE, markersize=4, capsize=0)
        style_eff_axes(axes, eff_in, SINGLE_XLABELS)
        axes[1].set_title(r"$p_T^{gen} > %g$ GeV" % args.eff_gen_pt, fontsize=12)
        axes[2].set_title(RECO_TITLE, fontsize=11)
        h, l = axes[0].get_legend_handles_labels()
        legend_right(fig, h, l, title=titles[kind])
        save(fig, args.plot_dir, files[kind])


def turnon_region_mask(args, eff_in):
    """True taus with gen pT inside --turnon_region."""
    lo, hi = args.turnon_region
    return (eff_in["gen_pt"] >= lo) & (eff_in["gen_pt"] < hi)


def presorted_bkg(y, cpt, ev_inv):
    """MinBias candidate indices sorted by event, then by pT (highest first), and where each event starts."""
    idx = np.where(y == 0)[0]
    idx = idx[np.lexsort((-cpt[idx], ev_inv[idx]))]
    e = ev_inv[idx]
    return idx, np.r_[True, e[1:] != e[:-1]]


def second_pts_presorted(cpt, idx, start, ok):
    """second_pts for candidates idx (presorted_bkg) that pass ok (bool, same order): fast, no sorting per cut."""
    c = np.cumsum(ok)
    before = np.maximum.accumulate(np.where(start, c - ok, 0))     # passing candidates in earlier events
    return np.sort(cpt[idx][ok & (c - before == 2)])


def two_region_rule(score, cpt, w):
    """Bool per candidate: L1 pT > x and score > s_low (L1 pT < P) or score > s_high (L1 pT >= P)."""
    return (cpt > w["pt"]) & (score > np.where(cpt < w["P"], w["s_low"], w["s_high"]))


def choose_two_region(args, y, scores, cut_pts, ev_inv, n_events, eff_in, cut_labels, wps=None):
    """Per model, the best pT-dependent score cut at the --ditau_rate di-tau rate (single-tau efficiency): for every
    P in --two_region_P and every s_high <= s_low (steps of --two_region_score_step), x = the L1 pT cut that gives the
    rate (MinBias events with >= 2 candidates passing the rule); best = highest --two_region_metric.
    The single-cut working points (wps, scanned in finer score steps) are candidates too (s_low = s_high), so the
    result is never worse than them."""
    k_allowed = int(np.floor(args.ditau_rate * n_events / MINBIAS_RATE_KHZ))
    grid = np.round(np.arange(0, 1 + 1e-9, args.two_region_score_step), 4)
    high = eff_in["gen_pt"] > args.plateau_gen_pt
    mid = turnon_region_mask(args, eff_in)
    c = eff_in["cand"]
    out = []
    for m, (score, cpt, label) in enumerate(zip(scores, cut_pts, cut_labels)):
        idx, start = presorted_bkg(y, cpt, ev_inv)
        best, n_tried = None, 0

        def consider(w):
            nonlocal best, n_tried
            passed = np.zeros(len(eff_in["gen_pt"]), bool)
            passed[eff_in["tau_of"][two_region_rule(score[c], cpt[c], w)]] = True
            w.update(eff=passed.mean(), plateau=passed[high].mean() if high.any() else 0.,
                     turnon_eff=passed[mid].mean() if mid.any() else 0., turnon=turnon_point(args, eff_in["gen_pt"], passed))
            key = {"overall": (w["eff"],), "plateau": (w["plateau"], w["eff"]),
                   "turnon": (-w["turnon"], w["eff"])}[args.two_region_metric]
            n_tried += 1
            if best is None or key > best[0]:
                best = (key, w)

        for w1 in (wps[m].values() if wps and wps[m] else []):      # single cuts: s_low = s_high
            consider(dict(P=args.two_region_P[0], s_low=w1["score"], s_high=w1["score"], pt=w1["pt"], rate=w1["rate"]))
        for P in args.two_region_P:
            for s_low in grid:
                for s_high in grid[grid <= s_low]:
                    thr = np.where(cpt[idx] < P, s_low, s_high)
                    sec = second_pts_presorted(cpt, idx, start, score[idx] > thr)
                    if len(sec) <= k_allowed:      # below the rate even without a pT cut: not on the 28 kHz line
                        continue
                    x = sec[::-1][k_allowed]
                    consider(dict(P=P, s_low=s_low, s_high=s_high, pt=x,
                                  rate=(len(sec) - np.searchsorted(sec, x, side="right")) * MINBIAS_RATE_KHZ / n_events))
        out.append(best[1] if best else None)
        if best:
            w = best[1]
            print("%s working point [two_region, best %s of %i]: pT > %.1f GeV, score > %.2f (L1 pT < %g) / > %.2f "
                  "(L1 pT >= %g) -> di-tau %.1f kHz, efficiency %.3f, plateau %.3f, turn-on %.1f GeV"
                  % (label, args.two_region_metric, n_tried, w["pt"], w["s_low"], w["P"], w["s_high"], w["P"],
                     w["rate"], w["eff"], w["plateau"], w["turnon"]))
    return out


def linear_rule(score, cpt, w):
    """Bool per candidate: L1 pT > x and score > a - b x L1 pT (the whiteboard cut)."""
    return (cpt > w["pt"]) & (score > w["a"] - w["b"] * cpt)


def linear_text(w):
    """'score > 0.80 - 0.015 x pT (0.50 at 20 GeV, 0.20 at 40 GeV)'"""
    at = ", ".join("%.2f at %g GeV" % (w["a"] - w["b"] * p, p) for p in (20, 40, 60))
    return r"score > %.2f $-$ %.4f $\times$ L1 $p_T$ (%s)" % (w["a"], w["b"], at)


def choose_linear(args, y, scores, cut_pts, ev_inv, n_events, eff_in, cut_labels, wps=None):
    """Per model, the best linear ID cut at the --ditau_rate di-tau rate (single-tau efficiency): score > a - b x L1 pT
    and L1 pT > x. For every a (0 to 2, steps --linear_a_step) and b (0 to --linear_max_slope, steps --linear_b_step),
    x = the L1 pT cut that gives the rate; combinations needing x > --linear_max_pt (or reaching less than the rate
    without any pT cut) are skipped. Best = highest --linear_metric. The single-cut working points with
    x <= --linear_max_pt are candidates too (b = 0)."""
    k_allowed = int(np.floor(args.ditau_rate * n_events / MINBIAS_RATE_KHZ))
    a_grid = np.round(np.arange(0, 2 + 1e-9, args.linear_a_step), 4)
    b_grid = np.round(np.arange(0, args.linear_max_slope + 1e-9, args.linear_b_step), 5)
    high, mid, c = eff_in["gen_pt"] > args.plateau_gen_pt, turnon_region_mask(args, eff_in), eff_in["cand"]
    out = []
    for m, (score, cpt, label) in enumerate(zip(scores, cut_pts, cut_labels)):
        idx, start = presorted_bkg(y, cpt, ev_inv)
        best, n_tried = None, 0
        for w0 in [dict(a=w1["score"], b=0., pt=w1["pt"], rate=w1["rate"])
                   for w1 in (wps[m].values() if wps and wps[m] else []) if w1["pt"] <= args.linear_max_pt]:
            pass_t = np.zeros(len(eff_in["gen_pt"]), bool)
            pass_t[eff_in["tau_of"][linear_rule(score[c], cpt[c], w0)]] = True
            w0.update(eff=pass_t.mean(), plateau=pass_t[high].mean() if high.any() else 0.,
                      turnon_eff=pass_t[mid].mean() if mid.any() else 0., turnon=turnon_point(args, eff_in["gen_pt"], pass_t))
            best, n_tried = pick_best(args.linear_metric, best, w0), n_tried + 1
        for b in b_grid:
            for a in a_grid:
                sec = second_pts_presorted(cpt, idx, start, score[idx] > a - b * cpt[idx])
                if len(sec) <= k_allowed:                 # below the rate even without a pT cut
                    continue
                x = sec[::-1][k_allowed]
                if x > args.linear_max_pt:
                    continue
                w = dict(a=a, b=b, pt=x, rate=(len(sec) - np.searchsorted(sec, x, side="right")) * MINBIAS_RATE_KHZ / n_events)
                pass_t = np.zeros(len(eff_in["gen_pt"]), bool)
                pass_t[eff_in["tau_of"][linear_rule(score[c], cpt[c], w)]] = True
                w.update(eff=pass_t.mean(), plateau=pass_t[high].mean() if high.any() else 0.,
                         turnon_eff=pass_t[mid].mean() if mid.any() else 0., turnon=turnon_point(args, eff_in["gen_pt"], pass_t))
                best, n_tried = pick_best(args.linear_metric, best, w), n_tried + 1
        out.append(best[1] if best else None)
        if best:
            w = best[1]
            print("%s working point [linear, best %s of %i]: L1 pT > %.1f GeV, %s -> di-tau %.1f kHz, efficiency %.3f, "
                  "plateau %.3f, turn-on %.1f GeV" % (label, args.linear_metric, n_tried, w["pt"], linear_text(w).replace("$", "")
                  .replace("\\times", "x").replace("\\", ""), w["rate"], w["eff"], w["plateau"], w["turnon"]))
        else:
            print("%s: no linear cut reaches %g kHz with L1 pT cut <= %g GeV" % (label, args.ditau_rate, args.linear_max_pt))
    return out


def pick_best(metric, best, w):
    """Keep the better of best (key, w) and w by metric (overall / plateau / turnon; ties: higher overall)."""
    key = {"overall": (w["eff"],), "plateau": (w["plateau"], w["eff"]), "turnon": (-w["turnon"], w["eff"])}[metric]
    return (key, w) if best is None or key > best[0] else best


def plot_efficiency_working_points(args, eff_in, wps, two_region, scores, cut_pts, cut_labels, linear=None):
    """Single-tau efficiency, one row per way of choosing the cuts (all at the --ditau_rate di-tau rate):
    highest efficiency, lowest turn-on, highest plateau, pT-dependent score cut. Left: vs gen pT; right: vs gen eta
    (gen pT > --eff_gen_pt). The No NN curve in every panel."""
    gpt, geta = eff_in["gen_pt"], eff_in["gen_eta"]
    pt_bins, eta_bins = efficiency_bins(eff_in)
    plateau = gpt > args.eff_gen_pt
    c = eff_in["cand"]
    rows = [("max_eff", "Highest efficiency (all taus)"),
            ("turnon", r"Lowest turn-on (%g%% of its own plateau)" % (100 * args.turnon_frac)),
            ("plateau", r"Highest plateau (efficiency for $p_T^{gen} > %g$ GeV)" % args.plateau_gen_pt),
            ("turnon_eff", r"Highest turn-on efficiency (efficiency for %g < $p_T^{gen}$ < %g GeV)" % tuple(args.turnon_region)),
            ("two_region", r"$p_T$-dependent score cut (best %s)" % {"overall": "overall efficiency",
                                                                      "plateau": "plateau", "turnon": "turn-on"}[args.two_region_metric])]
    if linear is not None:
        rows.append(("linear", r"Linear ID cut: score > a $-$ b$\times p_T$, L1 $p_T$ > x $\leq$ %g GeV (best %s)"
                     % (args.linear_max_pt, {"overall": "overall efficiency", "plateau": "plateau", "turnon": "turn-on"}[args.linear_metric])))
    fig, grid_axes = panels(4 * len(rows), ncols=4)          # per row: vs gen pT, vs eta, vs reco pT, legend
    axes = [ax for j, ax in enumerate(grid_axes) if j % 4 != 3]
    thin = max(0.8, 0.5 * LINE_WIDTH)
    no_nn = np.zeros(len(gpt), bool)
    no_nn[eff_in["tau_of"]] = True
    for row, (kind, name) in enumerate(rows):
        for i, (score, cpt, label) in enumerate(zip(scores, cut_pts, cut_labels)):
            w = two_region[i] if kind == "two_region" else linear[i] if kind == "linear" else wps[i].get(kind)
            if w is None:
                continue
            passed = np.zeros(len(gpt), bool)
            effs = r"efficiency: all %.2f | %g-%g GeV %.2f | > %g GeV %.2f" % (
                w["eff"], args.turnon_region[0], args.turnon_region[1], w["turnon_eff"], args.plateau_gen_pt, w["plateau"])
            if kind == "linear":
                passed[eff_in["tau_of"][linear_rule(score[c], cpt[c], w)]] = True
                legend = "%s\n" % label + r"  L1 $p_T$ > %.1f GeV, and" % w["pt"] + "\n  " + linear_text(w) + "\n  " + effs
            elif kind == "two_region":
                passed[eff_in["tau_of"][two_region_rule(score[c], cpt[c], w)]] = True
                legend = "%s\n" % label + \
                    r"  L1 $p_T$ > %.1f GeV, and" % w["pt"] + "\n" + \
                    r"  score > %.2f  if L1 $p_T$ < %g GeV" % (w["s_low"], w["P"]) + "\n" + \
                    r"  score > %.2f  if L1 $p_T$ $\geq$ %g GeV" % (w["s_high"], w["P"]) + "\n  " + effs
            else:
                passed = taus_passing(eff_in, score, cpt, w["score"], w["pt"])
                legend = "%s\n" % label + r"  score > %.2f, L1 $p_T$ > %.1f GeV" % (w["score"], w["pt"]) + "\n  " + effs
            style = line_style(i, labels_raw(label), thin)
            mk = dict(marker=marker(i, labels_raw(label)), markersize=4, capsize=0, elinewidth=thin)
            for col, (k, n, b) in enumerate(single_hists(args, eff_in, passed, tau_reco_pt(eff_in, cpt))):
                e, el, eh = clopper_pearson(k, n)
                axes[3 * row + col].errorbar(0.5 * (b[1:] + b[:-1]), e, yerr=[el, eh], label=legend if col == 0 else None, **style, **mk)
        for col, (k, n, b) in enumerate(single_hists(args, eff_in, no_nn, tau_reco_pt(eff_in, cut_pts[0]))):
            e, el, eh = clopper_pearson(k, n)
            axes[3 * row + col].errorbar(0.5 * (b[1:] + b[:-1]), e, yerr=[el, eh], label=NO_NN_LABEL if col == 0 else None,
                                         **NO_NN_STYLE, markersize=4, capsize=0)
        axes[3 * row].set_title(name, fontsize=12, loc="left")
        axes[3 * row + 1].set_title(r"$p_T^{gen} > %g$ GeV" % args.eff_gen_pt, fontsize=12)
        axes[3 * row + 2].set_title(RECO_TITLE, fontsize=11)
        lax = grid_axes[4 * row + 3]
        lax.axis("off")
        lax.legend(*axes[3 * row].get_legend_handles_labels(), loc="center left", fontsize=9, frameon=False)
    style_eff_axes(axes, eff_in, SINGLE_XLABELS)
    fig.suptitle(r"Single $\tau_h$ efficiency, every model at a di-$\tau_h$ rate of %g kHz" % args.ditau_rate, fontsize=14)
    save(fig, args.plot_dir, "efficiency_working_points.png")


def pair_lines(args, y, scores, cut_pts, ev_inv, n_events, combine):
    """--ditau_rate di-tau lines for a cut on the PAIR of candidates: combine = 'sum' (score1 + score2 > S) or 'min'
    (both scores > S), both candidates with L1 pT > x. A MinBias event fires if any pair passes. Per model: rows
    (S, x, rate), S in steps of 0.02 (sum, 0-2) or 0.01 (min, 0-1)."""
    k_allowed = int(np.floor(args.ditau_rate * n_events / MINBIAS_RATE_KHZ))
    grid = np.round(np.arange(0, 2 + 1e-9, 0.02), 3) if combine == "sum" else np.round(np.arange(0, 1 + 1e-9, 0.01), 3)
    lines = []
    for score, cpt in zip(scores, cut_pts):
        idx, start = presorted_bkg(y, cpt, ev_inv)        # per event, candidates by pT (highest first)
        ev = np.cumsum(start) - 1
        rank = np.arange(len(idx)) - np.flatnonzero(start)[ev]
        n_ev, n_k = ev.max() + 1, rank.max() + 1
        sc, pt = np.full((n_ev, n_k), -np.inf), np.full((n_ev, n_k), -np.inf)
        sc[ev, rank], pt[ev, rank] = score[idx], cpt[idx]
        # best pair value among the r+1 highest-pT candidates: sum (or min) of the two highest scores among them
        m1, m2, best = np.full(n_ev, -np.inf), np.full(n_ev, -np.inf), np.empty((n_ev, n_k))
        for r in range(n_k):
            m2 = np.maximum(m2, np.minimum(m1, sc[:, r]))
            m1 = np.maximum(m1, sc[:, r])
            best[:, r] = m1 + m2 if combine == "sum" else m2
        rows = []
        for S in grid:
            hit = best > S
            fires = hit.any(axis=1)
            # highest pT cut the event survives: pT of the candidate that first completes a passing pair
            x_ev = np.sort(pt[np.arange(n_ev), np.argmax(hit, axis=1)][fires])
            if len(x_ev) <= k_allowed:
                continue
            x = x_ev[::-1][k_allowed]
            rows.append((S, x, (len(x_ev) - np.searchsorted(x_ev, x, side="right")) * MINBIAS_RATE_KHZ / n_events))
        lines.append(np.array(rows).reshape(-1, 3))
    return lines


def pair_gen_lines(args, lines, eff_in, scores, cut_pts, combine):
    """The pair lines translated to gen pT: for each star (S, x), the di-tau efficiency (signal events with 2 true taus;
    each tau's best score among its candidates with L1 pT > x; the pair passes the sum / min cut) vs SUBLEADING gen pT,
    and the gen pT where it reaches --turnon_frac of its plateau. Per model: rows (S, gen pT); wps: lowest turn-on."""
    lead, sub = ditau_events(eff_in)
    out, wps = [], []
    c, tau_of = eff_in["cand"], eff_in["tau_of"]
    for line, score, cpt in zip(lines, scores, cut_pts):
        rows = []
        for S, x, rate in line:
            best = np.full(len(eff_in["gen_pt"]), -np.inf)
            ok = cpt[c] > x
            np.maximum.at(best, tau_of[ok], score[c][ok])
            val = best[lead] + best[sub] if combine == "sum" else np.minimum(best[lead], best[sub])
            t = turnon_point(args, eff_in["gen_pt"][sub], val > S) if len(sub) else np.inf
            rows.append((S, t, x, rate))
        rows = np.array(rows).reshape(-1, 4)
        good = rows[np.isfinite(rows[:, 1])]
        out.append(good[:, :2])
        wps.append(dict(score=good[np.argmin(good[:, 1]), 0], turnon=good[:, 1].min(), pt=good[np.argmin(good[:, 1]), 2])
                   if len(good) else None)
    return out, wps


def plot_pair_maps(args, y, scores, cut_pts, ev_inv, n_events, eff_in, cut_labels):
    """ditau_map_{sum,min}_{reco,gen}.png: the --ditau_rate di-tau line of every model for a cut on the SUM of the two
    candidates' NN scores, or on their MIN (both above), vs the lower corrected L1 pT (reco) or the equivalent
    subleading gen pT (gen: where the di-tau efficiency reaches --turnon_frac of its plateau). Square = each model's
    lowest di-tau turn-on."""
    for combine, xlabel, xmax, step in [("sum", "Sum of the two NN scores", 2., 0.1), ("min", "Min of the two NN scores", 1., 0.05)]:
        lines = pair_lines(args, y, scores, cut_pts, ev_inv, n_events, combine)
        glines, wps = pair_gen_lines(args, lines, eff_in, scores, cut_pts, combine) if eff_in else ([None] * len(lines), [None] * len(lines))
        for version, ylab in [("reco", r"Lower L1 $p_T$ of the pair (corrected) [GeV]"),
                              ("gen", r"Equivalent subleading $p_T^{gen}$ threshold [GeV]")]:
            if version == "gen" and not eff_in:
                continue
            fig, ax = plt.subplots(figsize=(PANEL[0] * 1.2, PANEL[1] * 1.1), layout="constrained")
            for i, label in enumerate(cut_labels):
                pts = lines[i][:, :2] if version == "reco" else glines[i]
                if pts is None or not len(pts):
                    continue
                st = pts[np.isclose(np.round(pts[:, 0] / step) * step, pts[:, 0], atol=1e-6)]
                style = line_style(i, labels_raw(label), width=max(0.8, 0.4 * LINE_WIDTH))
                ax.plot(pts[:, 0], pts[:, 1], **style)                                 # the full line
                ax.plot(st[:, 0], st[:, 1], marker=marker(i, labels_raw(label)), markersize=8, label=label,
                        color=style["color"], linestyle="none")                         # stars at round values
                w = wps[i]
                if w is not None:
                    yv = w["turnon"] if version == "gen" else w["pt"]
                    ax.plot(w["score"], yv, "s", markersize=13, markerfacecolor="none", markeredgecolor=style["color"], markeredgewidth=1.8)
            ax.set_xlim(0, xmax); ax.set_xlabel(xlabel); ax.set_ylabel(ylab)
            cms_label(ax)
            h, l = ax.get_legend_handles_labels()
            if any(w is not None for w in wps):
                h.append(Line2D([], [], marker="s", markerfacecolor="none", markeredgecolor="grey", linestyle="none", markersize=12))
                l.append(r"Lowest di-$\tau_h$ turn-on (%g%% of plateau)" % (100 * args.turnon_frac))
            legend_right(fig, h, l, title=r"Cuts giving a di-$\tau_h$ rate of %g kHz:" "\n" r"%s > x, both L1 $p_T$ > y"
                                          % (args.ditau_rate, xlabel.lower().replace("of the two nn scores", "of the NN scores")))
            save(fig, args.plot_dir, "ditau_map_%s_%s.png" % (combine, version))


def plot_efficiency_regions(args, eff_in, wps, scores, cut_pts, cut_labels):
    """Efficiency vs gen pT, barrel (|gen eta| < 1.5) and endcap (1.5 to the test |eta| max) separately.
    efficiency_regions.png (single tau): rows = highest-efficiency / lowest-turn-on working point.
    efficiency_regions_ditau.png (di-tau, both taus pass, no charge requirement, lowest-turn-on point): rows = both taus
    in the region / the subleading tau in the region; x = subleading gen pT. No NN curve everywhere."""
    gpt, aeta, hi = eff_in["gen_pt"], np.abs(eff_in["gen_eta"]), eff_in["hi"]
    regions = [("Barrel", aeta < BARREL_ETA, r"$|\eta^{gen}| < %g$" % BARREL_ETA),
               ("Endcap", aeta >= BARREL_ETA, r"$%g \leq |\eta^{gen}| < %g$" % (BARREL_ETA, hi))]
    if not any(r[1].any() for r in regions[1:]):
        regions = regions[:1]                             # e.g. barrel-only test range
    pt_bins, _ = efficiency_bins(eff_in)
    thin = max(0.8, 0.5 * LINE_WIDTH)
    xc = 0.5 * (pt_bins[1:] + pt_bins[:-1])
    no_nn = np.zeros(len(gpt), bool)
    no_nn[eff_in["tau_of"]] = True
    lead, sub = ditau_events(eff_in)

    def draw(fig, axes, rows, passed_of, den_sel, x_of, title, fname):
        # rows: [(row name, kind)]; passed_of(i, kind) -> per-entry pass; den_sel(row, region mask) -> entries in the
        # denominator; x_of() -> x per entry
        ncol = len(regions)
        for row, (rname, kind) in enumerate(rows):
            for col, (gname, gmask, gtext) in enumerate(regions):
                ax = axes[(ncol + 1) * row + col]
                sel = den_sel(rname, gmask)
                den = np.histogram(x_of()[sel], pt_bins)[0]
                for i, label in enumerate(cut_labels):
                    p = passed_of(i, kind)
                    if p is None:
                        continue
                    e, el, eh = clopper_pearson(np.histogram(x_of()[sel & p], pt_bins)[0], den)
                    ax.errorbar(xc, e, yerr=[el, eh], label=label if col == 0 else None,
                                **line_style(i, labels_raw(label), thin), marker=marker(i, labels_raw(label)),
                                markersize=4, capsize=0, elinewidth=thin)
                e, el, eh = clopper_pearson(np.histogram(x_of()[sel & passed_of(None, "no_nn")], pt_bins)[0], den)
                ax.errorbar(xc, e, yerr=[el, eh], label=NO_NN_LABEL if col == 0 else None, **NO_NN_STYLE, markersize=4, capsize=0)
                ax.set_title("%s (%s), %s" % (gname, gtext, rname), fontsize=11)
            lax = axes[(ncol + 1) * row + ncol]
            lax.axis("off")
            lax.legend(*axes[(ncol + 1) * row].get_legend_handles_labels(), loc="center left", fontsize=9, frameon=False)
        style_eff_axes([ax for j, ax in enumerate(axes) if j % (ncol + 1) != ncol], eff_in, [xlabel] * ncol)
        fig.suptitle(title, fontsize=14)
        save(fig, args.plot_dir, fname)

    # --- single tau ---
    single_pass = {}
    for i, (score, cpt) in enumerate(zip(scores, cut_pts)):
        for kind in ("max_eff", "turnon"):
            w = wps[i].get(kind)
            single_pass[(i, kind)] = taus_passing(eff_in, score, cpt, w["score"], w["pt"]) if w else None
    rows = [("highest-efficiency point", "max_eff"), ("lowest-turn-on point (%g%% of plateau)" % (100 * args.turnon_frac), "turnon")]
    xlabel = r"$\tau_h$ $p_T^{gen}$ [GeV]"
    fig, axes = panels((len(regions) + 1) * len(rows), ncols=len(regions) + 1)
    draw(fig, axes, rows, lambda i, k: no_nn if k == "no_nn" else single_pass[(i, k)],
         lambda rname, g: g, lambda: gpt,
         r"Single $\tau_h$ efficiency by region, every model at a di-$\tau_h$ rate of %g kHz" % args.ditau_rate,
         "efficiency_regions.png")

    # --- di-tau (both taus pass; lowest-turn-on working point; no charge requirement) ---
    if not len(sub):
        return
    ev_pass = {i: (p[lead] & p[sub]) if (p := single_pass[(i, "turnon")]) is not None else None for i in range(len(scores))}
    rows = [("both taus in the region", "both"), ("subleading tau in the region", "sub")]
    xlabel = r"Subleading $\tau_h$ $p_T^{gen}$ [GeV]"

    def den_sel(rname, g):
        return (g[lead] & g[sub]) if rname.startswith("both") else g[sub]
    fig, axes = panels((len(regions) + 1) * len(rows), ncols=len(regions) + 1)
    draw(fig, axes, rows, lambda i, k: (no_nn[lead] & no_nn[sub]) if k == "no_nn" else ev_pass[i],
         den_sel, lambda: gpt[sub],
         r"Di-$\tau_h$ efficiency by region (both taus pass), every model at its lowest-turn-on point, %g kHz" % args.ditau_rate,
         "efficiency_regions_ditau.png")


NO_NN_LABEL = "No NN (tau has an L1 candidate; no score or pT cut)"
NO_NN_STYLE = dict(color="#555555", linestyle=":", linewidth=1.5, marker="x")


def efficiency_bins(eff_in):
    hi = eff_in["hi"]
    return np.r_[np.arange(0, 60, 5), 60, 70, 80, 95, 115, 150], np.linspace(-hi, hi, int(round(2 * hi / 0.3)) + 1)


def ditau_hists(args, eff_in, lead, sub, ev_pass, reco=None):
    """Di-tau efficiency numerator/denominator: vs subleading gen pT, and vs gen eta with BOTH taus above --eff_gen_pt
    (both taus' eta filled: 2 entries per event); with reco (tau_reco_pt): also vs subleading reco pT (the lower
    corrected L1 pT of the two taus; events where both have an L1 candidate)."""
    pt_bins, eta_bins = efficiency_bins(eff_in)
    gpt, geta = eff_in["gen_pt"], eff_in["gen_eta"]
    both = (gpt[lead] > args.eff_gen_pt) & (gpt[sub] > args.eff_gen_pt)
    eta_all = np.r_[geta[lead][both], geta[sub][both]]
    eta_pass = np.r_[geta[lead][both & ev_pass], geta[sub][both & ev_pass]]
    out = [(np.histogram(gpt[sub][ev_pass], pt_bins)[0], np.histogram(gpt[sub], pt_bins)[0], pt_bins),
           (np.histogram(eta_pass, eta_bins)[0], np.histogram(eta_all, eta_bins)[0], eta_bins)]
    if reco is not None:
        both_reco = np.isfinite(reco[lead]) & np.isfinite(reco[sub])
        sub_reco = np.fmin(reco[lead], reco[sub])
        out.append((np.histogram(sub_reco[both_reco & ev_pass], pt_bins)[0], np.histogram(sub_reco[both_reco], pt_bins)[0], pt_bins))
    return out


DITAU_XLABELS = [r"Subleading $\tau_h$ $p_T^{gen}$ [GeV]", r"$\tau_h$ $\eta^{gen}$ (both taus)",
                 r"Subleading $\tau_h$ $p_T^{reco}$ (corrected L1) [GeV]"]


def ditau_eta_title(args):
    return r"Both $\tau_h$ $p_T^{gen} > %g$ GeV; $\eta$ of both taus filled (2 entries / event)" % args.eff_gen_pt


def style_eff_axes(axes, eff_in, xlabels):
    """Axes in groups of len(xlabels) columns; a column whose label contains 'eta' gets the eta range, others pT."""
    pt_bins, _ = efficiency_bins(eff_in)
    for j, ax in enumerate(axes):
        xl = xlabels[j % len(xlabels)]
        ax.axhline(1, color="black", linestyle="--", linewidth=1)
        ax.set_ylim(0, 1.1); ax.set_ylabel("Efficiency"); ax.set_xlabel(xl)
        ax.set_xlim(*((-eff_in["hi"], eff_in["hi"]) if "eta" in xl else (0, pt_bins[-1])))


SINGLE_XLABELS = [r"$\tau_h$ $p_T^{gen}$ [GeV]", r"$\tau_h$ $\eta^{gen}$", r"$\tau_h$ $p_T^{reco}$ (corrected L1) [GeV]"]
RECO_TITLE = "Taus with an L1 candidate; x = its corrected L1 pT"


def single_hists(args, eff_in, passed, reco):
    """Single-tau numerator/denominator: vs gen pT; vs gen eta (gen pT > --eff_gen_pt); vs reco pT (taus with an L1
    candidate, x = corrected L1 pT of their highest-pT candidate)."""
    pt_bins, eta_bins = efficiency_bins(eff_in)
    gpt, geta = eff_in["gen_pt"], eff_in["gen_eta"]
    plateau, has = gpt > args.eff_gen_pt, np.isfinite(reco)
    return [(np.histogram(gpt[passed], pt_bins)[0], np.histogram(gpt, pt_bins)[0], pt_bins),
            (np.histogram(geta[passed & plateau], eta_bins)[0], np.histogram(geta[plateau], eta_bins)[0], eta_bins),
            (np.histogram(reco[passed & has], pt_bins)[0], np.histogram(reco[has], pt_bins)[0], pt_bins)]


CHARGE_RULES = {"leading": "Tau charge = charge of the highest-pT charged particle in the cone (= seed charge when the seed is charged)",
                "cone": "Tau charge = sign of the summed charge of the charged particles within dR < %g of the seed"}


def plot_efficiency_ditau(args, eff_in, wps, scores, cut_pts, cut_labels, y, ev_inv, n_events, cand_q,
                          rule="leading", fname="efficiency_ditau.png", linear=None):
    """Di-tau efficiency (BOTH taus of the event pass the same cuts), each model at its lowest-turn-on 28 kHz point.
    Rows: no charge requirement; the two passing taus have opposite charges; the same charge (tau charge = charge of
    the highest-pT charged particle in its cone, see candidate_charge; a tau with charge 0 is in neither charge row).
    Same cuts in every row, so the charge rows also have lower rates (in the legend).
    Denominator: signal events with >= 2 true taus in the |eta| range."""
    lead, sub = ditau_events(eff_in)
    if not len(sub):
        print("No signal events with 2 true taus in the |eta| range -> no di-tau efficiency plot")
        return
    rows = [(None, "No charge requirement"), ("os", "Opposite charges"), ("ss", "Same charges")]
    ncol = len(DITAU_XLABELS)
    fig, axes = panels(ncol * len(rows), ncols=ncol)
    thin = max(0.8, 0.5 * LINE_WIDTH)

    def charge_ok(q, req):   # per event: the two passing taus' charges fit the row's requirement
        return True if req is None else (q[lead] * q[sub] < 0) if req == "os" else (q[lead] * q[sub] > 0)
    for i, (score, cpt, label, wp) in enumerate(zip(scores, cut_pts, cut_labels, wps)):
        if linear is not None:                   # linear ID cut working point
            w = linear[i]
            if w is None:
                continue
            ok_all = linear_rule(score, cpt, w)
            cuts = r"L1 $p_T$ > %.1f GeV, %s" % (w["pt"], linear_text(w))
        else:                                    # lowest-turn-on working point
            if "turnon" not in wp:
                continue
            w = wp["turnon"]
            ok_all = (score > w["score"]) & (cpt > w["pt"])
            cuts = r"score > %.2f, $p_T$ > %.1f GeV" % (w["score"], w["pt"])
        passed, q = taus_passing_charge(eff_in, score, cpt, None, None, cand_q, ok_all)
        r_all = ditau_rate_at(y, score, cpt, None, None, ev_inv, n_events, ok_all=ok_all)
        r_os = ditau_rate_at(y, score, cpt, None, None, ev_inv, n_events, cand_q, "os", ok_all=ok_all)
        r_ss = ditau_rate_at(y, score, cpt, None, None, ev_inv, n_events, cand_q, "ss", ok_all=ok_all)
        style = line_style(i, labels_raw(label), thin)
        mk = dict(marker=marker(i, labels_raw(label)), markersize=4, capsize=0, elinewidth=thin)
        legend = r"%s: %s (rate %.1f kHz; opposite charge %.1f; same charge %.1f)" % (label, cuts, r_all, r_os, r_ss)
        reco = tau_reco_pt(eff_in, cpt)
        for row, (req, _) in enumerate(rows):
            ev_pass = passed[lead] & passed[sub] & charge_ok(q, req)
            for col, (k, n, b) in enumerate(ditau_hists(args, eff_in, lead, sub, ev_pass, reco)):
                e, el, eh = clopper_pearson(k, n)
                axes[ncol * row + col].errorbar(0.5 * (b[1:] + b[:-1]), e, yerr=[el, eh],
                                                label=legend if (row, col) == (0, 0) else None, **style, **mk)
    passed, q = taus_passing_charge(eff_in, scores[0], cut_pts[0], -np.inf, -np.inf, cand_q)   # No NN
    reco = tau_reco_pt(eff_in, cut_pts[0])
    for row, (req, _) in enumerate(rows):
        ev_pass = passed[lead] & passed[sub] & charge_ok(q, req)
        for col, (k, n, b) in enumerate(ditau_hists(args, eff_in, lead, sub, ev_pass, reco)):
            e, el, eh = clopper_pearson(k, n)
            axes[ncol * row + col].errorbar(0.5 * (b[1:] + b[:-1]), e, yerr=[el, eh], label=NO_NN_LABEL if (row, col) == (0, 0) else None,
                                         **NO_NN_STYLE, markersize=4, capsize=0)
    style_eff_axes(axes, eff_in, DITAU_XLABELS)
    for row, (_, name) in enumerate(rows):
        axes[ncol * row].set_title(r"Di-$\tau_h$, %s" % name.lower(), fontsize=12)
        axes[ncol * row + 1].set_title("%s\n%s" % (name, ditau_eta_title(args)), fontsize=10)
        axes[ncol * row + 2].set_title("%s\nEvents where both taus have an L1 candidate" % name, fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    charge_text = CHARGE_RULES[rule] % args.charge_cone if rule == "cone" else CHARGE_RULES[rule]
    wp_text = (r"its best linear ID cut (L1 $p_T$ cut $\leq$ %g GeV)" % args.linear_max_pt) if linear is not None else \
        ("its lowest-turn-on point (%g%% of plateau)" % (100 * args.turnon_frac))
    legend_right(fig, h, l, title=r"Both $\tau_h$ pass; each model at %s, di-$\tau_h$ rate %g kHz" % (wp_text, args.ditau_rate)
                                  + "\n" + charge_text)
    save(fig, args.plot_dir, fname)


def plot_efficiency_no_nn(args, eff_in):
    """Efficiency with NO NN cuts (the tau has an L1 candidate in the training pT / eta selection), single tau and
    di-tau (both taus have one): vs gen pT (di-tau: subleading) and vs gen eta (gen pT > --eff_gen_pt; di-tau: both)."""
    gpt, geta = eff_in["gen_pt"], eff_in["gen_eta"]
    pt_bins, eta_bins = efficiency_bins(eff_in)
    passed = np.zeros(len(gpt), bool)
    passed[eff_in["tau_of"]] = True
    lead, sub = ditau_events(eff_in)
    fig, axes = panels(2)
    plateau = gpt > args.eff_gen_pt
    single = [(np.histogram(gpt[passed], pt_bins)[0], np.histogram(gpt, pt_bins)[0], pt_bins),
              (np.histogram(geta[passed & plateau], eta_bins)[0], np.histogram(geta[plateau], eta_bins)[0], eta_bins)]
    curves = [(r"Single $\tau_h$ (x: its $p_T^{gen}$ / $\eta^{gen}$)", single, dict(color=COLORS[0], marker="o"))]
    if len(sub):
        curves.append((r"Di-$\tau_h$, both have a candidate (x: subleading $p_T^{gen}$ / $\eta^{gen}$ of both taus)",
                       ditau_hists(args, eff_in, lead, sub, passed[lead] & passed[sub]), dict(color=COLORS[2], marker="s")))
    for name, hists, st in curves:
        for ax, (k, n, b) in zip(axes, hists):
            e, el, eh = clopper_pearson(k, n)
            ax.errorbar(0.5 * (b[1:] + b[:-1]), e, yerr=[el, eh], label=name if ax is axes[0] else None,
                        linewidth=LINE_WIDTH, markersize=4, capsize=0, **st)
    style_eff_axes(axes, eff_in, [r"$\tau_h$ $p_T^{gen}$ [GeV]", r"$\tau_h$ $\eta^{gen}$"])
    axes[1].set_title(r"$p_T^{gen} > %g$ GeV (di-$\tau_h$: both taus; $\eta$ of both filled)" % args.eff_gen_pt, fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    legend_right(fig, h, l, title="No NN: no score cut, no pT cut (L1 candidate in the training selection)")
    save(fig, args.plot_dir, "efficiency_no_nn.png")


if __name__ == "__main__":
    main(parse_args())
