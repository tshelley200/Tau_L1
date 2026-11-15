"""Comparison plots on the test split. One PNG per kind of plot; regions (all / barrel / endcap) side by side:
  roc.png              ROC curves
  rate_vs_eff.png      single-tau rate vs efficiency; one row per pT cut (training cut, --rate_pt_cuts)
  pt_response.png      pT / gen pT (raw L1, each NN, deployed NN)
  pt_distribution.png  gen pT (grey) and each NN's corrected pT
  rate_maps.png        di-tau rate vs (min NN score, min pT), one map per model; stars = --ditau_rate (28 kHz)
  rate_map_stars.png   the 28 kHz stars of all models on one plot
  efficiency_max_eff.png  efficiency vs gen pT and vs gen eta, each model at its highest-efficiency 28 kHz point
  efficiency_turnon.png   the same at each model's lowest-turn-on 28 kHz point
pT cuts use the NN-corrected pT for models with a pT output (raw L1 pT otherwise; deployed NN: its 'ptcorr')."""
import os
import re
import argparse
from scipy.stats import beta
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
    # turn-on working point: lowest gen pT where the efficiency reaches turnon_frac x plateau (gen pT > plateau_gen_pt)
    p.add_argument("--turnon_frac", type=float, default=0.95)
    p.add_argument("--plateau_gen_pt", type=float, default=80.)
    # efficiency vs eta: only true taus with gen pT above this (GeV)
    p.add_argument("--eff_gen_pt", type=float, default=60.)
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
    for k in SETTINGS:
        if getattr(args, k) is not None:
            test_cfg[k] = getattr(args, k)
    for m, c in zip(args.models, cfgs):
        for k in SPLIT_SETTINGS:
            if c.get(k) != test_cfg.get(k):
                print("WARNING: %s was trained with %s = %s (test uses %s); its test set may overlap its training set" % (m, k, c[k], test_cfg[k]))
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
    if eff_in:
        plot_efficiency(args, eff_in, wps, scores, cut_pts, cut_labels)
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
    return dict(gen_pt=gen["gen_pt"], gen_eta=gen["gen_eta"], cand=cand[ok], tau_of=tau_of[ok], hi=hi)


def taus_passing(eff_in, score, cpt, s, x):
    """Boolean per true tau: has a candidate with score > s and pT > x."""
    c = eff_in["cand"]
    passed = np.zeros(len(eff_in["gen_pt"]), bool)
    passed[eff_in["tau_of"][(score[c] > s) & (cpt[c] > x)]] = True
    return passed


def turnon_point(args, gen_pt, passed):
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
    """Two working points per model, both on its 28 kHz line:
      max_eff: the point where the most true taus pass;
      turnon:  the point whose efficiency-vs-gen-pT reaches 95% of its plateau at the lowest gen pT."""
    wps = []
    for score, cpt, line, label in zip(scores, cut_pts, lines, cut_labels):
        best = {}
        for s, x, rate in line:
            passed = taus_passing(eff_in, score, cpt, s, x)
            eff, ton = passed.mean(), turnon_point(args, eff_in["gen_pt"], passed)
            if "max_eff" not in best or eff > best["max_eff"]["eff"]:
                best["max_eff"] = dict(score=s, pt=x, rate=rate, eff=eff, turnon=ton)
            if "turnon" not in best or (ton, -eff) < (best["turnon"]["turnon"], -best["turnon"]["eff"]):
                best["turnon"] = dict(score=s, pt=x, rate=rate, eff=eff, turnon=ton)
        wps.append(best)
        for kind, w in best.items():
            print("%s working point [%s]: score > %.2f, pT > %.1f GeV -> di-tau %.1f kHz, efficiency %.3f, "
                  "%g%% turn-on at %.1f GeV" % (label, kind, w["score"], w["pt"], w["rate"], w["eff"], 100 * args.turnon_frac, w["turnon"]))
    return wps


WP_MARKERS = {"max_eff": dict(marker="o", label="highest efficiency"), "turnon": dict(marker="s", label="lowest turn-on")}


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
        for kind, w in (wps[i] if wps else {}).items():
            ax.plot(w["score"], w["pt"], WP_MARKERS[kind]["marker"], markersize=14, markerfacecolor="none",
                    markeredgecolor="black", markeredgewidth=2)
        ax.set_xlim(0, 1); ax.set_ylim(pt_grid[0], args.map_pt_max)
        ax.set_xlabel("Min NN score"); ax.set_ylabel(r"Min $p_T$ [GeV]")
        ax.set_title(label)
    fig.colorbar(mesh, ax=list(axes), label=r"Di-$\tau_h$ rate [kHz]", pad=0.02)
    handles = [Line2D([], [], marker="*", color="firebrick", linestyle="none", markersize=11)]
    names = [r"%g kHz" % args.ditau_rate]
    if wps:
        for kind in ["max_eff", "turnon"]:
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
        for kind, w in (wps[i] if wps else {}).items():
            ax.plot(w["score"], w["pt"], WP_MARKERS[kind]["marker"], markersize=13, markerfacecolor="none",
                    markeredgecolor=style["color"], markeredgewidth=1.8)
    ax.set_xlim(0, 1); ax.set_ylim(pt_grid[0], args.map_pt_max)
    ax.set_xlabel("Min NN score"); ax.set_ylabel(r"Min $p_T$ [GeV]")
    cms_label(ax)
    h, l = ax.get_legend_handles_labels()
    if wps:
        for kind in ["max_eff", "turnon"]:
            h.append(Line2D([], [], marker=WP_MARKERS[kind]["marker"], markerfacecolor="none", markeredgecolor="grey",
                            linestyle="none", markersize=12))
            l.append("Working point: " + WP_MARKERS[kind]["label"])
    legend_right(fig, h, l, title=r"Cuts giving a di-$\tau_h$ rate of %g kHz" % args.ditau_rate)
    save(fig, args.plot_dir, "rate_map_stars.png")


def labels_raw(label):
    return label[:-len(" (raw pT)")] if label.endswith(" (raw pT)") else label


def plot_efficiency(args, eff_in, wps, scores, cut_pts, cut_labels):
    """For each kind of working point, one figure: efficiency vs gen pT, and vs gen eta (gen pT > --eff_gen_pt).
    Each model at ITS OWN working point (both give the same di-tau rate, so the comparison is fair).
    Denominator: every true tau of the test signal events in the |eta| range (also those without an L1 candidate)."""
    hi = eff_in["hi"]
    gpt, geta = eff_in["gen_pt"], eff_in["gen_eta"]
    pt_bins = np.r_[np.arange(0, 60, 5), 60, 70, 80, 95, 115, 150]
    eta_bins = np.linspace(-hi, hi, int(round(2 * hi / 0.3)) + 1)
    plateau = gpt > args.eff_gen_pt
    den_pt, den_eta = np.histogram(gpt, pt_bins)[0], np.histogram(geta[plateau], eta_bins)[0]
    thin = max(0.8, 0.5 * LINE_WIDTH)
    files = {"max_eff": "efficiency_max_eff.png", "turnon": "efficiency_turnon.png"}
    titles = {"max_eff": r"Each model at its highest-efficiency point with a di-$\tau_h$ rate of %g kHz" % args.ditau_rate,
              "turnon": r"Each model at its lowest-turn-on point (%g%% of plateau) with a di-$\tau_h$ rate of %g kHz"
                        % (100 * args.turnon_frac, args.ditau_rate)}
    for kind in ["max_eff", "turnon"]:
        fig, axes = panels(2)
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
            e, el, eh = clopper_pearson(np.histogram(gpt[passed], pt_bins)[0], den_pt)
            axes[0].errorbar(0.5 * (pt_bins[1:] + pt_bins[:-1]), e, yerr=[el, eh], label=legend, **style, **mk)
            e, el, eh = clopper_pearson(np.histogram(geta[passed & plateau], eta_bins)[0], den_eta)
            axes[1].errorbar(0.5 * (eta_bins[1:] + eta_bins[:-1]), e, yerr=[el, eh], **style, **mk)
        for ax, xl in zip(axes, [r"$\tau_h$ $p_T^{gen}$ [GeV]", r"$\tau_h$ $\eta^{gen}$"]):
            ax.axhline(1, color="black", linestyle="--", linewidth=1)
            ax.set_ylim(0, 1.1); ax.set_xlabel(xl); ax.set_ylabel("Efficiency")
        axes[0].set_xlim(0, pt_bins[-1]); axes[1].set_xlim(-hi, hi)
        axes[1].set_title(r"$p_T^{gen} > %g$ GeV" % args.eff_gen_pt, fontsize=12)
        h, l = axes[0].get_legend_handles_labels()
        legend_right(fig, h, l, title=titles[kind])
        save(fig, args.plot_dir, files[kind])


if __name__ == "__main__":
    main(parse_args())
