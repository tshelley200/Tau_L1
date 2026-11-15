import uproot
import numpy as np
import os
import re
import glob
import json
import random

import joblib
from sklearn.preprocessing import StandardScaler
import sklearn
from sklearn.metrics import roc_curve
from sklearn.metrics import auc

import tensorflow.keras as keras
import tensorflow as tf
import tensorflow_model_optimization as tfmot
from tensorflow.keras.layers import *
from tensorflow.keras.models import Model, load_model

from keras import optimizers
from qkeras.quantizers import quantized_bits, quantized_relu
from qkeras.qlayers import QDense, QActivation
from qkeras import QConv1D, QConv2D
from qkeras.utils import load_qmodel

import hist
from hist import Hist

import matplotlib.pyplot as plt
import matplotlib.colors as colors
from matplotlib.pyplot import cm
import mplhep as hep
plt.style.use(hep.style.ROOT)
import matplotlib as mpl


import matplotlib.pylab as pylab
params = {'legend.fontsize': 'medium',
        'axes.labelsize': 'x-large',
        'axes.titlesize':'x-large',
        'xtick.labelsize':'medium',
        'ytick.labelsize':'medium'}
pylab.rcParams.update(params)
mpl.rcParams['lines.linewidth'] = 5


# ==================== CONSTANTS ====================
TREE        = "ntuplePupSingle/tree"  # one row per L1 tau candidate (+ rows for unmatched gen taus, which the pT cut removes)
EVT_TREE    = "ntuple/tree"           # one row per gen object; contains EVERY processed event (used for the trigger rate)
N_PARTS     = 10                      # particles per tau candidate
N_BASE      = 8                       # m_inputs features per particle
BARREL_ETA  = 1.5                     # |eta| < 1.5 = barrel (only used for the e/gamma region flag and the per-region plots)
TAU_ETA_MAX = 2.5                     # tracker acceptance (the training default eta_max is 3.0)
MINBIAS_RATE_KHZ = 32e+3              # rate of filled bunch crossings (kHz), used to turn a fraction into a rate
CONE_DR     = 0.4                     # particles are within dR < 0.4 of the seed -> jet image spans -0.4..0.4

DATA_DIR = "/n/holystore01/LABS/iaifi_lab/Users/tshelley2002/L1NNTau"
DEFAULT_DIRS = {
    # signal: several folders, pooled into one sample (every .root file of every folder)
    "sig": [DATA_DIR + "/VBFHToTauTau_PU200", DATA_DIR + "/VBFHToTauTau_ext_PU200",
            DATA_DIR + "/GluGluHToTauTau_PU200", DATA_DIR + "/GluGluHHTo2B2Tau_PU200"],
    "bkg": DATA_DIR + "/MinBias_PU200",
    "qcd": DATA_DIR + "/QCD_Pt15To3000_PU200",
}
SAMPLE_NAMES = {"sig": "Signal", "bkg": "MinBias", "qcd": "QCD"}
SAMPLE_OFFSET = {"sig": 0, "bkg": 100000, "qcd": 200000}   # file numbers in the event key, so samples never share an event

# --- per-particle inputs (see the ntuple README) ---
# m_inputs[80] = 10 x 8: exactly what the firmware NN receives
feat_names = ["Cand_pt", "Cand_dEta", "Cand_dPhi", "IsPhoton", "IsElectron", "IsMuon", "IsNeutralHad", "IsChargedHad"]
# extra_inputs[10][6]: fields that reach Layer 2 (already in the PUPPI word)
extra_feat_names = ["z0", "dxy", "track_quality", "puppi_weight", "egamma_id", "charge"]
EXTRA_QUALITY, EXTRA_EGID = 2, 4          # bit-flag fields
N_QUALITY_BITS, N_EGID_BITS = 3, 6
# unassigned_inputs[10][12]: Layer-1-only candidate features
unassigned_feat_names = ["track_x", "track_y", "trk_mva1", "trk_mva2", "trk_mva3", "calo_eta", "calo_phi",
                         "chi2", "n_stubs", "n_par", "cluster_hoe", "cluster_pt"]
UNASSIGNED_PT_IDX = 11                    # cluster pT -> divided by the tau pT when pt_norm is on

# --- firmware number formats (correlator-common taus/nn + CMSSW DataFormats/L1TParticleFlow/datatypes.h) ---
FW_INPUT_STEP, FW_INPUT_MIN, FW_INPUT_MAX = 1/64, -512., 512. - 1/64      # input_t  = ap_fixed<16,10>
FW_RESULT_STEP, FW_RESULT_MIN, FW_RESULT_MAX = 1/1024, -32., 32. - 1/1024  # result_t = ap_fixed<16,6> (ID score and pT correction)
FW_PT_STEP, FW_PT_MAX = 0.25, 4095.75                                      # tau_pt_t = ap_ufixed<14,12>
Z0_LSB, DXYSQRT_LSB, PUPPIW_LSB = 0.05, 1/64, 1/256                        # z0 [cm], sqrt(|d0|) [sqrt(cm)], PUPPI weight

# --- models ---
ALL_MODELS      = ["plain_dense_network", "plain_dense_network_firmware", "deepset",
                   "cnn_jet", "cnn_features", "deepset_cnn_jet", "deepset_cnn_features"]
FIRMWARE_MODEL  = "plain_dense_network_firmware"
DEEPSET_MODELS  = ["deepset", "deepset_cnn_jet", "deepset_cnn_features"]   # use the (masked) particle average
FLAT_MODELS     = ["plain_dense_network", FIRMWARE_MODEL]                  # take a flattened (10*F,) input
# deployed-model training recipe (merged_training/training.ipynb + HLS_IP/convert.py: quantized_merged_pruned_gamma30.h5)
FIRMWARE_RECIPE = {"gamma": 0.3, "prune_sparsity": 0.6, "batch_size": 256, "epochs": 20}


# ==================== SMALL HELPERS ====================
def parse_index_list(text, n_max=None, what="index"):
    """'[0-3,5,8-9]' -> [0, 1, 2, 3, 5, 8, 9] (ranges inclusive, brackets/spaces optional). 'all' -> range(n_max).
    Indices >= n_max are dropped with a warning."""
    if text is None or str(text).strip().lower() in ("", "all"):
        return list(range(n_max)) if n_max is not None else []
    if str(text).strip().lower() in ("none", "[]"):
        return []
    out = set()
    for part in str(text).strip().strip("'\"").strip("[]").split(","):
        part = part.strip()
        if not part:
            continue
        m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", part)
        if m:
            lo, hi = int(m.group(1)), int(m.group(2))
            if lo > hi:
                raise ValueError("Bad range '%s' in %s list %s" % (part, what, text))
            out.update(range(lo, hi + 1))
        elif part.isdigit():
            out.add(int(part))
        else:
            raise ValueError("Can't read '%s' in %s list %s (use e.g. [0-3,5])" % (part, what, text))
    out = sorted(out)
    if n_max is not None and out and out[-1] >= n_max:
        bad = [i for i in out if i >= n_max]
        print("WARNING: %s list %s asks for %i number(s) beyond the last one (%i): %s -> ignored"
              % (what, text, len(bad), n_max - 1, bad[:10] if len(bad) <= 10 else str(bad[:10])[:-1] + ", ...]"))
        out = [i for i in out if i < n_max]
    return out


def natural_key(path):
    """Sort file names like a human: ..._1-2_... before ..._1-10_..."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", os.path.basename(path))]


def list_files(directory):
    """All .root files directly in a folder (not sub-folders), in natural order. Index 0 = first file."""
    files = sorted(glob.glob(os.path.join(directory, "*.root")), key=natural_key)
    if not files:
        raise FileNotFoundError("No .root files in %s" % directory)
    return files


def parse_count(value, what="events"):
    """Number of events to use: 'all' / None -> None (= every event), else a positive integer."""
    if value is None or str(value).strip().lower() in ("", "all", "none", "null"):
        return None
    try:
        n = int(float(str(value).strip()))
    except ValueError:
        raise ValueError("%s must be 'all' or a number of events, not %r" % (what, value))
    if n <= 0:
        raise ValueError("%s must be > 0 (or 'all')" % what)
    return n


def normalize_data_cfg(cfg):
    """Fill in the data options of configs written by older code (one signal folder, file-number lists):
    sig_dirs = [sig_dir], all events. With one folder and all events the train/val/test split is the same as before."""
    cfg = dict(cfg)
    if "sig_dirs" not in cfg:
        cfg["sig_dirs"] = [cfg["sig_dir"]] if "sig_dir" in cfg else DEFAULT_DIRS["sig"]
        for s in ["sig", "bkg", "qcd"]:
            if str(cfg.get(s + "_files", "all")).strip().lower() != "all":
                print("WARNING: this config picked %s files %s; file lists are no longer supported -> using all files"
                      % (SAMPLE_NAMES[s], cfg[s + "_files"]))
    if isinstance(cfg["sig_dirs"], str):
        cfg["sig_dirs"] = [cfg["sig_dirs"]]
    for s in ["sig", "bkg", "qcd"]:
        cfg.setdefault("n_%s_events" % s, "all")
    cfg.setdefault("data_seed", None)
    return cfg


def sample_dirs(cfg, sample):
    """Folders of one sample: the signal list, or the one MinBias / QCD folder."""
    return list(cfg["sig_dirs"]) if sample == "sig" else [cfg[sample + "_dir"]]


def resolve_files(cfg, samples=("sig", "bkg", "qcd"), verbose=True):
    """{sample: every .root file of its folder(s)}, folder by folder in natural order."""
    cfg = normalize_data_cfg(cfg)
    out = {}
    for s in samples:
        out[s] = []
        for d in sample_dirs(cfg, s):
            files = list_files(d)
            out[s] += files
            if verbose:
                print("%s: %i files in %s" % (SAMPLE_NAMES[s], len(files), d))
    return out


def fw_round(x, step, lo, hi):
    """Round to a fixed-point grid and clip to its range (like the firmware's ap_fixed types)."""
    return np.clip(np.round(x / step) * step, lo, hi).astype(np.float32)


def fw_outputs(id_score, pt_factor, reco_pt):
    """Firmware output precision: ID score and pT correction as result_t = ap_fixed<16,6>; the correction is
    clamped at >= 0 (tau_nn.cpp: negative -> 0); corrected pT is tau_pt_t (0.25 GeV steps, truncated)."""
    id_q = fw_round(id_score, FW_RESULT_STEP, FW_RESULT_MIN, FW_RESULT_MAX)
    if pt_factor is None:
        return id_q, None, None
    pt_q = np.maximum(fw_round(pt_factor, FW_RESULT_STEP, FW_RESULT_MIN, FW_RESULT_MAX), 0.)
    corr = np.clip(np.floor(reco_pt * pt_q / FW_PT_STEP) * FW_PT_STEP, 0., FW_PT_MAX)
    return id_q, pt_q, corr


# ==================== DATA LOADING ====================
def load_files(files, file_offset=0):
    """Read the training tree from a list of files -> dict of per-row arrays (no cuts)."""
    cols = {k: [] for k in ["X", "extra", "unassigned", "pt", "ptcorr", "cmssw_score", "eta", "gen_pt", "gen_eta", "gendr",
                            "event_id"]}
    for i, path in enumerate(files):
        tree = uproot.open(path)[TREE]
        keys = set(tree.keys())
        need = ["m_inputs", "extra_inputs", "unassigned_inputs"]
        if any(k not in keys for k in need):
            raise ValueError("%s doesn't have the new branch layout (m_inputs, extra_inputs[10][6], unassigned_inputs[10][12])" % path)
        a = tree.arrays(["run", "lumi", "event", "pt", "eta", "genpt1", "gendr1"] + need +
                        [b for b in ["ptcorr", "chargedIso", "geneta1"] if b in keys], library="np")
        n = len(a["pt"])
        cols["X"].append(a["m_inputs"].reshape(n, N_PARTS, N_BASE).astype(np.float32))
        cols["extra"].append(a["extra_inputs"].reshape(n, N_PARTS, len(extra_feat_names)).astype(np.float32))
        cols["unassigned"].append(a["unassigned_inputs"].reshape(n, N_PARTS, len(unassigned_feat_names)).astype(np.float32))
        cols["pt"].append(a["pt"].astype(np.float32))                      # raw core pT (no NN correction)
        cols["ptcorr"].append(a["ptcorr"].astype(np.float32) if "ptcorr" in a else np.full(n, np.nan, np.float32))
        cols["cmssw_score"].append(a["chargedIso"].astype(np.float32) if "chargedIso" in a else np.full(n, np.nan, np.float32))
        cols["eta"].append(a["eta"].astype(np.float32))
        cols["gen_pt"].append(a["genpt1"].astype(np.float32))
        cols["gen_eta"].append(a["geneta1"].astype(np.float32) if "geneta1" in a else np.full(n, np.nan, np.float32))
        cols["gendr"].append(a["gendr1"].astype(np.float32))
        # event key = (file, run, lumi, event): unique even if two files reuse event numbers
        cols["event_id"].append(np.stack([np.full(n, file_offset + i), a["run"], a["lumi"], a["event"]], axis=1).astype(np.uint64))
    d = {k: np.concatenate(v) for k, v in cols.items()}
    for k in ["X", "extra", "unassigned"]:
        bad = ~np.isfinite(d[k]) | (np.abs(np.nan_to_num(d[k])) > 1e+9)
        if bad.any():
            print("  %s: replaced %i NaN/inf/huge values with 0" % (k, int(bad.sum())))
            d[k][bad] = 0.
    return d


def count_events(files, n_events=None):
    """Total processed events in a list of files (incl. events with no tau candidate), for the trigger rate.
    Priority: n_events argument > unique (run, lumi, event) in EVT_TREE of each file > tau tree (warns)."""
    if n_events:
        return int(n_events)
    total = 0
    for path in files:
        f = uproot.open(path)
        if EVT_TREE not in f:
            print("WARNING: %s has no %s; counting only events with a tau candidate -> rate is OVERestimated" % (path, EVT_TREE))
        a = (f[EVT_TREE] if EVT_TREE in f else f[TREE]).arrays(["run", "lumi", "event"], library="np")
        total += len(np.unique(np.stack([a["run"], a["lumi"], a["event"]], axis=1).astype(np.uint64), axis=0))
    return total


def split_mask(event_id, split, train_frac, val_frac, test_frac, seed):
    """Random train/val/test split BY EVENT (all candidates of one event land in the same set).
    Same seed + fractions + files -> same split in training.py, plot.py and predict.py."""
    if train_frac + val_frac + test_frac > 1. + 1e-9:
        raise ValueError("train_frac + val_frac + test_frac must be <= 1")
    _, inv = np.unique(event_id, axis=0, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    r = np.random.default_rng(seed).random(inv.max() + 1)[inv]  # one random number per event
    lo, hi = {"train": (0., train_frac),
              "val":   (train_frac, train_frac + val_frac),
              "test":  (train_frac + val_frac, train_frac + val_frac + test_frac)}[split]
    return (r >= lo) & (r < hi)


def pick_events(event_id, sample, cfg):
    """Which events of one sample are used, and the random number that puts each event in train / val / test.
    Everything is decided BY EVENT (all candidates of an event stay together):
      - the events are shuffled with the data seed and the first n_<sample>_events are kept (all by default);
      - the split uses its own random number per event (same as before), so an event is in the same split
        whatever number of events you choose -> models trained on fewer events never saw another model's test events.
    Returns (chosen per row, split number per row, events in the file(s), events chosen)."""
    _, inv = np.unique(event_id, axis=0, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    n_ev = int(inv.max()) + 1 if len(inv) else 0
    seed = cfg["seed"] if cfg.get("data_seed") is None else cfg["data_seed"]
    n_want = parse_count(cfg.get("n_%s_events" % sample, "all"), "n_%s_events" % sample)
    chosen = np.ones(n_ev, bool)
    if n_want is not None:
        if n_want >= n_ev:
            print("  %s: asked for %i events, only %i available -> using all" % (SAMPLE_NAMES[sample], n_want, n_ev))
        else:
            order = np.argsort(np.random.default_rng([seed, SAMPLE_OFFSET[sample] + 1]).random(n_ev))  # the shuffle
            chosen[:] = False
            chosen[order[:n_want]] = True
    u = np.random.default_rng(seed).random(n_ev)   # split number (same stream as the old split_mask)
    return chosen[inv], u[inv], n_ev, int(chosen.sum())


def in_split(u, split, cfg):
    """Rows whose event falls in this split (train: u < train_frac, then val, then test)."""
    tr, va, te = cfg["train_frac"], cfg["val_frac"], cfg["test_frac"]
    if tr + va + te > 1. + 1e-9:
        raise ValueError("train_frac + val_frac + test_frac must be <= 1")
    lo, hi = {"train": (0., tr), "val": (tr, tr + va), "test": (tr + va, tr + va + te)}[split]
    return (u >= lo) & (u < hi)


def select_mask(d, is_sig, pt_cut, pt_max, eta_min, eta_max):
    """Cuts on the raw L1 tau pT / |eta|; signal must also match a gen tau within dR < 0.4."""
    aeta = np.abs(d["eta"])
    m = (d["pt"] > pt_cut) & (d["pt"] < pt_max) & (aeta >= eta_min) & (aeta < eta_max)
    if is_sig:
        m &= np.abs(d["gendr"]) < 0.4
    return m


def create_train_test_data(cfg, split="train", files=None):
    """Load every file of the sample folders, pick events (n_<sample>_events, shuffled with the data seed), split
    by event, apply cuts. split='train' -> train part of signal & MinBias + ALL chosen QCD;
    'val' / 'test' -> that part of signal & MinBias (QCD is used for training only).
    out["event_counts"][sample] = (events chosen, events in the files): plot.py scales the MinBias rate with it."""
    cfg = normalize_data_cfg(cfg)
    samples = [("sig", 1.), ("bkg", 0.)] + ([("qcd", 0.)] if split == "train" else [])
    files = files or resolve_files(cfg, samples=[s for s, _ in samples])
    keys = ["X", "extra", "unassigned", "pt", "ptcorr", "cmssw_score", "eta", "gen_pt", "gen_eta", "event_id"]
    parts = {k: [] for k in keys + ["label", "sample"]}
    counts = {}
    for code, (name, label) in enumerate(samples):
        d = load_files(files[name], file_offset=SAMPLE_OFFSET[name])
        chosen, u, n_ev, n_chosen = pick_events(d["event_id"], name, cfg)
        counts[name] = (n_chosen, n_ev)
        use = chosen if name == "qcd" else chosen & in_split(u, split, cfg)
        sel = select_mask(d, name == "sig", cfg["pt_cut"], cfg["pt_max"], cfg["eta_min"], cfg["eta_max"])
        keep = use & sel
        print("  %s (%s split): %i of %i events used, %i rows in split, %i pass cuts"
              % (name, split, n_chosen, n_ev, use.sum(), keep.sum()))
        for k in keys:
            parts[k].append(d[k][keep])
        parts["label"].append(np.full(keep.sum(), label, np.float32))
        parts["sample"].append(np.full(keep.sum(), code, np.int8))  # 0 = sig, 1 = minbias, 2 = qcd

    out = {k: np.concatenate(v) for k, v in parts.items()}
    n_sig, n_bkg = int((out["label"] == 1).sum()), int((out["label"] == 0).sum())
    print("Nsig, Nbkg (%s): %i %i" % (split, n_sig, n_bkg))
    if n_sig == 0 or n_bkg == 0:
        raise ValueError("No %s candidates pass the cuts in the %s split; loosen the cuts or use more files"
                         % ("signal" if n_sig == 0 else "background", split))
    # pT-correction target = gen pT / raw L1 pT for signal; 1 (placeholder, weight 0 in training) for background
    is_sig = out["label"] == 1
    out["Y_pt_corr"] = np.ones_like(out["pt"])
    out["Y_pt_corr"][is_sig] = out["gen_pt"][is_sig] / out["pt"][is_sig]
    out["Y_jetID"] = out.pop("label")
    out["reco_pt"] = out.pop("pt")
    out["event_counts"] = counts
    return out


def load_gen_taus(cfg, split="test", files=None):
    """Every true tau of the signal events in one split (also taus WITHOUT an L1 candidate): the denominator of the
    efficiency plots. In the ntuple each true tau without an L1 candidate has its own row (pt <= 0, genpt1 > 0).
    Same files, event choice and split as create_train_test_data. Returns gen_pt, gen_eta, event_id."""
    cfg = normalize_data_cfg(cfg)
    files = files or resolve_files(cfg, samples=("sig",), verbose=False)["sig"]
    cols = {k: [] for k in ["gen_pt", "gen_eta", "event_id"]}
    for i, path in enumerate(files):
        tree = uproot.open(path)[TREE]
        if "geneta1" not in tree.keys():
            raise ValueError("%s has no geneta1 branch (needed for the efficiency plots)" % path)
        a = tree.arrays(["run", "lumi", "event", "genpt1", "geneta1"], library="np")
        cols["gen_pt"].append(a["genpt1"].astype(np.float32)); cols["gen_eta"].append(a["geneta1"].astype(np.float32))
        cols["event_id"].append(np.stack([np.full(len(a["genpt1"]), SAMPLE_OFFSET["sig"] + i), a["run"], a["lumi"],
                                          a["event"]], 1).astype(np.uint64))
    d = {k: np.concatenate(v) for k, v in cols.items()}
    chosen, u, _, _ = pick_events(d["event_id"], "sig", cfg)
    keep = chosen & in_split(u, split, cfg) & (d["gen_pt"] > 0)
    out = {k: v[keep] for k, v in d.items()}
    # one entry per true tau (an L1 candidate row and a duplicate of the same tau count once)
    key = np.concatenate([out["event_id"], np.round(out["gen_pt"] * 100).astype(np.uint64)[:, None]], axis=1)
    _, first = np.unique(key, axis=0, return_index=True)
    return {k: v[np.sort(first)] for k, v in out.items()}


def data_summary(cfg):
    """How much data the options use, per sample: folders, files, processed events, events in the training tree,
    events chosen, tau candidates, and candidates passing the cuts per split. Reads only 6 branches (fast);
    same file list, event choice, split and cuts as create_train_test_data."""
    cfg = normalize_data_cfg(cfg)
    files = resolve_files(cfg, verbose=False)
    rows = []
    for s in ["sig", "bkg", "qcd"]:
        cols = {k: [] for k in ["pt", "eta", "gendr", "event_id"]}
        for i, path in enumerate(files[s]):
            a = uproot.open(path)[TREE].arrays(["run", "lumi", "event", "pt", "eta", "gendr1"], library="np")
            cols["pt"].append(a["pt"]); cols["eta"].append(a["eta"]); cols["gendr"].append(a["gendr1"])
            cols["event_id"].append(np.stack([np.full(len(a["pt"]), SAMPLE_OFFSET[s] + i), a["run"], a["lumi"],
                                              a["event"]], 1).astype(np.uint64))
        d = {k: np.concatenate(v) for k, v in cols.items()}
        chosen, u, n_ev, n_chosen = pick_events(d["event_id"], s, cfg)
        cuts = chosen & select_mask(d, s == "sig", cfg["pt_cut"], cfg["pt_max"], cfg["eta_min"], cfg["eta_max"])
        per = {sp: int((cuts & (in_split(u, sp, cfg) if s != "qcd" else (sp == "train"))).sum()) for sp in ["train", "val", "test"]}
        rows.append(dict(sample=SAMPLE_NAMES[s], folders=len(sample_dirs(cfg, s)), files=len(files[s]),
                         processed_events=count_events(files[s]), events_in_tree=n_ev, events_used=n_chosen,
                         candidates=int(chosen.sum()), pass_cuts=int(cuts.sum()), **per))
    return rows


# ==================== MODEL INPUTS ====================
def particle_features(d, cfg):
    """Per-particle inputs (N, 10, F) + their names: m_inputs [+ selected extra_inputs] [+ selected unassigned_inputs].
    split_bits: track quality -> 3 bits, e/gamma ID -> 6 bits + a region flag (particle in the endcap).
    firmware_io_precision: extra fields in their PUPPI-word form, then every input rounded to input_t = ap_fixed<16,10>."""
    X = d["X"].copy()
    names = list(feat_names)
    real = X[:, :, 0] > 0
    if cfg["pt_norm"]:  # divide pT-like inputs by the tau's raw L1 pT
        scale = np.where(d["reco_pt"] > 0, 1. / np.where(d["reco_pt"] > 0, d["reco_pt"], 1.), 1.).astype(np.float32)[:, None]
        X[:, :, 0] *= scale
    blocks = [X]

    extra = d["extra"].copy()
    if cfg["firmware_io_precision"]:  # hardware form of the PUPPI-word fields (CMSSW datatypes.h)
        extra[:, :, 0] = np.clip(np.round(extra[:, :, 0] / Z0_LSB), -512, 511) * Z0_LSB                     # z0: 10-bit signed, 0.05 cm
        extra[:, :, 1] = np.clip(np.round(np.sqrt(np.abs(extra[:, :, 1])) / DXYSQRT_LSB), 0, 255) * DXYSQRT_LSB  # dxy: 8-bit code of sqrt|d0| (sign lost)
        extra[:, :, 3] = np.clip(np.round(extra[:, :, 3] / PUPPIW_LSB), 0, 511) * PUPPIW_LSB                # PUPPI weight: ap_ufixed<9,1>
    for i in cfg["extra_inputs"]:
        v = extra[:, :, i]
        if cfg["split_bits"] and i == EXTRA_QUALITY:
            for b in range(N_QUALITY_BITS):
                blocks.append(((v.astype(np.int64) >> b) & 1).astype(np.float32)[:, :, None]); names.append("quality_bit%i" % b)
        elif cfg["split_bits"] and i == EXTRA_EGID:
            for b in range(N_EGID_BITS):
                blocks.append(((v.astype(np.int64) >> b) & 1).astype(np.float32)[:, :, None]); names.append("egid_bit%i" % b)
        else:
            blocks.append(v[:, :, None]); names.append(extra_feat_names[i])
        if i == EXTRA_EGID:  # e/gamma bits mean different things in barrel / endcap -> tell the network where the particle is
            part_eta = d["eta"][:, None] - X[:, :, 1] if not cfg["pt_norm"] else d["eta"][:, None] - d["X"][:, :, 1]
            blocks.append((real & (np.abs(part_eta) >= BARREL_ETA)).astype(np.float32)[:, :, None]); names.append("is_endcap")

    un = d["unassigned"].copy()
    if cfg["pt_norm"]:
        un[:, :, UNASSIGNED_PT_IDX] *= scale
    for i in cfg["unassigned_inputs"]:
        blocks.append(un[:, :, i][:, :, None]); names.append(unassigned_feat_names[i])

    F = np.concatenate(blocks, axis=-1).astype(np.float32)
    if cfg["firmware_io_precision"]:
        F = fw_round(F, FW_INPUT_STEP, FW_INPUT_MIN, FW_INPUT_MAX)
    return F, names


def jet_image(F, names, grid):
    """eta-phi image around the seed: (N, C, grid, grid), channels first. Each particle goes into the cell of its
    (deta, dphi). Channels = pT + the 5 type flags (summed if particles share a cell) + every other selected feature
    (taken from the highest-pT particle in the cell). deta/dphi only decide the cell, they're not channels."""
    n = F.shape[0]
    ch_idx = [0, 3, 4, 5, 6, 7] + list(range(N_BASE, F.shape[-1]))
    n_sum = 6
    img = np.zeros((n, len(ch_idx), grid, grid), np.float32)
    cell = 2 * CONE_DR / grid
    ie = np.clip(np.floor((F[:, :, 1] + CONE_DR) / cell), 0, grid - 1).astype(np.int64)
    ip = np.clip(np.floor((F[:, :, 2] + CONE_DR) / cell), 0, grid - 1).astype(np.int64)
    real = F[:, :, 0] != 0
    rows = np.arange(n)
    for k in reversed(range(N_PARTS)):  # lowest pT first, so the highest-pT particle is written last
        r = rows[real[:, k]]
        vals = F[r, k][:, ch_idx]
        for c in range(n_sum):
            np.add.at(img[:, c], (r, ie[r, k], ip[r, k]), vals[:, c])
        if len(ch_idx) > n_sum:
            img[r[:, None], np.arange(n_sum, len(ch_idx))[None, :], ie[r, k][:, None], ip[r, k][:, None]] = vals[:, n_sum:]
    return img


def build_inputs(d, cfg):
    """Model inputs, built the same way in training.py, plot.py and predict.py."""
    F, _ = particle_features(d, cfg)
    m = cfg["model_fn"]
    if m in FLAT_MODELS:
        return F.reshape(F.shape[0], -1)                      # (N, 10*F), particle by particle (firmware order)
    if m == "deepset":
        return F                                              # (N, 10, F)
    img = jet_image(F, None, cfg["jet_grid"]) if m.endswith("_jet") else F[:, None, :, :]  # (N, C, g, g) or (N, 1, 10, F)
    if m.startswith("deepset_cnn"):
        return [F, img]                                       # particles + image
    return img


def describe_inputs(cfg):
    """Feature names per particle (and image channels for cnn_jet models), for the log / README."""
    dummy = {"X": np.zeros((1, N_PARTS, N_BASE), np.float32), "extra": np.zeros((1, N_PARTS, 6), np.float32),
             "unassigned": np.zeros((1, N_PARTS, 12), np.float32), "eta": np.zeros(1, np.float32), "reco_pt": np.ones(1, np.float32)}
    _, names = particle_features(dummy, cfg)
    return names


def check_config(cfg):
    """Errors for setups that can't work; the firmware baseline must stay the deployed network."""
    if cfg["eta_min"] >= cfg["eta_max"]:
        raise ValueError("eta_min must be smaller than eta_max")
    if cfg["model_fn"] == FIRMWARE_MODEL:
        bad = [k for k in ["extra_inputs", "unassigned_inputs"] if cfg[k]] + \
              [k for k in ["firmware_io_precision"] if cfg[k]] + (["no-quantize_w_act"] if not cfg["quantize_w_act"] else []) + \
              (["no-pt_regress"] if not cfg["pt_regress"] else [])
        if bad:
            raise ValueError("%s is the deployed firmware network (m_inputs only, 9-bit, ID + pT, firmware precision built in); "
                             "remove: %s" % (FIRMWARE_MODEL, ", ".join("--" + b for b in bad)))
        if cfg["pt_norm"] or cfg["input_norm"]:
            print("WARNING: --pt_norm / --input_norm change %s -> it is no longer the exact deployed network" % FIRMWARE_MODEL)
    elif cfg["input_norm"]:
        raise ValueError("--input_norm only applies to %s. The other models already normalize their inputs "
                         "(plain_dense_network: StandardScaler; deep sets / CNNs: normalization layer)" % FIRMWARE_MODEL)


def model_paths(model_out):
    """Files saved next to a model: its config (json) and, for plain_dense_network, its input scaler."""
    base = model_out[:-3] if model_out.endswith(".h5") else model_out
    return base + "_config.json", base + "_scaler.pkl"


def load_config(model_path):
    cfg_path, _ = model_paths(model_path)
    if not os.path.exists(cfg_path):
        raise FileNotFoundError("%s not found: the model needs its config file (written by training.py) to rebuild its inputs" % cfg_path)
    with open(cfg_path) as f:
        return json.load(f)


def split_outputs(preds):
    """Model output -> (ID score (N,), pT factor (N,) or None)."""
    if isinstance(preds, list):
        return preds[0].ravel(), preds[1].ravel()
    return preds.ravel(), None


def predict_model(model, X, cfg, reco_pt, batch_size=1024):
    """Run a model; returns (ID score, pT factor or None, corrected pT or None), in firmware precision if the
    model was trained with --firmware_io_precision (always for the firmware baseline)."""
    id_score, pt_factor = split_outputs(model.predict(X, batch_size=batch_size, verbose=0))
    if cfg["firmware_io_precision"] or cfg["model_fn"] == FIRMWARE_MODEL:
        return fw_outputs(id_score, pt_factor, reco_pt)
    corr = reco_pt * pt_factor if pt_factor is not None else None
    return id_score, pt_factor, corr


# ==================== MODEL BUILDING BLOCKS ====================
def regularizer(l1=0., l2=0.):
    """L1 / L2 penalty on the weights (kernels) of every Dense / Conv layer; None if both are 0."""
    return tf.keras.regularizers.L1L2(l1=l1, l2=l2) if (l1 or l2) else None


class Layers:
    """Dense / conv / ReLU layers, 9-bit quantized (QKeras) or plain float, with the same names either way.
    reg: weight regularizer for every Dense / Conv layer (see regularizer); dropout: rate used by drop()."""
    def __init__(self, quantize, bits=9, bits_int=2, alpha_val=1, reg=None, dropout=0.):
        self.q, self.bits, self.reg, self.dropout = quantize, bits, reg, dropout
        self.common = {'kernel_quantizer': quantized_bits(bits, bits_int, alpha=alpha_val),
                       'bias_quantizer': quantized_bits(bits, bits_int, alpha=alpha_val),
                       'kernel_initializer': 'lecun_uniform', 'kernel_regularizer': reg}
        self.out16 = {'kernel_quantizer': quantized_bits(16, 6, alpha=alpha_val),
                      'bias_quantizer': quantized_bits(16, 6, alpha=alpha_val),
                      'kernel_initializer': 'lecun_uniform', 'kernel_regularizer': reg}

    def dense(self, units, name, wide=False):
        if self.q:
            return QDense(units, name=name, **(self.out16 if wide else self.common))
        return Dense(units, name=name, kernel_initializer='lecun_uniform', kernel_regularizer=self.reg)

    def drop(self, x):
        """Dropout (training only; does nothing at inference) if a rate is set."""
        return Dropout(self.dropout)(x) if self.dropout > 0 else x

    def relu(self, name):
        return QActivation(activation=quantized_relu(self.bits), name=name) if self.q else Activation('relu', name=name)

    def conv1d(self, filters, name):
        if self.q:
            return QConv1D(filters=filters, kernel_size=1, name=name, **self.common)
        return Conv1D(filters=filters, kernel_size=1, name=name, kernel_initializer='lecun_uniform', kernel_regularizer=self.reg)

    def conv2d(self, filters, strides, name):
        kw = dict(filters=filters, kernel_size=3, strides=strides, padding='same', data_format='channels_first', name=name)
        return QConv2D(**kw, **self.common) if self.q else Conv2D(**kw, kernel_initializer='lecun_uniform', kernel_regularizer=self.reg)

    def pool_precision(self, x, name):
        # Linear activation to change HLS bitwidth to fix overflow in AveragePooling (quantized models only)
        return QActivation(activation='quantized_bits(18,8)', name=name)(x) if self.q else x


@tf.keras.utils.register_keras_serializable(package="L1NNTau")
class MaskedAverage(tf.keras.layers.Layer):
    """Deep-set average over particles that SKIPS empty slots (particle pT == 0 in the raw input, as in the firmware).
    Inputs: [per-particle features (N, 10, C), raw model input (N, 10, F)] -> (N, C), or (N, C+1) with add_count
    (number of real particles / 10: the masked average alone no longer tells the network how many particles there are).
    Not an hls4ml layer: use --no-mask_empty if a deep set ever needs converting."""
    def __init__(self, add_count=True, **kwargs):
        super().__init__(**kwargs)
        self.add_count = add_count

    def call(self, inputs):
        feats, raw = inputs
        mask = tf.cast(tf.not_equal(raw[:, :, 0], 0.), feats.dtype)[:, :, None]  # 1 = real particle, 0 = empty
        count = tf.reduce_sum(mask, axis=1)
        mean = tf.reduce_sum(feats * mask, axis=1) / tf.maximum(count, 1.)
        if self.add_count:
            return tf.concat([mean, count / float(N_PARTS)], axis=-1)
        return mean

    def get_config(self):
        return {**super().get_config(), "add_count": self.add_count}


def _heads(L, x, pt_regress, id_units=(32, 16)):
    """ID head (Dense 32 -> 16 -> 1 -> sigmoid) [+ pT head (Dense 10 -> 1)] on a shared summary x."""
    jet_id = x
    for i, u in enumerate(id_units):
        jet_id = L.drop(L.relu('relu_%i_jetID' % (i + 1))(L.dense(u, 'Dense_%i_jetID' % (i + 1))(jet_id)))
    jet_id = Activation('sigmoid', name='jet_id_output')(L.dense(1, 'Dense_%i_jetID' % (len(id_units) + 1))(jet_id))
    if not pt_regress:
        return jet_id
    pt = L.drop(L.relu('relu_1_pt')(L.dense(10, 'Dense_1_pT')(x)))
    pt = L.dense(1, 'pT_output', wide=True)(pt)
    return [jet_id, pt]


def _deepset_branch(L, inputs, mask_empty, add_count, suffix=""):
    """Same small net on every particle (Conv1D, kernel 1), then the average over particles."""
    x = BatchNormalization(name='norm_input_point' + suffix)(inputs)
    x = L.relu('relu_1' + suffix)(L.conv1d(10, 'Conv1D_1' + suffix)(x))
    x = L.relu('relu_2' + suffix)(L.conv1d(10, 'Conv1D_2' + suffix)(x))
    x = L.pool_precision(x, 'act_pool' + suffix)
    if mask_empty:  # average over real particles only [+ particle count]
        return MaskedAverage(add_count=add_count, name='avgpool' + suffix)([x, inputs])
    return GlobalAveragePooling1D(name='avgpool' + suffix)(x)


def _cnn_branch(L, inputs, suffix=""):
    """3 conv layers (3x3; stride 1, 2, 2) on a channels-first image, then the average over pixels."""
    x = BatchNormalization(axis=1, name='norm_input_cnn' + suffix)(inputs)  # axis=1: per channel (channels first)
    x = L.relu('relu_c1' + suffix)(L.conv2d(10, (1, 1), 'Conv2D_1' + suffix)(x))
    x = L.relu('relu_c2' + suffix)(L.conv2d(10, (2, 2), 'Conv2D_2' + suffix)(x))
    x = L.relu('relu_c3' + suffix)(L.conv2d(10, (2, 2), 'Conv2D_3' + suffix)(x))
    x = L.pool_precision(x, 'act_pool_cnn' + suffix)
    return GlobalAveragePooling2D(name='avgpool_cnn' + suffix, data_format='channels_first')(x)


# ==================== MODELS (output: ID score 0=fake, 1=tau; + pT correction factor if pt_regress) ====================
# plain_dense_network: all particles flattened into one row (10*F,) -> 32-16-16-8 (optional dropout) -> ID [+ pT].
#   Inputs are standardized by a scaler saved next to the model. (was class_model)
def plain_dense_network(input_shape=None, pt_regress=False, quantize=True, reg=None, dropout=0.):
    # (inputs are already standardized outside the model: training.py fits a StandardScaler, saved as <name>_scaler.pkl)
    L = Layers(quantize, reg=reg, dropout=dropout)
    inputs = Input(shape=(input_shape[-1],), name='model_input')
    x = inputs
    for i, u in enumerate([32, 16, 16, 8]):
        x = L.relu('relu_%i' % (i + 1))(L.dense(u, 'Dense%i' % (i + 1))(x))
        if i < 3:
            x = L.drop(x)
    jet_id = Activation('sigmoid', name='jetID_output')(L.dense(1, 'Dense_jetID')(x))
    if not pt_regress:
        return Model(inputs=inputs, outputs=jet_id)
    pt = L.dense(1, 'pT_output', wide=True)(x)
    return Model(inputs=inputs, outputs=[jet_id, pt])


# plain_dense_network_firmware: the network in the firmware / CMSSW today, unchanged (was quantized_merged_model):
#   80 inputs (m_inputs) -> 25-25-15-15-10 (9-bit) -> ID score + pT correction.
def plain_dense_network_firmware(input_size = 80, pt_regress = True, input_norm = False, reg = None, dropout = 0.):
    # reg / dropout: training-only options (default off = the deployed training). Dropout does nothing at inference,
    # and the regularizer only changes the loss, so the network itself stays the same.

    bits = 9
    bits_int = 2
    alpha_val = 1

    inputs = tf.keras.layers.Input(shape=(input_size,), name='model_input')

    x = inputs
    # M2 (ON HOLD, check with advisor): input_norm=True normalizes the raw inputs first. This ADDS a layer,
    # so the firmware (which has no such layer) would no longer match. Default off = firmware model.
    if input_norm:
        x = BatchNormalization(name='norm_input')(x)

    main_branch = QDense(25, name='Dense_1',
            kernel_quantizer=quantized_bits(bits, bits_int, alpha=alpha_val),
            bias_quantizer=quantized_bits(bits, bits_int, alpha=alpha_val),
            kernel_initializer='lecun_uniform', kernel_regularizer=reg)(x)
    main_branch = QActivation(activation=quantized_relu(bits), name='relu_1')(main_branch)
    if dropout > 0:
        main_branch = Dropout(dropout)(main_branch)
    main_branch = QDense(25, name='Dense_2',
            kernel_quantizer=quantized_bits(bits, bits_int, alpha=alpha_val),
            bias_quantizer=quantized_bits(bits, bits_int, alpha=alpha_val),
            kernel_initializer='lecun_uniform', kernel_regularizer=reg)(main_branch)
    main_branch = QActivation(activation=quantized_relu(bits), name='relu_2')(main_branch)
    if dropout > 0:
        main_branch = Dropout(dropout)(main_branch)
    main_branch = QDense(15, name='Dense_3',
            kernel_quantizer=quantized_bits(bits, bits_int, alpha=alpha_val),
            bias_quantizer=quantized_bits(bits, bits_int, alpha=alpha_val),
            kernel_initializer='lecun_uniform', kernel_regularizer=reg)(main_branch)
    main_branch = QActivation(activation=quantized_relu(bits), name='relu_3')(main_branch)
    if dropout > 0:
        main_branch = Dropout(dropout)(main_branch)
    main_branch = QDense(15, name='Dense_4',
            kernel_quantizer=quantized_bits(bits, bits_int, alpha=alpha_val),
            bias_quantizer=quantized_bits(bits, bits_int, alpha=alpha_val),
            kernel_initializer='lecun_uniform', kernel_regularizer=reg)(main_branch)
    main_branch = QActivation(activation=quantized_relu(bits), name='relu_4')(main_branch)
    if dropout > 0:
        main_branch = Dropout(dropout)(main_branch)
    main_branch = QDense(10, name='Dense_5',
            kernel_quantizer=quantized_bits(bits, bits_int, alpha=alpha_val),
            bias_quantizer=quantized_bits(bits, bits_int, alpha=alpha_val),
            kernel_initializer='lecun_uniform', kernel_regularizer=reg)(main_branch)
    main_branch = QActivation(activation=quantized_relu(bits), name='relu_5')(main_branch)
    if dropout > 0:
        main_branch = Dropout(dropout)(main_branch)
    jetID_branch = QDense(1, name='Dense_6',
            kernel_quantizer=quantized_bits(16, 6, alpha=alpha_val),
            bias_quantizer=quantized_bits(16, 6, alpha=alpha_val),
            kernel_initializer='lecun_uniform', kernel_regularizer=reg)(main_branch)
    jetID_branch = tf.keras.layers.Activation(activation='sigmoid', name='jetID_output')(jetID_branch)

    if not pt_regress:
        return tf.keras.Model(inputs = inputs, outputs = jetID_branch)

    pT_branch = QDense(1, name='pT_output',
            kernel_quantizer=quantized_bits(16, 6, alpha=alpha_val),
            bias_quantizer=quantized_bits(16, 6, alpha=alpha_val),
            kernel_initializer='lecun_uniform', kernel_regularizer=reg)(main_branch)

    return tf.keras.Model(inputs = inputs, outputs = [jetID_branch, pT_branch])


# deepset: the same small network on each particle (shared weights), average over the real particles
#   [+ particle count], then the ID [+ pT] heads. (was class_model_quant)
def deepset(input_shape=None, pt_regress=False, quantize=True, mask_empty=True, add_count=True, reg=None, dropout=0.):
    L = Layers(quantize, reg=reg, dropout=dropout)
    inputs = Input(shape=input_shape, name='model_input')
    x = _deepset_branch(L, inputs, mask_empty, add_count)
    return Model(inputs=inputs, outputs=_heads(L, x, pt_regress))


# cnn_jet / cnn_features: CNN on an image of the candidate.
#   cnn_jet:      eta-phi grid around the seed (C, grid, grid), one channel per feature
#   cnn_features: the particles x features table as a single-channel picture (1, 10, F)
def cnn_jet(input_shape=None, pt_regress=False, quantize=True, reg=None, dropout=0.):
    L = Layers(quantize, reg=reg, dropout=dropout)
    inputs = Input(shape=input_shape, name='model_input')
    return Model(inputs=inputs, outputs=_heads(L, _cnn_branch(L, inputs), pt_regress))


def cnn_features(input_shape=None, pt_regress=False, quantize=True, reg=None, dropout=0.):
    return cnn_jet(input_shape=input_shape, pt_regress=pt_regress, quantize=quantize, reg=reg, dropout=dropout)


# deepset_cnn_jet / deepset_cnn_features: deep set on the particles + CNN on the image, joined before the heads.
#   Two inputs: [particles (10, F), image]
def deepset_cnn_jet(point_shape=None, cnn_shape=None, pt_regress=False, quantize=True, mask_empty=True, add_count=True,
                    reg=None, dropout=0.):
    L = Layers(quantize, reg=reg, dropout=dropout)
    point_in = Input(shape=point_shape, name='point_input')
    cnn_in = Input(shape=cnn_shape, name='cnn_input')
    x = Concatenate(name='concat')([_cnn_branch(L, cnn_in), _deepset_branch(L, point_in, mask_empty, add_count)])
    return Model(inputs=[point_in, cnn_in], outputs=_heads(L, x, pt_regress))


def deepset_cnn_features(point_shape=None, cnn_shape=None, pt_regress=False, quantize=True, mask_empty=True, add_count=True,
                         reg=None, dropout=0.):
    return deepset_cnn_jet(point_shape, cnn_shape, pt_regress, quantize, mask_empty, add_count, reg, dropout)


def build_model(cfg, X):
    """Build the model named in cfg for inputs X."""
    m, pr, q = cfg["model_fn"], cfg["pt_regress"], cfg["quantize_w_act"]
    rd = dict(reg=regularizer(cfg.get("l1_reg", 0.), cfg.get("l2_reg", 0.)),
              dropout=cfg.get("dropout", 0.2 if m == "plain_dense_network" else 0.))   # .get: configs from older code
    if m == FIRMWARE_MODEL:
        return plain_dense_network_firmware(input_size=X.shape[1], pt_regress=pr, input_norm=cfg["input_norm"], **rd)
    if m == "plain_dense_network":
        return plain_dense_network(input_shape=X.shape[1:], pt_regress=pr, quantize=q, **rd)
    if m == "deepset":
        return deepset(input_shape=X.shape[1:], pt_regress=pr, quantize=q, mask_empty=cfg["mask_empty"], add_count=cfg["add_count"], **rd)
    if m in ("cnn_jet", "cnn_features"):
        return globals()[m](input_shape=X.shape[1:], pt_regress=pr, quantize=q, **rd)
    return globals()[m](point_shape=X[0].shape[1:], cnn_shape=X[1].shape[1:], pt_regress=pr, quantize=q,
                        mask_empty=cfg["mask_empty"], add_count=cfg["add_count"], **rd)


# ==================== TRAINING WEIGHTS ====================
def train_weights(y_train, pt, class_labels, mode="none"):
    """
    Per-candidate training weights.
      none:    every candidate has weight 1, no reweighting at all (how the deployed model was trained)
      class:   only the overall sig/bkg balance (signal weighted by Nbkg/Nsig)
      balance: in every bin of raw L1 pT, sig and bkg get the same total weight (so pT alone can't separate them)
      flat:    balance + every pT bin gets the same total weight (high-pT bins count as much as low-pT ones)
    Weights (except none) are rescaled so their mean is 1.
    """
    num_samples = y_train.shape[0]

    if mode in ("none", "unweighted"):   # "unweighted": old name
        return np.ones(num_samples)

    if mode == "class":
        sample_weights = np.ones(num_samples)
        nSig = np.sum(y_train)
        nBkg = num_samples - nSig
        print("Sig rw %.2f" % (nBkg/nSig))
        sample_weights[y_train > 0.9] = nBkg / nSig
        return sample_weights / np.mean(sample_weights)

    sample_weights = np.ones(num_samples)

    # pT bin edges (start at 0 so every candidate falls in a bin)
    pt_bins = np.array([
        0, 10, 15, 17, 19, 22, 25, 30, 35, 40, 45, 50,
        60, 76, 97, 122, 154, 195, 246, 311,
        393, 496, 627, 792, np.inf
    ])
    n_bins = len(pt_bins) - 1

    class_pt_counts = {}
    for label, idx in class_labels.items():
        class_pt_counts[idx], _ = np.histogram(pt[y_train == idx], bins=pt_bins)

    max_counts_per_bin = np.max([class_pt_counts[idx] for idx in class_labels.values()], axis=0)

    #   balance: each class totals max_count in the bin -> sig = bkg in every bin
    #   flat:    each class totals 1 in the bin -> sig = bkg AND all bins equal
    weights_per_class_pt_bin = {}
    for idx in class_labels.values():
        counts = class_pt_counts[idx].astype(float)
        num = 1. if mode == "flat" else max_counts_per_bin
        weights_per_class_pt_bin[idx] = np.where(counts > 0, num / np.where(counts > 0, counts, 1.), 0.)

    for idx in class_labels.values():
        class_mask = y_train == idx
        bin_indices = np.clip(np.digitize(pt[class_mask], pt_bins) - 1, 0, n_bins - 1)
        sample_weights[np.where(class_mask)[0]] = weights_per_class_pt_bin[idx][bin_indices]

    return sample_weights / np.mean(sample_weights)
