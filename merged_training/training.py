from utils import *
import argparse
import sys
import time
import yaml
from sklearn.metrics import roc_auc_score
from tracking import Tracker

TRACK = Tracker()   # MLflow run of this training (set in main; ended as FAILED if training crashes)


class EpochTable(tf.keras.callbacks.Callback):
    """One short row per epoch (train / val), used instead of Keras' progress bar when the output is not a terminal
    (notebook, SLURM log): the progress bar there turns into many broken lines."""
    ORDER = ["loss", "ID loss", "pT loss", "charge loss", "ID AUC", "ID acc", "charge acc"]

    @staticmethod
    def column(key):
        """Column name for a Keras log key. Matched by ending, because output names differ between models
        (jetID_output / jet_id_output) and pruning renames layers (prune_low_magnitude_pT_output)."""
        k = key.lower()
        if k == "loss":
            return "loss"
        if "charge_output" in k:
            return "charge loss" if k.endswith("_loss") else "charge acc" if k.endswith("accuracy") else None
        if k.endswith("pt_output_loss"):
            return "pT loss"
        if k.endswith("_loss"):
            return "ID loss"
        if k.endswith("auc"):
            return "ID AUC"
        if k.endswith("accuracy"):
            return "ID acc"
        return None

    def on_epoch_begin(self, epoch, logs=None):
        self.t0 = time.time()

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        cols = sorted([(k, self.column(k)) for k in logs if not k.startswith("val_") and self.column(k)],
                      key=lambda c: self.ORDER.index(c[1]))
        if epoch == 0:
            print("%-9s %6s  " % ("Epoch", "time") + "".join("%-17s" % name for _, name in cols) + "lr")
            print("%-9s %6s  " % ("", "") + "".join("%-17s" % "train   val" for _ in cols))
        fmt = lambda k: ("%.4f  %.4f" % (logs[k], logs["val_" + k])) if "val_" + k in logs else "%.4f" % logs[k]
        lr = float(logs["lr"]) if "lr" in logs else float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))  # rate used this epoch
        print("%-9s %5.0fs  " % ("%i/%i" % (epoch + 1, self.params["epochs"]), time.time() - self.t0)
              + "".join("%-17s" % fmt(k) for k, _ in cols) + "%.1e" % lr, flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train the L1 NN tau ID (+ optional pT correction)")

    # settings from a YAML file (keys = option names without '--'); options on the command line override the file
    p.add_argument("--config", default=None)
    # write every option with its value to a YAML file and stop (start a new config from this)
    p.add_argument("--dump_config", default=None)

    # seed for training; also for picking / splitting events unless --data_seed is set
    p.add_argument("--seed", type=int, default=1111)

    # ---------------------- input data / output model ----------------------
    # every .root file of these folders is read. Signal: several folders, pooled into one sample
    p.add_argument("--sig_dirs", nargs="+", default=DEFAULT_DIRS["sig"])
    p.add_argument("--bkg_dir", default=DEFAULT_DIRS["bkg"])   # MinBias
    p.add_argument("--qcd_dir", default=DEFAULT_DIRS["qcd"])
    # how many events to use per sample ("all" or a number): events are shuffled with the data seed, the first N kept,
    # then split into train / val / test. Signal = all signal folders together (in their natural mix)
    p.add_argument("--n_sig_events", default="all")
    p.add_argument("--n_bkg_events", default="all")
    p.add_argument("--n_qcd_events", default="all")
    # QCD also in validation: QCD events split train / val (val = qcd_val_frac of them). Default: all QCD in training
    p.add_argument("--qcd_in_val", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--qcd_val_frac", type=float, default=0.2)
    # seed for the event shuffle and the train/val/test split (null: --seed)
    p.add_argument("--data_seed", type=int, default=None)
    # only print which files are read, then stop
    p.add_argument("--list_files", action="store_true")
    # output model; its folder is created if needed. A <name>_config.json is saved next to it (used by plot.py / predict.py)
    p.add_argument("--model_out", default="/n/holystore01/LABS/iaifi_lab/Lab/phlab-l1nntau/models/test/deepset.h5")
    # MLflow tracking (one run per training): store (default: $MLFLOW_TRACKING_URI, else the lab's shared mlruns folder)
    # and experiment (default: the model folder name, e.g. study1). --no-mlflow to switch off
    p.add_argument("--mlflow", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--mlflow_uri", default=None)
    p.add_argument("--mlflow_experiment", default=None)

    #===========================model and its inputs============================================
    p.add_argument("--model_fn", default="deepset", choices=ALL_MODELS)
    # particles per candidate (highest pT first); at most what the ntuples store. The firmware network takes 10
    p.add_argument("--n_particles", type=int, default=N_PARTS)
    # per-particle inputs: m_inputs (8) always; add fields by index, e.g. --extra_inputs "[0-3,5]"
    p.add_argument("--extra_inputs", default="none")       # 0 z0, 1 dxy, 2 track quality, 3 PUPPI weight, 4 e/gamma ID, 5 charge
    p.add_argument("--unassigned_inputs", default="none")  # 0-1 track x,y; 2-4 track MVAs; 5-6 calo eta,phi; 7 chi2; 8 nStubs; 9 nPar; 10 H/E; 11 cluster pT
    # bit-flag fields as separate 0/1 inputs: track quality -> 3, e/gamma ID -> 6 (+ endcap flag)
    p.add_argument("--split_bits", action=argparse.BooleanOptionalAction, default=True)
    # 9-bit quantized weights and activations (QKeras), like the firmware. Not for the firmware baseline (always on there)
    p.add_argument("--quantize_w_act", action=argparse.BooleanOptionalAction, default=True)
    # inputs and outputs in the firmware's number formats (extra fields in PUPPI-word form; inputs ap_fixed<16,10>;
    # ID / pT correction ap_fixed<16,6>, correction >= 0, corrected pT in 0.25 GeV steps). Built into the firmware baseline
    p.add_argument("--firmware_io_precision", action=argparse.BooleanOptionalAction, default=False)
    # cnn_jet / deepset_cnn_jet: number of cells per side of the eta-phi image (cone -0.4..0.4)
    p.add_argument("--jet_grid", type=int, default=8)
    # deep sets: skip empty particle slots in the average, and add the particle count
    p.add_argument("--mask_empty", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--add_count", action=argparse.BooleanOptionalAction, default=True)
    # transformer / transformer_cnn_features: encoder blocks, vector size per particle, attention heads (must divide
    # tf_dim), feed-forward size (usually 2-4 x tf_dim), and normalization: none (default) | batch (exact on chip) | layer
    p.add_argument("--tf_layers", type=int, default=2)
    p.add_argument("--tf_dim", type=int, default=32)
    p.add_argument("--tf_heads", type=int, default=2)
    p.add_argument("--tf_ff", type=int, default=64)
    p.add_argument("--tf_norm", default="none", choices=["none", "batch", "layer"])
    # attention softmax: exact, or the firmware's lookup-table version (hls4ml 'stable' softmax) with these
    # table types ap_fixed<width,integer> (exp table: also sets how finely the 1/sum table is indexed)
    p.add_argument("--tf_softmax", default="exact", choices=["exact", "table"])
    p.add_argument("--tf_softmax_exp_table", default="18,5")
    p.add_argument("--tf_softmax_inv_table", default="18,8")
    # firmware emulation in training (quantized models): hidden Dense / Conv outputs rounded to ap_fixed<16,6>
    # before the ReLU; ID score through the firmware's 1024-entry sigmoid table
    p.add_argument("--quantize_dense_out", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--sigmoid_table", action=argparse.BooleanOptionalAction, default=False)
    # firmware baseline only (M2, on hold): normalization layer on the raw inputs. Changes the firmware -> default off
    p.add_argument("--input_norm", action=argparse.BooleanOptionalAction, default=False,
                   help="firmware baseline only: normalization layer on the raw inputs (the other models already normalize)")

    #===========================pT regression============================================
    # pT head predicting gen pT / L1 pT (real taus only). Default: on for the firmware baseline, off otherwise
    p.add_argument("--pt_regress", action=argparse.BooleanOptionalAction, default=None)
    # total loss = gamma * ID loss + (1 - gamma) * pT loss. Default: 0.3 for the firmware baseline (deployed recipe), 0.7 otherwise
    p.add_argument("--gamma", type=float, default=None)
    # third head for the tau charge (probability that the tau is positive), trained on real taus with the true charge
    # (-sign(genpdgid1)); loss = gamma * ID + charge_lambda * charge + (1 - gamma - charge_lambda) * pT
    # (without --pt_regress: (1 - charge_lambda) * ID + charge_lambda * charge)
    p.add_argument("--charge_head", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--charge_lambda", type=float, default=0.)
    # gradual magnitude pruning from 0 to this fraction of zero weights. Default: 0.6 for the firmware baseline, 0 otherwise
    p.add_argument("--prune_sparsity", type=float, default=None)
    # also train the pT head on fakes (MinBias + QCD) with target ratio 1 = "no correction" (slide 7 fix; training only).
    # Default off: the pT loss uses real taus only
    p.add_argument("--pt_train_fakes", action=argparse.BooleanOptionalAction, default=False)

    #===========================cuts, split and training weights============================================
    # random split BY EVENT over the chosen events; QCD is used for training only
    p.add_argument("--train_frac", type=float, default=0.56)
    p.add_argument("--val_frac",   type=float, default=0.14)
    p.add_argument("--test_frac",  type=float, default=0.30)  # held out for plot.py (same seeds + fractions + events there)
    p.add_argument("--pt_cut",     type=float, default=10.)   # raw L1 tau pT > pt_cut
    p.add_argument("--pt_max",     type=float, default=9999.)
    p.add_argument("--eta_min",    type=float, default=0.)    # |eta| >= eta_min
    p.add_argument("--eta_max",    type=float, default=3.0)   # |eta| < eta_max
    # divide pT-like inputs (particle pT, cluster pT) by the tau candidate's raw L1 pT
    p.add_argument("--pt_norm",    action=argparse.BooleanOptionalAction, default=False)
    # none: every candidate has weight 1 (no reweighting at all; as for the deployed model); class: overall sig/bkg balance only;
    # balance: sig = bkg in every pT bin; flat: + every pT bin counts equally (more weight at high pT)
    # ("unweighted" from older configs = none)
    p.add_argument("--pt_weighting", default="none", choices=["none", "class", "balance", "flat", "unweighted"])
    # training weight x this for candidates with L1 |eta| >= 1.5 (endcap), signal and background alike; 1 = off.
    # Applies on top of --pt_weighting, to the ID and the pT loss (and to the validation weights); mean weight kept at 1
    p.add_argument("--endcap_boost", type=float, default=1.0)

    #===========================training============================================
    # continue training model_out; the result is saved under a NEW name (<model_out>_cont.h5)
    p.add_argument("--load", action=argparse.BooleanOptionalAction, default=False)
    # Default: 256 / 20 for the firmware baseline (deployed recipe), 100 / 35 otherwise
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--epochs",     type=int, default=None)
    # starting learning rate; after 5 epochs without val_loss improvement it is multiplied by lr_factor (down to min_lr)
    p.add_argument("--learning_rate", type=float, default=9e-4)
    p.add_argument("--min_lr",        type=float, default=5e-7)
    p.add_argument("--lr_factor",     type=float, default=0.7)   # 0.7: new rate = 70% of the old one
    # optimizer: adam (default, as for the deployed model) | adamw (Adam + decoupled weight decay) | sgd (momentum 0.9)
    p.add_argument("--optimizer", default="adam", choices=["adam", "adamw", "sgd"])
    # adamw only: weight decay (each step, weights shrink by learning_rate * weight_decay). Default 0.004 (Keras default)
    p.add_argument("--weight_decay", type=float, default=None)

    #===========================regularization============================================
    # L1 / L2 penalty on the weights of every Dense / Conv layer, added to the loss (0 = off)
    p.add_argument("--l1_reg", type=float, default=0.)
    p.add_argument("--l2_reg", type=float, default=0.)
    # dropout rate after the hidden Dense layers (training only). 0 = off
    p.add_argument("--dropout", type=float, default=0.)

    # --- YAML config: its values become the defaults, so anything typed on the command line still wins ---
    argv = sys.argv[1:] if argv is None else argv
    pre, _ = p.parse_known_args(argv)
    if pre.config:
        with open(pre.config) as f:
            conf = yaml.safe_load(f) or {}
        known = {a.dest for a in p._actions}
        unknown = sorted(set(conf) - known)
        if unknown:
            raise ValueError("Unknown option(s) in %s: %s" % (pre.config, ", ".join(unknown)))
        for k, v in conf.items():
            if isinstance(v, list) and k in ("extra_inputs", "unassigned_inputs"):  # YAML list [0, 1, 2] -> "[0,1,2]"
                conf[k] = "[" + ",".join(str(x) for x in v) + "]"
        p.set_defaults(**conf)
        print("Settings from %s (command-line options override them)" % pre.config)
    args = p.parse_args(argv)

    if args.dump_config:  # write all options (with the values they have now) to a YAML file
        out = {k: v for k, v in vars(args).items() if k not in ("config", "dump_config", "list_files")}
        with open(args.dump_config, "w") as f:
            f.write("# training.py settings. null = the model's default (see training.py -h / README).\n")
            yaml.safe_dump(out, f, sort_keys=False, default_flow_style=False)
        print("Wrote", args.dump_config)
        sys.exit(0)
    return args


def new_name(path):
    """model.h5 -> model_cont.h5 (or model_cont2.h5, ...), so a reloaded model never overwrites the original."""
    base = path[:-3] if path.endswith(".h5") else path
    out, i = base + "_cont.h5", 2
    while os.path.exists(out):
        out, i = base + "_cont%i.h5" % i, i + 1
    return out


def check_low_logits(model, X):
    """Warn if ID logits (the input of the final sigmoid) go below -8: the copy of nnet_activation.h in the tau
    firmware maps those to a score of ~1 instead of ~0 (unsigned table index, no < 0 check)."""
    names = [l.name for l in model.layers if l.name in ("jet_id_output", "jetID_output")]
    if not names:
        return
    try:
        layer = model.get_layer(names[0])
        # last call of the layer = the one in this model (pruning-stripped models reuse layers of the pruned one)
        logit_t = layer.get_input_at(len(layer._inbound_nodes) - 1)
        logits = tf.keras.Model(model.inputs, logit_t).predict(X, batch_size=1024, verbose=0)
    except Exception as e:
        print("(could not check the ID logits: %s)" % e)
        return
    frac = float(np.mean(np.asarray(logits) < -8.))
    if frac > 0:
        print("WARNING: %.2f%% of validation candidates have an ID logit below -8. The tau firmware's copy of the hls4ml "
              "sigmoid gives those a score of ~1 (unsigned index, missing < 0 check in nnet_activation.h); fix the "
              "firmware (int index + 'if (index < 0) index = 0;') before deploying this model." % (100 * frac))


def main(args):
    # ------- defaults that depend on the model (firmware baseline = deployed training recipe) -------
    fw = args.model_fn == FIRMWARE_MODEL
    defaults = FIRMWARE_RECIPE if fw else {"gamma": 0.7, "prune_sparsity": 0., "batch_size": 100, "epochs": 55}
    for k, v in defaults.items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    if args.pt_regress is None:
        args.pt_regress = fw
    if args.pt_weighting == "unweighted":   # old name
        args.pt_weighting = "none"
    if args.dropout is None:   # "null" in configs written by older code
        args.dropout = 0.
    if not 0 < args.lr_factor < 1:
        raise ValueError("--lr_factor must be between 0 and 1")
    if args.optimizer == "adamw":
        args.weight_decay = 0.004 if args.weight_decay is None else args.weight_decay
    elif args.weight_decay is not None:
        raise ValueError("--weight_decay only works with --optimizer adamw (for adam / sgd use --l2_reg)")
    if not 0 <= args.dropout < 1:
        raise ValueError("--dropout must be in [0, 1)")

    # ------- files and event counts -------
    files = resolve_files(vars(args))
    for s in ["sig", "bkg", "qcd"]:
        parse_count(getattr(args, "n_%s_events" % s), "--n_%s_events" % s)   # check early
    print("Events: signal %s, MinBias %s, QCD %s (data seed %s)" % (args.n_sig_events, args.n_bkg_events,
          args.n_qcd_events, args.seed if args.data_seed is None else args.data_seed))
    if args.list_files:
        for s in ["sig", "bkg", "qcd"]:
            print("--- %s ---" % SAMPLE_NAMES[s])
            for i, f in enumerate(files[s]):
                print("   [%4i] %s" % (i, f))
        return None, None

    # ------- settings (stored in <model>_config.json so plot.py / predict.py rebuild the same inputs) -------
    cfg = {k: getattr(args, k) for k in
           ["model_fn", "n_particles", "tf_layers", "tf_dim", "tf_heads", "tf_ff", "tf_norm", "tf_softmax", "tf_softmax_exp_table",
            "tf_softmax_inv_table", "quantize_dense_out", "sigmoid_table", "split_bits", "quantize_w_act", "firmware_io_precision", "jet_grid", "mask_empty", "add_count",
            "input_norm", "pt_regress", "gamma", "charge_head", "charge_lambda", "prune_sparsity", "pt_train_fakes", "pt_norm", "pt_weighting", "endcap_boost", "pt_cut", "pt_max",
            "eta_min", "eta_max", "train_frac", "val_frac", "test_frac", "seed", "batch_size", "epochs", "learning_rate", "min_lr", "lr_factor", "optimizer", "weight_decay", "l1_reg", "l2_reg", "dropout",
            "sig_dirs", "bkg_dir", "qcd_dir", "n_sig_events", "n_bkg_events", "n_qcd_events", "data_seed", "qcd_in_val", "qcd_val_frac"]}
    cfg["extra_inputs"] = parse_index_list(args.extra_inputs, len(extra_feat_names), "extra_inputs")
    cfg["unassigned_inputs"] = parse_index_list(args.unassigned_inputs, len(unassigned_feat_names), "unassigned_inputs")
    check_config(cfg)
    print("Per-particle inputs (%i): %s" % (len(describe_inputs(cfg)), ", ".join(describe_inputs(cfg))))

    model_in = args.model_out
    model_out = new_name(args.model_out) if args.load else args.model_out
    os.makedirs(os.path.dirname(os.path.abspath(model_out)), exist_ok=True)
    cfg_path, scaler_path = model_paths(model_out)

    global TRACK
    TRACK = Tracker(args)
    TRACK.log_setup(cfg, model_out)

    # GPU memory: take it as needed (up to the whole card). The old fixed 500 MB limit was too small for
    # image inputs (cnn_jet: ~800 MB for the training set) -> "Dst tensor is not initialized"
    gpus = tf.config.list_physical_devices('GPU')
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(e)
    print("Training on:", ", ".join(g.name for g in gpus) if gpus else "CPU (no GPU found)")

    # --- seeds ---
    random.seed(args.seed)
    tf.random.set_seed(args.seed)
    np.random.seed(args.seed)

    # --- load data: train part of sig/MinBias + all QCD; val part of sig/MinBias (split by event, cuts applied) ---
    train = create_train_test_data(cfg, split="train", files=files)
    val   = create_train_test_data(cfg, split="val",   files=files)

    # --- model inputs ---
    X_train, X_val = build_inputs(train, cfg), build_inputs(val, cfg)
    if args.model_fn == "plain_dense_network":  # standardize inputs, save the scaler for plot.py / predict.py
        scaler = StandardScaler().fit(X_train)
        X_train, X_val = scaler.transform(X_train), scaler.transform(X_val)
        joblib.dump(scaler, scaler_path)
    shapes = [x.shape for x in X_train] if isinstance(X_train, list) else [X_train.shape]
    print("Model inputs:", shapes)
    cfg["input_shapes"] = [list(s[1:]) for s in shapes]
    TRACK.log_params({"input_shapes": cfg["input_shapes"]})

    # --- per-candidate training weights (pT-binned, see train_weights) ---
    class_labels = {'bkg' : 0, 'sig' : 1}
    y_train, y_val = train['Y_jetID'], val['Y_jetID']
    w_train = train_weights(y_train, train['reco_pt'], class_labels, mode=args.pt_weighting)
    w_val   = train_weights(y_val,   val['reco_pt'],   class_labels, mode=args.pt_weighting)
    if args.endcap_boost != 1.0:   # more weight on endcap candidates (sig and bkg alike), mean kept at 1
        if args.endcap_boost <= 0:
            raise ValueError("--endcap_boost must be > 0")
        w_train = w_train * np.where(np.abs(train['eta']) >= BARREL_ETA, args.endcap_boost, 1.); w_train /= w_train.mean()
        w_val = w_val * np.where(np.abs(val['eta']) >= BARREL_ETA, args.endcap_boost, 1.); w_val /= w_val.mean()
        print("Endcap boost x%g: endcap candidates now carry %.0f%% of the training weight"
              % (args.endcap_boost, 100 * w_train[np.abs(train['eta']) >= BARREL_ETA].sum() / w_train.sum()))

    # --- build (or reload) the model ---
    if args.load:
        model = load_qmodel(model_in, compile=False)
        n_expected = 1 + bool(args.pt_regress) + bool(args.charge_head)
        if len(model.outputs) != n_expected:
            raise ValueError("%s has %i output(s), but --pt_regress %s / --charge_head %s need %i"
                             % (model_in, len(model.outputs), args.pt_regress, args.charge_head, n_expected))
        print("Loaded %s; will save to %s" % (model_in, model_out))
    else:
        model = build_model(cfg, X_train)

    # --- pruning (gradual, 0 -> prune_sparsity over all training steps, as for the deployed model) ---
    callbacks = []
    if args.prune_sparsity > 0:
        n_steps = int(np.ceil(len(y_train) / args.batch_size)) * args.epochs
        # prune every 100 steps like the deployed model (more often for short runs, so the schedule still happens)
        schedule = tfmot.sparsity.keras.PolynomialDecay(initial_sparsity=0., final_sparsity=args.prune_sparsity,
                                                        begin_step=0, end_step=n_steps, frequency=int(np.clip(n_steps // 20, 1, 100)))
        # wrap only the weight layers (Dense / Conv, incl. their QKeras versions); other layers are copied as they are
        prune = lambda layer: tfmot.sparsity.keras.prune_low_magnitude(layer, pruning_schedule=schedule) \
            if isinstance(layer, (Dense, Conv1D, Conv2D)) else layer.__class__.from_config(layer.get_config())
        model = tf.keras.models.clone_model(model, clone_function=prune)
        callbacks.append(tfmot.sparsity.keras.UpdatePruningStep())
        print("Pruning to %.0f%% zero weights over %i steps (early stopping off, so the schedule finishes)" % (100 * args.prune_sparsity, n_steps))
    else:
        # stop after 10 epochs w/o val_loss improvement; LR x lr_factor after 5 (down to min_lr)
        callbacks.append(tf.keras.callbacks.EarlyStopping(verbose = 1, patience=10, restore_best_weights = True, monitor = 'val_loss', min_delta=1e-4))
    callbacks.append(tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=args.lr_factor, patience=5, min_lr=args.min_lr))

    # --- compile: ID = binary cross-entropy; pT = mean squared error (real taus only); metrics use the weights ---
    if args.optimizer == "adamw":
        opt = optimizers.AdamW(learning_rate=args.learning_rate, weight_decay=args.weight_decay)
        opt.exclude_from_weight_decay(var_names=["bias", "beta", "gamma"])   # decay only the weights, not biases / BatchNorm
    elif args.optimizer == "sgd":
        opt = optimizers.SGD(learning_rate=args.learning_rate, momentum=0.9)
    else:
        opt = optimizers.Adam(learning_rate=args.learning_rate)
    print("Optimizer: %s (learning rate %g%s) | weight regularization L1 %g, L2 %g | dropout %g"
          % (args.optimizer, args.learning_rate, ", weight decay %g" % args.weight_decay if args.optimizer == "adamw" else "",
             args.l1_reg, args.l2_reg, args.dropout))
    if args.pt_regress or args.charge_head:
        names = model.output_names
        id_name = names[0]
        lam = args.charge_lambda if args.charge_head else 0.
        loss, loss_w = {id_name: 'binary_crossentropy'}, {id_name: args.gamma if args.pt_regress else 1. - lam}
        metrics = {id_name: ['accuracy', 'AUC']}
        y_fit, w_fit, y_v, w_v = {id_name: y_train}, {id_name: w_train}, {id_name: y_val}, {id_name: w_val}
        if args.pt_regress:
            # pT target = gen pT / L1 pT for taus, 1 for fakes. Fakes get weight 0 in the pT loss, unless --pt_train_fakes
            pt_name = names[output_index(names, "pt_output")]
            loss[pt_name], loss_w[pt_name] = 'mean_squared_error', 1. - args.gamma - lam
            y_fit[pt_name], y_v[pt_name] = train['Y_pt_corr'], val['Y_pt_corr']
            w_fit[pt_name] = w_train if args.pt_train_fakes else w_train * (y_train == 1)
            w_v[pt_name] = w_val if args.pt_train_fakes else w_val * (y_val == 1)
        if args.charge_head:
            # charge target: 1 = positive tau, 0 = negative; only real taus with a known true charge count
            ch_name = names[output_index(names, "charge_output")]
            loss[ch_name], loss_w[ch_name], metrics[ch_name] = 'binary_crossentropy', lam, ['accuracy']
            for d, y_d, w_d, ys, ws in [(train, y_train, w_train, y_fit, w_fit), (val, y_val, w_val, y_v, w_v)]:
                known = (y_d == 1) & np.isfinite(d['gen_charge']) & (d['gen_charge'] != 0)
                ys[ch_name] = (np.nan_to_num(d['gen_charge']) > 0).astype(np.float32)
                ws[ch_name] = w_d * known
            if not (w_fit[ch_name] > 0).any():
                raise ValueError("--charge_head: no true tau charge in the training data (needs the genpdgid1 branch "
                                 "in the ntuples)")
            print("Charge head: %i training taus with a true charge (%.0f%% positive); loss weights: %s"
                  % ((w_fit[ch_name] > 0).sum(), 100 * y_fit[ch_name][w_fit[ch_name] > 0].mean(), loss_w))
        model.compile(optimizer = opt, loss = loss, loss_weights = loss_w, weighted_metrics = metrics)
        val_data = (X_val, y_v, w_v)
    else:
        model.compile(optimizer = opt, loss='binary_crossentropy', weighted_metrics = ['accuracy', 'AUC'])
        y_fit, w_fit, val_data = y_train, w_train, (X_val, y_val, w_val)
    model.summary()

    # --- train (validation = separate val split of sig + MinBias) ---
    # in a terminal: Keras' progress bar; in a notebook / SLURM log: one table row per epoch
    terminal = sys.stdout.isatty()
    TRACK.log_metrics({"n_train_sig": np.sum(y_train == 1), "n_train_bkg": np.sum(y_train == 0),
                       "n_val_sig": np.sum(y_val == 1), "n_val_bkg": np.sum(y_val == 0), "n_params": model.count_params()})
    t_start = time.time()
    history = model.fit(X_train, y_fit,
            sample_weight = w_fit,
            epochs=args.epochs,
            batch_size = args.batch_size,
            verbose = 1 if terminal else 0,
            validation_data = val_data,
            callbacks = callbacks + ([] if terminal else [EpochTable()]) + [TRACK.callback()],
            shuffle = True)

    if args.prune_sparsity > 0:
        model = tfmot.sparsity.keras.strip_pruning(model)  # remove the pruning wrappers (zeros stay) before saving
        w = np.concatenate([v.numpy().ravel() for v in model.trainable_weights if "kernel" in v.name])
        print("Fraction of zero weights after pruning: %.2f" % np.mean(w == 0))

    # --- sanity check: a constant ID score means the ID head stopped learning ---
    id_val, _ = split_outputs(model.predict(X_val, batch_size = 1024, verbose = 0), model.output_names)
    if np.std(id_val) < 1e-3:
        print("WARNING: the ID score is constant on the validation set (ID head collapsed). Try a higher --gamma or --pt_norm.")
    check_low_logits(model, X_val)

    # --- save trained model (.h5) + its config ---
    # --- final numbers for MLflow (val ROC AUC WITHOUT weights, so runs with different --pt_weighting compare fairly) ---
    h = history.history
    final = {"epochs_run": len(h["loss"]), "train_time_min": (time.time() - t_start) / 60.,
             "best_val_loss": min(h["val_loss"]), "best_epoch": int(np.argmin(h["val_loss"])) + 1,
             "val_roc_auc": roc_auc_score(y_val, id_val)}
    if args.prune_sparsity > 0:
        final["zero_weight_fraction"] = float(np.mean(w == 0))
    print("Validation ROC AUC (unweighted, tau vs MinBias): %.4f" % final["val_roc_auc"])
    TRACK.log_metrics(final)

    model.save(model_out)
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)
    print("Saved %s and %s" % (model_out, cfg_path))
    for path in [cfg_path, model_out] + ([scaler_path] if os.path.exists(scaler_path) else []):
        TRACK.log_artifact(path)
    TRACK.end("FINISHED")
    return model, history


if __name__ == "__main__":
    try:
        main(parse_args())
    except BaseException:
        TRACK.end("FAILED")   # the MLflow run shows the crash instead of staying "running"
        raise
