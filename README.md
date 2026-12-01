# L1 NN Tau: training the Phase-2 Level-1 tau neural network

This repository trains the small neural network (NN) that the CMS Phase-2 **Level-1 (L1) trigger** uses to
identify hadronically decaying tau leptons (τh). For every L1 tau candidate the network gives:

* an **ID score** between 0 (fake: a quark/gluon jet or pileup) and 1 (real τh), and
* optionally a **pT correction factor**, so that `corrected pT = L1 pT × factor` is closer to the true tau pT.

The trigger has only a few hundred nanoseconds per decision, so the network runs on an FPGA. That's why most models here are
**quantized**: their numbers are stored with only 9 bits, so the network can be turned into firmware.

```
ntuples (.root)  ──►  training.py  ──►  model.h5 + model_config.json  ──►  plot.py  ──►  ROC / rate / pT plots
 sig / MinBias / QCD                                                     └─►  export_hls4ml.py  ──►  firmware C++
```

Authors of the original code: Orion Foo, Duc Hoang, Phil Harris (MIT); training pipeline by Oz Amram.

---

## Contents
1. [Repository layout](#1-repository-layout)
2. [Installation (Harvard FASRC)](#2-installation-harvard-fasrc)
3. [Input data](#3-input-data)
4. [How to run things (read this first)](#4-how-to-run-things-read-this-first)
5. [The models](#5-the-models)
6. [All training options](#6-all-training-options)
7. [Running many trainings on SLURM](#7-running-many-trainings-on-slurm)
8. [Making plots](#8-making-plots)
9. [Exporting a model to firmware (hls4ml)](#9-exporting-a-model-to-firmware-hls4ml)
10. [Troubleshooting](#10-troubleshooting)
11. [Glossary](#11-glossary)
12. [Tracking all trainings (MLflow)](#12-tracking-all-trainings-mlflow)

---

## 1. Repository layout

| Path | What it is |
|---|---|
| `environment.yml` | Software environment (Python packages) |
| `merged_training/utils.py` | Shared code: file selection, data loading, input building, model definitions, training weights |
| `merged_training/training.py` | Trains one model |
| `merged_training/plot.py` | Compares trained models on the test set (ROC, trigger rate, pT response), together with the NN deployed in CMSSW today |
| `merged_training/predict.py` | Runs a model over full ntuples and writes its outputs as a ROOT friend tree + `.npz` |
| `merged_training/export_hls4ml.py` | Converts a model to an hls4ml (FPGA) project |
| `configs/train_template.yaml` | Every training option with its default, as a YAML file to copy and edit |
| `notebooks/train_and_plot.ipynb` | Jupyter notebook: all options in one cell, train one or several models, plot them inline |
| `jobs/` | SLURM scripts to run many trainings at once and to make comparison plots; `jobs/mlflow_ui.sh` opens the MLflow page |
| `merged_training/tracking.py` | Logs every training to MLflow (used by `training.py`) |
| `HLS_IP/`, `hls4ml/` | Older firmware conversion files (kept for reference) |
| `verification/` | Older scripts to sanity-check ntuples and set up CMSSW (reference only) |

---

## 2. Installation (Harvard FASRC)

**1. Log in and get the code**
```bash
ssh <username>@login.rc.fas.harvard.edu
cd ~
git clone <YOUR_FORK_URL> L1NNTau
cd L1NNTau
```

**2. Create the environment.** Do this on a compute node, not the login node:
```bash
salloc -p test -c 4 --mem 16G -t 1:00:00      # interactive session for 1 hour
module load python
mamba env create -f environment.yml           # creates the environment "tau_nn" (takes a few minutes)
```

**3. Activate it** (every time you log in):
```bash
module load python
source activate tau_nn
```

**4. Check that TensorFlow sees a GPU**
```bash
salloc -p gpu_test --gres=gpu:1 -c 4 --mem 16G -t 0:30:00
module load python && source activate tau_nn
python -c "import tensorflow as tf, qkeras, uproot; print(tf.__version__, tf.config.list_physical_devices('GPU'))"
```
You should see `2.15.1 [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]`. Messages like
`Unable to register cuDNN factory` or `Could not find TensorRT` are harmless.

> TensorFlow must stay at 2.15. Newer versions use Keras 3, which QKeras and this code don't support.

---

## 3. Input data

The ntuples are made with CMSSW 17_0_0_pre5 and the firmware-synchronised tau emulator (see the separate ntuple README).
All folders are in `/n/holystore01/LABS/iaifi_lab/Users/tshelley2002/L1NNTau/`:

| Sample | Folder(s) (default) | Label | Used for |
|---|---|---|---|
| Signal (pooled into one sample) | `VBFHToTauTau_PU200`, `VBFHToTauTau_ext_PU200`, `GluGluHToTauTau_PU200`, `GluGluHHTo2B2Tau_PU200` | 1 (tau) | train / val / test |
| MinBias (ordinary collisions) | `MinBias_PU200` | 0 (fake) | train / val / test, **trigger rate** |
| QCD multijet | `QCD_Pt15To3000_PU200` | 0 (fake) | training only |

**Which data is used.** Every `.root` file directly in each folder is read (`--list_files` prints them and stops).
You choose **how many events** per sample with `--n_sig_events`, `--n_bkg_events`, `--n_qcd_events` (default `all`):
the events are shuffled with the data seed (`--data_seed`, default = `--seed`) and the first N are kept. Signal is one
pool of all signal folders, so N signal events come in their natural mix (a folder with more events gives more).
```bash
python training.py --n_sig_events 200000 --n_bkg_events all --n_qcd_events 100000
```
* Same files + same seed + same N = the same events, every time.
* A smaller N is a subset of a larger N (with the same seed), so adding events only adds events.
* An event's train / val / test split doesn't depend on N, so a model trained on fewer events never trained on
  another model's test events (same seed).
* Asking for more events than exist uses all of them (with a message). `data_summary` in the notebook shows the counts.

### What's in an ntuple

The tree `ntuplePupSingle/tree` has one row per L1 tau candidate. Each candidate has up to **10 particles** (the 10
highest-pT PUPPI particles within ΔR < 0.4 of the seed, in the order the firmware NN sees them). Slot *k* is the same particle
in every per-particle array; empty slots are 0.

| Branch | Per particle | Contents |
|---|---|---|
| `m_inputs` | 8 | **What the firmware NN gets today**: pT, Δη, Δφ (seed − particle), 5 type flags (photon, electron, muon, neutral hadron, charged hadron) |
| `extra_inputs` | 6 | Fields that **already reach Layer 2** in the PUPPI word (could be used without changing the hardware interface) |
| `unassigned_inputs` | 12 | **Layer-1-only** features (would need spare PUPPI-word bits to reach the tau board) |
| `pt` | per candidate | Tau pT **without** NN correction (used for cuts and as "L1 pT") |
| `ptcorr`, `chargedIso` | per candidate | Corrected pT and ID score from the NN running in CMSSW today (used as a baseline in the plots) |
| `eta`, `genpt1`, `gendr1` | per candidate | η; true tau pT; ΔR to the true tau (−999 if none) |
| `run`, `lumi`, `event` | per candidate | Event ID |

`extra_inputs` (index: field, filled for)

| # | Field | Particles | Notes |
|---|---|---|---|
| 0 | z0 [cm] | charged | |
| 1 | d_xy (d0) [cm] | charged | hardware keeps only √\|d0\| (sign lost) |
| 2 | track quality | charged | 3 pass/fail bits: pT > 2 GeV & ≥ 4 stubs & χ²/ndf < 15; ≥ 6 stubs & χ² < 50; pT > 5 GeV |
| 3 | PUPPI weight | neutral | 0–1 |
| 4 | e/γ ID | neutral | 6 pass/fail bits of photon/electron ID working points (meaning differs barrel / endcap) |
| 5 | charge | all | −1 / 0 / +1 |

`unassigned_inputs`: 0–1 track closest-approach x, y; 2–4 track MVA scores; 5–6 track η, φ at the calorimeter; 7 χ²;
8 number of stubs; 9 number of fit parameters; 10 cluster H/E; 11 cluster pT.

The second tree, `ntuple/tree`, contains every processed event (also those without a tau candidate); `plot.py` uses it to normalize the trigger rate.

### How the data is used
* **Labels:** taus come from the H→ττ files, fakes from MinBias / QCD. A signal candidate is only kept if it lies within ΔR < 0.4 of a true tau.
* **Cuts:** L1 pT > `--pt_cut` (default 10 GeV) and `--eta_min` ≤ |η| < `--eta_max` (default 0–3.0). `data_summary` in the notebook shows how many candidates pass.
* **Split:** the chosen events are randomly divided into train / validation / test (default 56 / 14 / 30 %). All candidates of one event land in the same set.
* **How `plot.py` finds the test set:** the choice and split are random but repeatable. The same folders, seeds, event counts and fractions always pick the same events.
  `training.py` saves them in `<model>_config.json`, and `plot.py` reads them back, so it rebuilds exactly the test events the model never saw.

---

## 4. How to run things (read this first)

### Three places your commands can run

| Where | How you get there | Use it for |
|---|---|---|
| **Login node** | `ssh ...login.rc.fas.harvard.edu` | Editing files, submitting jobs. **Never train here** |
| **Interactive compute node** | `salloc ...` gives you a shell on a compute node; it ends when you log out or time runs out | Short tests, where you watch the output |
| **Batch job** | `sbatch` (or `jobs/submit_train.sh`) queues the job; it runs by itself, and you can log out | Real trainings (minutes to hours) |

### The steps of a study, in order

| Step | Command | Where | Needs a GPU? |
|---|---|---|---|
| 1. Install (once) | section 2 | interactive (`salloc -p test`) | no |
| 2. Quick test, to see that everything works | `training.py --epochs 3`, then `plot.py` (below) | interactive (`salloc -p gpu_test`) | yes |
| 3. Real trainings | `jobs/submit_train.sh` (section 7) | **typed on the login node**; the jobs run as batch jobs on GPU nodes | yes |
| 4. Plots, **after the trainings finish** | `jobs/run_plot.sh` or `plot.py` (section 8) | interactive (`salloc -p test`) or a small batch job | no |
| 5. (optional) Firmware export | `export_hls4ml.py` (section 9) | interactive (`salloc -p test`) | no |

Training and plotting are **separate commands**. Training saves the model to a file; plotting loads that file later.

### Step 2: quick test

```bash
salloc -p gpu_test --gres=gpu:1 -c 4 --mem 32G -t 0:30:00   # get a GPU node for 30 minutes
module load python && source activate tau_nn
cd ~/L1NNTau/merged_training

# a deep set on m_inputs + all Layer-2 fields, 20k events per sample, 3 epochs
python training.py --model_fn deepset --extra_inputs "[0-5]" --pt_regress \
                   --n_sig_events 20000 --n_bkg_events 20000 --n_qcd_events 20000 \
                   --epochs 3 --model_out ~/tau_test/my_first_model.h5

# plot it (the deployed CMSSW NN is added automatically for comparison)
python plot.py --models ~/tau_test/my_first_model.h5 --labels "My first model" --plot_dir ~/tau_test/plots/
```
Look at `~/tau_test/plots/roc.png`. With 3 epochs the curve won't be great.
If this works, go on to section 7 for real trainings.

### Or: the Jupyter notebook

`notebooks/train_and_plot.ipynb` does the same in a notebook.
* Open it on a GPU node: Open OnDemand → Jupyter, partition `gpu` or `gpu_test`, kernel `tau_nn`.
* One-time kernel setup: `module load python && source activate tau_nn && python -m ipykernel install --user --name tau_nn`
* One cell lists every training option and one every plotting option. Edit them, then run the cells top to bottom.
* `data_summary(TRAIN_ARGS)` prints how much data you use: files, events and tau candidates per sample, and per train / val / test split.
* Each training runs `training.py` as a separate process (same as a SLURM job), and the plots show inside the notebook.
* Every run's options are saved as `configs/notebook/<name>.yaml`, so you can also submit them with `jobs/submit_train.sh configs/notebook/*.yaml`.

---

## 5. The models

Choose one with `--model_fn`. Each model takes the (up to) 10 particles of a tau candidate and outputs an ID score
(plus a pT correction with `--pt_regress`).

| `--model_fn` | Big idea | Input shape | In firmware? |
|---|---|---|---|
| `plain_dense_network_firmware` | **The network in the firmware today**, unchanged: dense net on the 80 m_inputs numbers | (80,) | **Yes** |
| `plain_dense_network` | Dense network on all particles flattened into one row; inputs standardized first | (10·F,) | No |
| `deepset` *(default)* | The same small network looks at each particle, then the results are averaged | (10, F) | No |
| `cnn_jet` | CNN on an **η–φ image** of the candidate | (C, grid, grid) | No |
| `cnn_features` | CNN on the **particles × features table** as a picture | (1, 10, F) | No |
| `deepset_cnn_jet` | Deep set on the particles **+** CNN on the η–φ image, combined | [(10, F), (C, grid, grid)] | No |
| `deepset_cnn_features` | Deep set on the particles **+** CNN on the features table, combined | [(10, F), (1, 10, F)] | No |
| `transformer` | Transformer encoder: particles look at each other (self-attention), then averaged | (10, F) | No |
| `transformer_cnn_features` | `deepset_cnn_features` with the transformer in place of the deep set | [(10, F), (1, 10, F)] | No |

F = inputs per particle, C = image channels (section 6).

**What each one does, briefly**
* **Firmware baseline (`plain_dense_network_firmware`).** Exactly the deployed network: 80 inputs → 25 → 25 → 15 → 15 → 10 → ID score + pT correction,
  9-bit weights. By default it's trained with the same recipe as the deployed model: γ = 0.3, pruned to 60 % zero weights, batch 256, 20 epochs, no sample weights. (Learning rate, cuts and the learning-rate schedule follow the general defaults.)
  Use it as the baseline to beat.
* **Plain dense network.** All particles' numbers go into one long list. Every number gets its own weight, so the network knows which slot is which
  (slot 1 = hardest particle) and which slots are empty.
* **Deep set.** A tau candidate is a *set* of particles; their order shouldn't matter. One small network runs on each particle (shared weights), the
  results are averaged over the real particles (empty slots skipped, `--mask_empty`) and the number of particles is added (`--add_count`).
* **Transformer (`transformer`, `transformer_cnn_features`).** Like a deep set, but before averaging, every particle looks at every other
  particle (self-attention) and updates its vector with what it sees. Per block: attention, then a small feed-forward net (Dense `tf_ff` → ReLU → Dense `tf_dim`),
  each added back (element by element) to the particle's vector. Size: `--tf_layers` blocks, `--tf_dim` numbers per particle,
  `--tf_heads` attention heads, `--tf_ff`. Normalization before attention / feed-forward (`--tf_norm`): `none` (default),
  `batch` (BatchNorm: after training a fixed multiply + add, exact on the chip) or `layer` (LayerNorm: standard, but the chip needs 1/√x).
  **Quantized** (default): all Dense layers have 9-bit weights and ReLUs are 9-bit, as in the firmware; the attention products (Q·Kᵀ, scores·V) and the
  running sum are rounded to `ap_fixed<16,6>`, and the attention weights to 16 bits in [0, 1). The softmax is exact, or the firmware's
  lookup-table version with `--tf_softmax table` (section 6, "Firmware emulation"). Empty particle slots get no attention.
  hls4ml can't convert the attention layer (hls4ml 1.1 has no attention layer for Vivado): it needs custom HLS.
* **CNN on the jet image (`cnn_jet`).** The particles are drawn onto an η–φ grid around the seed (`--jet_grid`, default 8×8 cells of 0.1).
  The image has one **channel** per feature: e.g. one grid shows where the pT is, one where the photons are, one the z0 of the charged particles.
  3×3 filters slide over the grid and learn patterns such as "a hard charged particle with photons next to it" (τ → π± π⁰).
* **CNN on the features table (`cnn_features`).** The 10 × F table itself is the picture. Simple, but neighbouring "pixels" aren't physically related.
* **Deep set + CNN.** Uses both views at once.

**Quantization.** `--quantize_w_act` (default on) stores weights and activations with 9 bits, like the firmware. `--no-quantize_w_act` gives a
float version, useful to see how much the 9 bits cost. The firmware baseline is always quantized.

**pT head (`--pt_regress`).** Adds a second output that learns the correction factor `true pT / L1 pT` from real taus.
The total loss is `gamma × ID loss + (1 − gamma) × pT loss` (`--gamma`).

---

## 6. All training options

Run `python training.py -h` for the full list.

**Two ways to give options**
* On the command line: `python training.py --model_fn deepset --extra_inputs "[0-5]" --epochs 20`
* In a **YAML file**: copy `configs/train_template.yaml` (every option with its default and a comment), change what you need, then
  ```bash
  python training.py --config configs/my_run.yaml
  python training.py --config configs/my_run.yaml --epochs 3        # command-line options override the file
  python training.py --config configs/my_run.yaml --dump_config full.yaml   # write every option with its final value
  ```
  Index lists can be written either way: `extra_inputs: "[0-3,5]"` or `extra_inputs: [0, 1, 2, 3, 5]`. A misspelled option name is an error.

### Files

| Option | Default | Meaning |
|---|---|---|
| `--sig_dirs` | the 4 signal folders (section 3) | Signal folders (several, pooled) |
| `--bkg_dir`, `--qcd_dir` | the lab folders (section 3) | MinBias and QCD folders |
| `--n_sig_events`, `--n_bkg_events`, `--n_qcd_events` | `all` | How many events per sample (shuffled with the data seed, first N kept) |
| `--data_seed` | = `--seed` | Seed for the event shuffle and the train/val/test split |
| `--qcd_in_val`, `--qcd_val_frac` | off, 0.2 | Also put QCD in validation: QCD events are split train / val (20% val), never test. Off = all QCD in training |
| `--list_files` | off | Only print which files are read, then stop |
| `--model_out` | a test path | Where to save the trained model (`.h5`); the folder is created if needed |
| `--seed` | 1111 | Random seed for training (and the data, unless `--data_seed` is set). Change it to check how stable a result is |
| `--mlflow` / `--no-mlflow` | on | Log the training to MLflow (section 12) |
| `--mlflow_uri` | `$MLFLOW_TRACKING_URI`, else the lab's `mlruns` folder | Where MLflow stores runs |
| `--mlflow_experiment` | the model folder name (e.g. `study1`) | MLflow experiment = group of runs |

### Model and inputs

| Option | Default | Meaning |
|---|---|---|
| `--model_fn` | `deepset` | Which model (section 5) |
| `--extra_inputs` | none | Add `extra_inputs` fields by index, e.g. `"[0-3,5]"` (Layer-2 fields, section 3) |
| `--unassigned_inputs` | none | Add `unassigned_inputs` fields by index, e.g. `"[0,1,11]"` (Layer-1-only fields) |
| `--split_bits` / `--no-split_bits` | on | Track quality → 3 separate 0/1 inputs; e/γ ID → 6 separate 0/1 inputs. Whenever e/γ ID is used, an "is_endcap" flag is added too (the bits mean different things in barrel and endcap) |
| `--quantize_w_act` / `--no-quantize_w_act` | on | 9-bit weights and activations |
| `--firmware_io_precision` | off | Inputs and outputs in the firmware's number formats (below) |
| `--jet_grid` | 8 | Cells per side of the η–φ image (`cnn_jet`, `deepset_cnn_jet`) |
| `--mask_empty`, `--add_count` | on | Deep sets: skip empty particle slots in the average; add the particle count (`--add_count` also for transformers) |
| `--n_particles` | 10 | Particles per candidate (highest pT first). Up to 10: the NN input `m_inputs` (quantized, bit-exact). More than 10 (e.g. 16): needs the `part_inputs[16][8]` branch (floats). Every slot is quantized with the firmware formulas (pT in 0.25 GeV steps, wrapping above 512 GeV like `input_t`; dEta / dPhi in 1/64 steps from π/720 units), then slots 0–9 are replaced by `m_inputs` itself, and the agreement of the two is printed per file. `extra_inputs` / `unassigned_inputs` use the same slots. The firmware network takes 10 |
| `--tf_layers`, `--tf_dim`, `--tf_heads`, `--tf_ff` | 2, 32, 2, 64 | Transformers: encoder blocks, numbers per particle, attention heads (must divide `tf_dim`), feed-forward size |
| `--tf_norm` | `none` | Transformers: normalization before attention / feed-forward: `none`, `batch` (BatchNorm, exact on the chip) or `layer` (LayerNorm). Models trained before this option used `layer` |
| `--tf_softmax` | `exact` | Transformers: `table` = the firmware's lookup-table softmax (below) |
| `--tf_softmax_exp_table`, `--tf_softmax_inv_table` | `18,5`, `18,8` | Table types `ap_fixed<width,integer>` for `--tf_softmax table`. Set the same types in the firmware |
| `--quantize_dense_out` | off | Every hidden Dense / Conv output rounded to the firmware's `ap_fixed<16,6>` before its ReLU (needs `--quantize_w_act`) |
| `--sigmoid_table` | off | ID score through the firmware's 1024-entry sigmoid table, so training scores equal the CMSSW / firmware ones |
| `--input_norm` | off | Firmware baseline only: add a normalization layer on the raw inputs (**no longer the deployed network**). The other models always normalize: `plain_dense_network` with a StandardScaler (saved as `<name>_scaler.pkl`), deep sets and CNNs with a normalization layer |

**Inputs per particle (F)**

| Block | Size | Option |
|---|---|---|
| m_inputs | 8 | always |
| extra_inputs | 1 per field; track quality 3 and e/γ ID 6 + 1 when split | `--extra_inputs` |
| unassigned_inputs | 1 per field | `--unassigned_inputs` |

So F = 8 (m_inputs only) up to 8 + 14 + 12 = 34 (everything, bits split). For `cnn_jet` the channels are pT + the 5 type flags + every
selected extra / unassigned field (Δη, Δφ decide the cell, they're not channels): 6 up to 32 channels. If two particles fall into
the same cell, pT and the type flags are added; the other channels take the value of the higher-pT particle.

**`--firmware_io_precision` does this** (number formats from the firmware `defines.h` / `tau_nn.cpp` and CMSSW `datatypes.h`):

| What | Firmware format |
|---|---|
| z0 / d_xy / PUPPI weight | PUPPI-word form: z0 in 0.05 cm steps (10 bit); d_xy as an 8-bit code of √\|d0\| (steps of 1/64, sign lost); weight in 1/256 steps |
| Every input | `ap_fixed<16,10>`: steps of 1/64, range ±512 |
| ID score, pT correction | `ap_fixed<16,6>`: steps of 1/1024; the correction is set to 0 if negative |
| Corrected pT | 0.25 GeV steps |

Inputs are rounded during training; outputs are rounded when the model is evaluated (`plot.py`, `predict.py`). The firmware baseline always uses firmware precision.

**Firmware emulation inside the network** (optional; for a model meant to match the chip bit-for-bit). The chip computes every step in
fixed point. What training does for each step:

| Step | On the chip | In training |
|---|---|---|
| Sums inside Dense / Conv layers, residual adds | Exact (fixed-point adds don't round, as long as the sum fits); rounded once to the layer type | Exact; the layer output is rounded (`--quantize_dense_out` for hidden layers; the transformer's running sum always, when quantized) |
| ReLU | `ap_ufixed<9,0>` (rounded, saturated at 1) | `quantized_relu(9)`: the same |
| Output sigmoid | 1024-entry lookup table over [−8, 8) | Exact, or the same table with `--sigmoid_table` |
| Attention softmax | Lookup tables for eˣ and 1/x (hls4ml "stable" softmax) | Exact, or the same tables with `--tf_softmax table` |
| LayerNorm | Needs 1/√x: no hls4ml version exists | Use `--tf_norm none` or `batch` for chip-exact models |

The table options keep the gradients of the exact functions (straight-through), so training works as usual.

*Softmax table types.* `--tf_softmax_exp_table` holds e^(score − max score), which is between 0 and 1, and their sum, which is at most
the number of particles. The integer bits include the sign, so `18,5` holds up to 16 (`18,6` up to 32, for `--n_particles 16`).
It also sets how finely the sum is looked up in the 1/x table: hls4ml's default `18,8` gives 0.25 steps (attention weights can sum to
1.25), while `18,5` gives 1/32 steps (about 0.02).

*Sigmoid table.* `--sigmoid_table` follows official hls4ml: ID logits below −8 give a score of about 0. The copy of `nnet_activation.h` in
the tau firmware (`taus/nn/nnhdrs/.../nnet_utils`) has an `unsigned` table index without the `< 0` check, so there logits below −8 give a
score of about **1**. `training.py` warns when a model produces such logits. Fix before deploying such a model: `int index;` and
`if (index < 0) index = 0;`. The current deployed network never goes below about −3.5, so it isn't affected.

### pT regression and pruning

| Option | Default | Meaning |
|---|---|---|
| `--pt_regress` / `--no-pt_regress` | on for the firmware baseline, off otherwise | Add the pT-correction output |
| `--gamma` | 0.3 firmware baseline, 0.7 otherwise | Weight of the ID loss; the pT loss gets 1 − gamma (− charge_lambda) |
| `--charge_head` | off | Third output: the probability that the tau is positive. Trained on real taus with the true charge −sign(`genpdgid1`) (τ⁻ has pdgId +15); fakes and taus without a known charge get weight 0. Needs the `genpdgid1` branch. Deep sets, CNNs and transformers only |
| `--charge_lambda` | 0 | Weight of the charge loss: total = gamma·ID + lambda·charge + (1 − gamma − lambda)·pT; without `--pt_regress`: (1 − lambda)·ID + lambda·charge |
| `--prune_sparsity` | 0.6 firmware baseline, 0 otherwise | Gradually set this fraction of weights to zero during training (early stopping is off while pruning) |
| `--pt_train_fakes` | off | Also train the pT head on fakes (MinBias + QCD) with target ratio 1, i.e. "no correction". Without it, the pT loss uses real taus only |

### Cuts, split and weights

| Option | Default | Meaning |
|---|---|---|
| `--pt_cut`, `--pt_max` | 10, 9999 | L1 pT window (GeV) |
| `--eta_min`, `--eta_max` | 0, 3.0 | \|η\| window. Barrel: 0–1.5, endcap: 1.5–3.0 |
| `--train_frac`, `--val_frac`, `--test_frac` | 0.56, 0.14, 0.30 | Fractions of events for training / validation / test |
| `--pt_norm` | off | Divide the particle pT and cluster pT inputs by the candidate's L1 pT (makes them fractions) |
| `--pt_weighting` | `none` | `none`: every candidate counts 1, no reweighting (as for the deployed model). `class`: only overall tau/fake balance. `balance`: taus and fakes get equal total weight in every pT bin. `flat`: same, and every pT bin counts equally (more weight at high pT) |

### Training

| Option | Default | Meaning |
|---|---|---|
| `--epochs` | 20 firmware baseline, 55 otherwise | Maximum passes over the data (stops early if validation stops improving for 10 epochs, unless pruning) |
| `--learning_rate` | 9e-4 | Starting learning rate. After 5 epochs without validation improvement it is multiplied by `--lr_factor`, down to `--min_lr` |
| `--min_lr` | 5e-7 | Lowest learning rate the scheduler can reach |
| `--lr_factor` | 0.7 | Each reduction: new learning rate = 0.7 × old one |
| `--optimizer` | `adam` | `adam` (as for the deployed model), `adamw` (Adam with weight decay), or `sgd` (momentum 0.9) |
| `--weight_decay` | 0.004 | `adamw` only: how fast weights shrink each step (biases and normalization layers are not decayed) |
| `--l1_reg` / `--l2_reg` | 0 / 0 | L1 / L2 penalty on the weights of every Dense and Conv layer, added to the loss. 0 = off |
| `--dropout` | 0 | Dropout after the hidden Dense layers (training only; no effect on the trained network or the firmware) |
| `--batch_size` | 256 firmware baseline, 100 otherwise | Candidates per training step |
| `--load` | off | Continue training `--model_out`; the result is saved as `<name>_cont.h5` |

### What training produces

| File | Contents |
|---|---|
| `<name>.h5` | The trained model |
| `<name>_config.json` | All settings of this training (files, inputs, cuts, split). **Keep it next to the model**: `plot.py`, `predict.py` and `export_hls4ml.py` need it |
| `<name>_scaler.pkl` | Input scaler (only `plain_dense_network`) |

The log shows the selected files, the list of inputs per particle, how many candidates passed the cuts (`Nsig, Nbkg`), the model
layout, loss / accuracy / AUC per epoch for training and validation (`val_...`), and at the end the unweighted validation ROC AUC.
Everything is also logged to MLflow (section 12).

---

## 7. Running many trainings on SLURM

The `jobs/` folder lets you write one line per training and submit them all at once.
You type these commands **on the login node**, with no `salloc` needed. Each line becomes its own batch job that SLURM runs on a GPU node.
You can log out while they run.

**1. Edit `jobs/settings.sh` once.** Set the three sample folders, the model and plot folders, the environment name, and the SLURM resources.
Any setting can also be changed for one submission on the command line, e.g. `PARTITION=gpu_test TIME=0-01:00 jobs/submit_train.sh ...`.
(The notebook has the same choices in `SLURM_ARGS`.)

| Use | `PARTITION` | `GPUS` | `CPUS` | `MEM` | `TIME` |
|---|---|---|---|---|---|
| Quick test (few files / epochs) | `gpu_test` (max 12 h, max 2 jobs) | 1 | 4 | `16G` | `0-01:00` |
| Normal training (all files), **default** | `gpu` | 1 | 4 | `32G` | `0-04:00` |
| Big inputs (CNN, many channels / grid) | `gpu` | 1 | 8 | `64G` | `0-12:00` |
| No GPU (much slower) | `shared` | 0 | 8 | `32G` | `1-00:00` |

Training uses one GPU, so `GPUS` > 1 only wastes your share. Each job reads all selected files and builds the inputs in memory
(a few GB for the full samples), so 32G leaves room. `gpu_requeue` often starts sooner, but a job there can be stopped and
restarted from scratch. Partition limits: [FASRC "Running jobs"](https://docs.rc.fas.harvard.edu/kb/running-jobs).

**2. Write your trainings in a job list**, e.g. `jobs/train_jobs.txt`:
```
# <name>              <training.py options>
firmware_baseline     --model_fn plain_dense_network_firmware
deepset_m             --model_fn deepset --pt_regress
deepset_m_extra       --model_fn deepset --pt_regress --extra_inputs "[0-5]"
cnn_jet_m_extra       --model_fn cnn_jet --pt_regress --extra_inputs "[0-5]"
```
* `<name>` must be unique; the model is saved as `$MODEL_DIR/<name>.h5`.
* The sample folders and `--model_out` are added for you.
* `#` starts a comment.

**Or use YAML configs instead of a list**: one file per training, the job name is the file name.
```bash
mkdir -p configs/study1
cp configs/train_template.yaml configs/study1/deepset_extra.yaml    # edit it; repeat for each training
jobs/submit_train.sh configs/study1/*.yaml
```
The sample folders come from `settings.sh` unless the YAML file sets them; the model is always saved as `$MODEL_DIR/<file name>.h5`.
A job-list line can also point to a config: `my_run  --config configs/my_run.yaml --epochs 50`.

**3. Check, then submit**
```bash
cd ~/L1NNTau
DRY_RUN=1 jobs/submit_train.sh                # prints the commands, submits nothing
jobs/submit_train.sh                          # submits one GPU job per line of jobs/train_jobs.txt (the default list)
jobs/submit_train.sh jobs/my_other_list.txt   # submits a different list
jobs/submit_train.sh configs/study1/*.yaml    # submits one job per YAML config
```

**4. Follow the jobs**
```bash
squeue -u $USER                               # running / waiting jobs
tail -f logs/tau_train_<jobid>_<line>.out     # log of one job (<line> = line number in the list)
sacct -j <jobid> --format=JobID,State,Elapsed # finished jobs
```

---

## 8. Making plots

`plot.py` runs the models on the **test set**, the events no model was trained on, and adds the NN that runs in CMSSW today
("CMSSW NN (deployed)", from the `chargedIso` and `ptcorr` branches) as a baseline.
Run it **after the trainings have finished**; it only needs the saved model files and no GPU. Use an interactive CPU node:
```bash
salloc -p test -c 2 --mem 16G -t 0:30:00
cd ~/L1NNTau
```
or send it as a small batch job (see the comment at the top of `jobs/run_plot.sh`).

**From a plot list** (easiest). Write `jobs/plot_list.txt` with one model per line, `<name> ; <legend label>`:
```
firmware_baseline   ; Firmware network (retrained)
deepset_m_extra     ; Deep set (+ Layer-2 fields)
```
then
```bash
jobs/run_plot.sh                                  # plots go to $PLOT_DIR/plot_list/
jobs/run_plot.sh jobs/plot_list.txt --pt_cut 30   # extra options go to plot.py
```

**Directly**
```bash
cd merged_training
python plot.py --plot_dir ../plots/ --models model_a.h5 model_b.h5 --labels "Model A" "Model B"
```

| Option | Default | Meaning |
|---|---|---|
| `--models`, `--labels` | – | Model files and their legend names (same number of each) |
| `--plot_dir` | `../plots/` | Output folder |
| `--cmssw_baseline` / `--no-cmssw_baseline` | on | Add the deployed CMSSW NN |
| `--sig_dirs`, `--bkg_dir`, `--n_sig_events`, `--n_bkg_events` | from the first model | Test data (the test split of those events). Using part of MinBias scales the rate correctly |
| `--charge_cone` | 0.1 | ΔR of the cone whose summed charge gives the tau charge in `efficiency_ditau_cone.png` |
| `--turnon_region` | 20 60 | True-pT range (GeV) of the "highest turn-on efficiency" working point; also shown in the legends |
| `--two_region_P` | 30 40 50 60 | pT-dependent score cut: switch points P (L1 pT, GeV) to scan |
| `--two_region_metric` | `overall` | What the pT-dependent cut maximizes: `overall` (single-τ efficiency, all taus), `plateau` (efficiency for true pT > `--plateau_gen_pt`), `turnon` (lowest turn-on) |
| `--two_region_score_step` | 0.05 | Score-cut steps of that scan (s_high ≤ s_low). The single-cut working points are also tried, so it's never worse than them |
| `--pt_cut`, `--pt_max`, `--eta_min`, `--eta_max` | from the first model; \|η\| at most **2.1** | Cuts for the test set. **All models are evaluated with these cuts**, and the rates count only candidates inside them. `eta_max` defaults to the first model's value but at most 2.1 (endcap = 1.5–2.1 in every region plot); pass `--eta_max 3.0` for the old range. A warning is printed when a model was trained on a smaller range (e.g. barrel-only), and the cuts are printed at the start |
| `--train_frac`, `--val_frac`, `--test_frac`, `--seed`, `--data_seed` | from the first model | Must match training, otherwise test events may have been used in training (a warning is printed) |
| `--n_minbias_events` | counted from the files | Total number of MinBias events, if the files have no `ntuple/tree` |
| `--linewidth` | 2.5 | Thickness of all curves |
| `--rate_pt_cuts` | 35 75 | Extra rows of `rate_vs_eff.png` (cuts on the corrected pT, GeV); the training pT cut is always the first row |
| `--ditau_rate` | 28 | Di-τ rate (kHz) of the stars on the rate maps and of every model's working points |
| `--turnon_frac`, `--plateau_gen_pt` | 0.80, 80 | Turn-on: the gen pT where efficiency reaches 80% of the plateau |
| `--turnon_method` | `fit` | `fit`: fit efficiency vs gen pT with an error function, plateau × ½[1 + erf((pT − μ)/(√2σ))], and take the 80% point from the fit (smooth, no bin-to-bin jumps). `crossing`: the first 2-GeV bin reaching 80% of the efficiency above `--plateau_gen_pt` (used as fallback when the fit fails) |
| `--linear_max_pt`, `--linear_metric` | 20, `overall` | Linear ID cut: score > a − b·L1 pT and L1 pT > x. a and b are scanned; x is set by the 28 kHz rate and may be at most `linear_max_pt`. Best by `overall` / `plateau` / `turnon` |
| `--linear_a_step`, `--linear_b_step`, `--linear_max_slope` | 0.05, 0.0025, 0.04 | Scan of a (0–2) and b (0 to the max slope, per GeV) |
| `--eff_gen_pt` | 60 | Efficiency vs η uses true taus with gen pT above this (GeV) |
| `--map_pt_max` | 100 | Top of the rate maps' pT axis (GeV) |

**pT cuts** use each model's NN-corrected pT; models without a pT output use the raw L1 pT (marked "(raw pT)" in the
legend), and the deployed NN uses its own corrected pT (`ptcorr`).

**Outputs** (all / barrel / endcap side by side when the |η| range crosses 1.5; legends outside the panels)

| File | Shows |
|---|---|
| `roc.png` | ROC curve: fraction of taus kept vs fraction of fakes kept, for every score cut. Up-left is better; AUC in the legend (0.5 = random, 1 = perfect) |
| `rate_vs_eff.png` | Single-τ trigger rate (kHz) vs tau efficiency; one row per corrected-pT cut. Down-right is better. An event fires if any of its candidates passes; efficiency = taus passing / all test taus of the region |
| `pt_response.png` | pT / true pT for taus: raw L1, the deployed CMSSW correction, and each model with a pT head. Peak at 1 and narrow = good |
| `pt_distribution.png` | True (gen) pT, filled grey, and each NN's corrected pT. Closer to the grey = better |
| `rate_maps.png` | Di-τ rate (MinBias events with ≥ 2 candidates passing) vs min NN score and min pT, one map per model. Stars: the pT cut giving 28 kHz at each score cut; ○ / □: the model's two working points |
| `rate_map_stars_gen.png` | The same 28 kHz lines with the **equivalent gen-pT threshold** on the y axis (gen pT where each cut pair's efficiency reaches 80% of plateau, from the error-function fit). Same truth for every model, so pT calibration can't move a line. Lower = better |
| `rate_line_vs_cmssw.csv` | Each model's 28 kHz line minus the deployed NN's at the same score cuts, in corrected pT and in gen pT (negative = below). Also printed |
| `rate_map_stars.png` | The 28 kHz stars of all models together. Lower stars = lower pT thresholds at the same rate (compare pT heights; score values aren't comparable between models) |
| `efficiency_max_eff.png` | Efficiency vs true pT (turn-on) and vs true η (true pT > 60 GeV), each model at **its own** 28 kHz working point with the most taus passing. Same rate for every model, so the comparison is fair. Denominator = every true tau, also those without an L1 candidate; 68% Clopper-Pearson error bars |
| `efficiency_turnon.png` | The same, each model at its 28 kHz working point whose turn-on reaches 80% of its plateau at the lowest true pT |
| `ditau_map_sum_reco.png`, `ditau_map_sum_gen.png` | 28 kHz di-τ lines for a cut on the **sum** of the two candidates' NN scores (x) and both L1 pT > y. `reco`: y = the lower corrected L1 pT; `gen`: y = the subleading gen pT where the **di-τ** efficiency reaches 80% of its plateau. Square = each model's lowest di-τ turn-on |
| `ditau_map_min_reco.png`, `ditau_map_min_gen.png` | The same for a cut on the **min** of the two scores (both > x; the reco version equals `rate_map_stars.png`) |
| `efficiency_regions.png` | Single-τ efficiency vs gen pT, barrel (\|η\| < 1.5) and endcap (1.5–2.1) separately, at the highest-efficiency and lowest-turn-on working points |
| `efficiency_regions_ditau.png` | Di-τ efficiency (both pass, lowest-turn-on point) vs subleading gen pT, barrel / endcap: rows = both taus in the region, or the subleading tau in the region |
| `efficiency_ditau_linear.png` | Di-τ efficiency (3 charge rows) with each model at its best **linear ID cut** (also a row of `efficiency_working_points.png`) |
| `efficiency_ditau.png` | **Di-τ** efficiency: both true taus of an event pass the same cuts (each model at its lowest-turn-on 28 kHz point). Left: vs the **subleading** tau's true pT (the softer tau is the one that fails). Right: vs true η with both taus above 60 GeV, η of **both** taus filled (2 entries per event). Rows: no charge requirement; **opposite charges**; **same charges**, all with the same cuts (legend: di-τ rate without and with each charge requirement). A tau with charge 0 (no charged particle in its cone) counts in neither charge row. Tau charge = charge of the highest-pT charged particle in the cone (= the seed's charge when the seed is charged; the firmware takes the tau charge from the seed). Denominator = signal events with 2 true taus in the η range |
| `efficiency_working_points.png` | **Single-τ** efficiency (vs true pT, and vs η for true pT > 60 GeV), one row per way of choosing each model's cuts, all at the 28 kHz di-τ rate: **highest efficiency** (all taus); **lowest turn-on**; **highest plateau** (most taus with true pT > 80 GeV); **highest turn-on efficiency** (most taus with true pT in `--turnon_region`, default 20–60 GeV); **pT-dependent score cut** (score > s_low below L1 pT P, > s_high above it, plus one L1 pT cut x that sets the rate; scanned together, best by `--two_region_metric`). Every panel has the No NN curve |
| `efficiency_ditau_cone.png` | Same as `efficiency_ditau.png`, but tau charge = sign of the summed charge of the charged particles within ΔR < `--charge_cone` (0.1) of the seed |
| **vs reco pT** (all single-τ and di-τ efficiency plots) | An extra column: efficiency vs the **corrected L1 pT** (the regression output the trigger cuts on), for taus with an L1 candidate (di-τ: the lower of the two). The pT cut is a sharp step there, so any loss above it comes from the score cut. The No NN curve is 1 there by construction |
| `efficiency_no_nn.png` | Efficiency with **no NN** (the tau has an L1 candidate in the training pT / η selection; no score or pT cut), single τ and di-τ. The same "No NN" curve is in every efficiency plot: the most any NN can reach |
| `<label>_test.npz` | Each model's test-set outputs, for your own plots: `id_score`, `corrected_pt`, `reco_pt`, `ptcorr_cmssw`, `gen_pt`, `gen_eta`, `eta`, `label`, `event_id` |

Load the `.npz` in Python with `z = np.load("Model_A_test.npz"); z["id_score"]`.

To put a model's outputs next to the full ntuples (as a ROOT friend tree + `.npz`), use `predict.py`; see the comment at the top of that file.

---

## 9. Exporting a model to firmware (hls4ml)

[hls4ml](https://fastmachinelearning.org/hls4ml/) turns a trained Keras / QKeras model into C++ that an FPGA tool (Vitis HLS) can synthesize.

**Which models can replace the one in the trigger today?** Only `plain_dense_network_firmware` (without `--pt_norm` / `--input_norm`).
It has exactly the same layout as the firmware and CMSSW network: 80 inputs, ID score + pT correction, and the same 9-bit types.

| Model | Can hls4ml convert it? | Drop-in for the current firmware? |
|---|---|---|
| `plain_dense_network_firmware` | Yes | **Yes** (new weights only) |
| `plain_dense_network` (quantized) | Yes | No: different layout and inputs |
| `deepset`, `deepset_cnn_*` | Only with `--no-mask_empty` (the masked average is a custom layer) | No: new firmware block |
| `cnn_*` | Yes | No: new firmware block |
| `transformer`, `transformer_cnn_features` | No (custom quantized attention layer) | No: new firmware block |
| Anything using `extra_inputs` / `unassigned_inputs` | Yes | No: the tau board would also need those inputs (Layer-1-only fields don't reach it at all) |

**Export**
```bash
pip install hls4ml                     # once, inside tau_nn (tested with hls4ml 1.3.0)
cd merged_training
python export_hls4ml.py --model $MODEL_DIR/firmware_baseline.h5 --out_dir ../hls/firmware_baseline --compare
```
* This writes an hls4ml project; the generated C++ (weights, layer types) is in `../hls/firmware_baseline/firmware/`.
* `--compare` runs Keras and the C++ version on the model's test set; ID-score differences should be about 0.005 or less.
* This step only needs `g++`, so it runs on any FASRC node.
* `--build` goes one step further: it runs **Vitis HLS**, AMD/Xilinx's FPGA tool, to turn the C++ into an actual FPGA design and report how much of the chip it uses and how fast it is.
  Vitis HLS is a large separate install that is normally **not** on FASRC; it lives on the firmware group's machines. You don't need `--build` for training studies.

**After that.** Getting new weights into the trigger is done together with the firmware / CMSSW people:
* **Firmware:** the correlator tau firmware includes the network as C++ headers (`weights/*.h`, `defines.h`, parameters), which get replaced and re-synthesized.
* **CMSSW:** recent releases (e.g. 17_0_0_pre5) load the network as a separate compiled package (see `cms-hls4ml/NNPuppiTauModel`), selected with the producer's `tauModelPath` setting.

Ask your supervisor before going down this path.

---

## 10. Troubleshooting

| Message | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'hist'` (or another package) | Environment incomplete | `pip install hist`, or recreate the environment from `environment.yml` |
| `module 'mplhep...' has no attribute 'lumitext'` | mplhep ≥ 1.0 | `pip install "mplhep<1.0"` |
| `Unable to register cuDNN factory`, `Could not find TensorRT` | TensorFlow info messages | Harmless |
| `... doesn't have the new branch layout` | Old ntuples (with `ecal_shape` etc.) | Use ntuples made with the CMSSW 17 ntuplizer |
| `Signal: asked for N events, only M available -> using all` | `--n_*_events` larger than the sample | Nothing to fix: all events are used |
| `ValueError: plain_dense_network_firmware is the deployed firmware network ...` | Options that would change the baseline | Remove the listed options, or use another model |
| `ValueError: No signal candidates pass the cuts ...` | Cuts too tight or too few files | Loosen `--pt_cut` / \|η\| range, or select more files |
| `..._config.json not found` | Model trained with old code, or the json was moved | Retrain, and keep the json next to the `.h5` |
| `WARNING: the ID score is constant ...` | The ID output stopped learning (seen with the firmware network + pT head on small samples) | Use a higher `--gamma` (e.g. 0.9) or more files |
| ROC curve has long straight segments | Many candidates get exactly the same score (the 9-bit network saturates) | Known effect of the firmware network; see `--input_norm` / `--pt_norm` |
| Job finished instantly / `FAILED` in `sacct` | Error in the training | Read `logs/tau_train_<jobid>_<line>.out` |

---

## 11. Glossary

| Term | Meaning |
|---|---|
| **τh** | Tau lepton that decays into hadrons (1 or 3 charged pions + neutral pions) |
| **L1 trigger** | First, hardware-based selection stage of CMS; decides in microseconds which collisions to keep |
| **Layer 1 / Layer 2** | Stages of the L1 correlator: Layer 1 builds PF/PUPPI particles, Layer 2 (where the tau board sits) only receives each particle's 64-bit PUPPI word |
| **PUPPI / particle flow** | L1 reconstruction of individual particles; a tau candidate is built from up to 10 of them |
| **MinBias** | Ordinary collisions with no special process; they set the trigger rate |
| **QCD** | Collisions producing quark/gluon jets; the main source of fake taus |
| **Pileup (PU 200)** | ~200 simultaneous collisions per bunch crossing at the HL-LHC |
| **pT, η, φ** | Transverse momentum; pseudorapidity (angle from the beam, \|η\| < 1.5 = barrel); azimuthal angle |
| **ΔR** | Distance in η–φ, used to match an L1 candidate to the true tau |
| **Channel** | One grid of an image that shows one quantity (like the red, green and blue grids of a photo) |
| **Epoch** | One pass over all training data |
| **Validation set** | Data used during training to decide when to stop; **test set** = data used only for the final plots |
| **ROC / AUC** | Curve of tau efficiency vs fake rate over all score cuts; area under it (1 = perfect) |
| **Quantization** | Storing numbers with few bits (here 9) so the network fits an FPGA; values are rounded and capped |
| **Pruning** | Setting a fraction of the weights to exactly zero, so the FPGA needs fewer multipliers |
| **hls4ml** | Tool that converts neural networks into FPGA firmware |

---

## 12. Tracking all trainings (MLflow)

Every training (notebook, terminal or SLURM) is logged automatically as one **MLflow run**, so you don't have to read config files.

| What is logged | Examples |
|---|---|
| Options (params) | every training option: model, inputs, cuts, optimizer, learning rate, ... |
| Curves per epoch (metrics) | `loss`, `val_loss`, `id_loss`, `pt_loss`, `lr`, Keras AUC (weighted) |
| Results (metrics) | `val_roc_auc` (unweighted, tau vs MinBias), `best_val_loss`, `best_epoch`, `epochs_run`, `train_time_min`, candidate counts |
| Files (artifacts) | the model `.h5`, its `_config.json` (and scaler) |
| Tags | user, node, SLURM job id and partition, model path |

* **Where:** one shared folder, `/n/holystore01/LABS/iaifi_lab/Lab/phlab-l1nntau/mlruns` (`MLFLOW_TRACKING_URI` in `jobs/settings.sh`).
* **Grouping:** runs are grouped into **experiments**; by default the experiment is the model folder name, so a study in
  `models/<user>/study1` is the experiment `study1`, and notebook runs are `notebook`. Set `--mlflow_experiment` to choose.
* **Crashes:** a run that crashes is marked `FAILED`; one that is still training shows `RUNNING`.
* **Install (once):** `pip install "mlflow>=2.17,<3"` in the `tau_nn` environment. Without it, training still works and prints a warning.

**Rank by trigger performance:** `score_runs("<experiment>")` in the notebook (or `python score_runs.py --experiment <name>`)
scores every finished run on the **test** split once and stores `test_roc_auc`, `test_id_loss`, `eff_28kHz`, `turnon80_28kHz` (80% of plateau, error-function fit; was `turnon95_28kHz` before, rescore older runs),
`pt_median`, `pt_resolution` in MLflow; then `runs_table("<experiment>", sort_by="eff_28kHz")`. Runs already scored are skipped.

**Look at the runs**
* **Table in the notebook** (section 6): `runs_table()` shows one row per run, best first, with only the options that differ between runs.
* **Web page** (curves, several runs on one plot, sorting, filtering):
  ```bash
  salloc -p test -c 2 --mem 4G -t 0-04:00     # a compute node (not the login node)
  cd ~/L1NNTau && jobs/mlflow_ui.sh            # prints an ssh command
  ```
  Run the printed `ssh -NL ...` command on your laptop, then open `http://localhost:<port>`.

