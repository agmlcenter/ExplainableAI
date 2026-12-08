# BridgeXAI

<p align="center">
  <img src="docs/overview.png" alt="BridgeXAI overview" width="900"/>
</p>

**Where Black-box Drug–Target Interaction Prediction Models Look: Cross-Method Explainability**

Post-hoc interpretability audit of the [BridgeDPI](https://github.com/enai4bio/BridgeDPI)
architecture on the **Gao** (BindingDB), **Human**, and **_C. elegans_** DTI benchmarks.

This repository holds **source code only**. Raw datasets, preprocessed pickles and
trained checkpoints are not bundled — you download the data, preprocess it, and
train locally with the commands below.

> Explainability here is treated as **model criticism**, not as a substitute for
> structural or experimental ground truth. Words like *important*, *supportive*
> and *suppressive* describe the effect of a feature on the analysed model's
> output, nothing more.

---

## Contents

1. [What this code produces](#what-this-code-produces)
2. [Two architectures, and why it matters](#two-architectures-and-why-it-matters)
3. [Install](#install)
4. [Get the datasets](#get-the-datasets)
5. [Preprocess](#preprocess)
6. [Train](#train)
7. [Run every analysis](#run-every-analysis)
8. [Running one analysis by hand](#running-one-analysis-by-hand)
9. [Rebuilding the manuscript figures](#rebuilding-the-manuscript-figures)
10. [Which script produces which result](#which-script-produces-which-result)
11. [How results are aggregated](#how-results-are-aggregated)
12. [Repository layout](#repository-layout)
13. [Troubleshooting](#troubleshooting)
14. [Citation](#citation)
15. [License](#license)

---

## What this code produces

- BridgeDPI-style `DTI_Bridge` training and evaluation, with a seed you control.
- Attributions by **Integrated Gradients, plain saliency, LRP, SmoothGrad and
  SmoothGrad-IG**, plus **occlusion ablation**, at four depths of the network:
  raw inputs, bridge-node similarity, GCN input, GCN output.
- **Strict-intersection consensus** sets (a feature is kept only when the
  occlusion ranking and all five attribution rankings agree), and a joint-ablation
  test of whether those sets actually matter to the prediction.
- An **architecture comparison** that re-runs every analysis on both fusion
  variants at three seeds and classifies each claim as *robust*,
  *architecture-dependent* or *seed-unstable*.

Everything in the paper except the two schematic diagrams (Figs. 1 and 3) comes
out of these scripts.

---

## Two architectures, and why it matters

BridgeDPI combines the protein and drug GCN outputs with an **element-wise
product**. The paper's analyses are run on a **concatenation** variant. Both are
implemented, and every script takes `--fusion`:

| `--fusion` | Meaning |
|---|---|
| `mul` | the original BridgeDPI element-wise product |
| `cat` | the modified concatenation variant analysed in the paper (**default**) |

This is not cosmetic. Under the product, zeroing either side zeroes the product,
so "remove the protein" and "remove the drug" are the *same* intervention and
leave-one-side ablation cannot say anything about modality asymmetry. That is why
the concatenation variant exists, and why Section 4.1 reports both.

**`--fusion` must match how the checkpoint was trained.** A mismatch surfaces as
a `size mismatch` error when the state dict is loaded.

---

## Install

```bash
python -m venv .venv
# Windows:        .venv\Scripts\activate
# Linux / macOS:  source .venv/bin/activate

pip install -r requirements.txt
```

- Python **3.9–3.10** works best with the pinned dependencies.
- A CUDA GPU is strongly recommended. Training all 36 configurations on CPU is
  not practical; the XAI analyses will run on CPU but slowly.
- If RDKit fails via pip: `conda install -c conda-forge rdkit`.
- Captum is required for IG and LRP.

Check the install:

```bash
python -c "import torch, rdkit, captum; print(torch.__version__, torch.cuda.is_available())"
```

---

## Get the datasets

The same three benchmarks BridgeDPI uses. They are **not** in this repository.

| Dataset | What it is | Source |
|---|---|---|
| **Gao** | BindingDB IC50 subset (100 nM / 10 000 nM thresholds), cold-drug test split | [IBM InterpretableDTIP](https://github.com/IBM/InterpretableDTIP) |
| **Human** | Balanced human compound–protein pairs | [Tsubaki CPI_prediction](https://github.com/masashitsubaki/CPI_prediction) |
| **_C. elegans_** | Balanced worm compound–protein pairs | [Tsubaki CPI_prediction](https://github.com/masashitsubaki/CPI_prediction) |

Place them under `datasets/`:

```
datasets/
├── Gao/data/{train,dev,test}/…          # IBM InterpretableDTIP layout
└── Tsubaki/dataset/
    ├── human/original/data.txt          # SMILES <sep> protein <sep> label
    └── celegans/original/data.txt
```

---

## Preprocess

Protein sequences are truncated to 1024, drugs to 128, following BridgeDPI.

```bash
python main.py preprocess --dataset gao \
  --data-path datasets/Gao/data --out-dir preprocessed

python main.py preprocess --dataset human \
  --data-path datasets/Tsubaki/dataset/human/original/data.txt \
  --out-dir preprocessed --valid-size 0.1 --test-size 0.1 --split-seed 1

python main.py preprocess --dataset celegans \
  --data-path datasets/Tsubaki/dataset/celegans/original/data.txt \
  --out-dir preprocessed --valid-size 0.1 --test-size 0.1 --split-seed 1
```

This writes `preprocessed/preprocessed_<dataset>_withbitinfo.pkl`.

**Use 80/10/10 for Human and _C. elegans_.** The defaults are `--valid-size 0.2
--test-size 0.0`, which leaves no test fold, and early stopping then selects the
checkpoint on the only held-out fold there is — so anything reported from it is
measured on the fold that chose the model. With `--test-size 0.1`, validation
drives early stopping and everything reported comes from a partition that never
touched checkpoint selection. Gao already ships proper partitions and is
unaffected by these flags.

`--split-seed` fixes the split. It is separate from the training `--seed`: the
split is decided once, at preprocessing, so all architectures and seeds compare
on the same data.

Verify before going further:

```bash
python check_preprocessed.py
```

It prints, per dataset, whether the pickle has a non-empty test fold and whether
the *k*-mer vocabulary was stored. Both must be true — without the vocabulary the
consensus tables can only report integer indices, not the *k*-mer strings.

---

## Train

```bash
bash step1_train_all.sh
```

36 runs: 3 datasets × 2 fusions (`mul`, `cat`) × 2 bridge settings (64 nodes,
0 = module removed) × 3 seeds. Checkpoints land in
`Models/<dataset>_<fusion>_n<nodes>_s<seed>_<auc>.pkl` and logs in `logs/`.

**It is resumable.** A configuration whose checkpoint already exists is skipped,
so Ctrl+C and re-run costs nothing. Edit `SEEDS` and `DATASETS` at the top of the
script to cut the job down — but never drop the `mul` / `n64` configuration, which
is the original architecture the comparison is built on.

Hyperparameters follow the paper: Adam, lr `1e-3`, weight decay `1e-3`, batch 512,
100 epochs, patience 30, 64 bridge nodes, dropout 0.5.

A single run, if you prefer:

```bash
python main.py train --dataset celegans \
  --preprocessed preprocessed/preprocessed_celegans_withbitinfo.pkl \
  --fusion cat --node-num 64 --seed 1 \
  --save-path Models/celegans_cat_n64_s1

python main.py eval --dataset celegans \
  --preprocessed preprocessed/preprocessed_celegans_withbitinfo.pkl \
  --checkpoint Models/celegans_cat_n64_s1_994.pkl --fusion cat
```

Then collect Table 2:

```bash
python collect_table2.py
```

---

## Run every analysis

```bash
bash run_everything.sh
```

One command for every result in the paper except the training. It runs about 50
steps across eight sections:

| Section | What it does |
|---|---|
| **A** | preprocessing check, dataset statistics (Table 1, Fig. 2 inputs) |
| **B** | evaluation and the four layer-wise analyses per dataset (Figs. 4–7, Tables 5–6) |
| **C** | consensus validation by joint ablation (Table 7) |
| **D** | per-molecule AtomFin export |
| **E** | fingerprint → fragment mapping and frequency-adjusted ranking |
| **F** | cross-dataset intersections |
| **G** | Table 2 collection |
| **H** | the architecture comparison, and every analysis re-run with `--fusion mul` |

Useful flags:

```bash
bash run_everything.sh              # run, or resume after a stop
bash run_everything.sh --list       # what is finished, what is pending
bash run_everything.sh --redo NAME  # force one step to rerun
bash run_everything.sh --fresh      # ignore all markers, redo everything
```

**It is resumable and it does not stop at the first error.** Each step drops a
marker in `.done/` on success and is skipped next time; each step is logged
separately and you get a PASS/FAIL table at the end, so one pass tells you
everything that is broken rather than one thing at a time.

Settings at the top of the script: `SAMPLE=256` (lower to 128 or 64 if you run out
of GPU memory), `RUNS=3`, `FUSION=cat`, and `CKPT_GAO` / `CKPT_HUMAN` /
`CKPT_CELEGANS` if checkpoint auto-detection picks the wrong file.

Section H is skipped until the `*_mul_n64_*` checkpoints exist, so train first.

The run produces `report_<date>.zip`:

```
report_.../
├── SUMMARY.txt    # PASS/FAIL for every command
├── logs/          # full output of each command
├── results/       # every JSON result
├── figures/       # every figure, as PNG
└── env/           # package versions, split sizes, checkpoint listing
```

---

## Running one analysis by hand

```bash
python run_xai.py --dataset human \
  --preprocessed preprocessed/preprocessed_human_withbitinfo.pkl \
  --checkpoint Models/human_cat_n64_s1_990.pkl \
  --fusion cat --analysis gcn-output --sample-size 256 --runs 3
```

| `--analysis` | Layer | Paper item |
|---|---|---|
| `eval` | — | performance metrics only |
| `bridge` | bridge-node cosine scaffold | Fig. 4 |
| `gcn-edge` | GCN input adjacency, per-edge IG + top-*K* removal | Fig. 5, Table 4 |
| `gcn-output` | 128-d protein/drug latents after message passing | Fig. 6 |
| `gcn-input` | concatenated protein / drug / bridge node tensor | Fig. 7 |
| `raw` | raw inputs; pick with `--feature aminoCtr\|atomFin\|aminoSeq\|atomFea` | Tables 5–6 |
| `protein-emb` | amino-acid / position consensus | Table 5 |
| `atom-fea` | atom graph-feature channels | Table 6 |

Other flags worth knowing: `--sample-size` (stratified subsample size, default
256), `--runs` (repetitions, default 5 — **the paper uses 3**), `--ig-baseline
zero|average`, `--edge-topk 8 16 32 64`, `--node-num 0` to analyse a
bridge-free model, `--no-metrics` to skip the full-split evaluation pass.

To save every figure instead of opening a window:

```bash
export BRIDGEXAI_SAVE_FIGS=1
export BRIDGEXAI_FIG_DIR=results/figures      # optional, this is the default
```

Files are named `<dataset>_<analysis>_<fusion>_<index>.png`. The fusion is part of
the name on purpose: without it a `mul` run silently overwrites the `cat` figures.

The standalone analyses take the same `--dataset / --preprocessed / --checkpoint /
--fusion` arguments:

```bash
python dataset_stats.py           --dataset gao --plot
python consensus_validation.py    --dataset gao --checkpoint … --feature aminoCtr
python export_atomfin_per_molecule.py --dataset gao --checkpoint …
python Raw_afin.py                                     # fingerprint → fragments
python fragment_frequency.py      --dataset gao --min-heavy-atoms 3
python cross_dataset_intersection.py
python architecture_comparison.py --dataset gao --runs 3
python collect_table2.py
```

---

## Rebuilding the manuscript figures

The analyses emit one PNG per panel. Two scripts compose them into the figures as
they appear in the paper — cropping the stamped matplotlib titles, re-titling with
the manuscript's dataset names, and adding panel letters. Nothing inside the axes
is altered.

```bash
python make_figure2.py                       # -> figures_paper/2.png
python make_figures4to7.py --arch cat        # -> figures_paper/4.png .. 7.png
python make_figures4to7.py --arch mul --out-dir figures_paper_mul
```

`make_figure2.py` draws from `results/dataset_stats_*.json` rather than stitching
PNGs, so the type size and lettering are set directly. `make_figures4to7.py`
composes `results/figures/*`; `--arch` selects which architecture's panels are
used, and **`cat` and `mul` panels must never be mixed inside one composite**.

Both accept `--results` / `--figures` and `--out-dir` if your directories differ.
Requires Pillow and numpy; they run in a few seconds.

---

## Which script produces which result

Numbering follows the revised manuscript.

| Paper item | Producer |
|---|---|
| Table 1 — dataset statistics | `dataset_stats.py --plot` |
| Table 2 — performance, 12 configurations | `step1_train_all.sh` → `collect_table2.py` |
| Table 3 — hyperparameters | static text, no run |
| Table 4 — top-*K* bridge-edge removal | `run_xai.py --analysis gcn-edge` |
| Tables 5–6 — consensus features, protein / drug | `run_xai.py --analysis raw`, `--analysis protein-emb`, `--analysis atom-fea`, `export_atomfin_per_molecule.py` → `Raw_afin.py` |
| Table 7 — consensus validation by joint ablation | `consensus_validation.py` |
| Fig. 2 — amino-acid / atom frequencies | `dataset_stats.py --plot` → `make_figure2.py` |
| Fig. 4 — bridge cosine scaffold | `run_xai.py --analysis bridge` → `make_figures4to7.py` |
| Fig. 5 — edge attribution + top-*K* | `run_xai.py --analysis gcn-edge` → `make_figures4to7.py` |
| Fig. 6 — GCN output | `run_xai.py --analysis gcn-output` → `make_figures4to7.py` |
| Fig. 7 — GCN input | `run_xai.py --analysis gcn-input` → `make_figures4to7.py` |
| §4.1 — original vs modified, performance | `collect_table2.py` |
| §4.1 — original vs modified, *explanations* | `architecture_comparison.py` |
| §4.5 — frequency-adjusted fragments | `fragment_frequency.py` |
| Supp. Table S1 — full architecture comparison | `architecture_comparison.py` |
| Supp. Table S2 — consensus sets at every cutoff | `cross_dataset_intersection.py` |
| Figs. 1 and 3 | hand-drawn schematics, no run |

---

## How results are aggregated

Attribution and occlusion vectors are averaged over *R* stratified mini-batches of
size *S* before any ranking is formed. The default is *S* = 256, *R* = 3, but
**three analyses differ**, and the difference is in the code, not a setting:

| Analysis | What is actually aggregated |
|---|---|
| `bridge` (Fig. 4) | one pass over the **whole** held-out test partition — 5508 / 673 / 779 pairs for Gao / Human / _C. elegans_. It takes neither `--sample-size` nor a repetition loop. |
| `gcn-edge` (Fig. 5) | a **single** stratified sample of *S* = 256, so *R* = 1 |
| `gcn-output` (Fig. 6) | mean over *R* = 3 subsamples of *S* = 256 |
| `gcn-input`, attribution panels (Fig. 7 left) | mean over *R* = 3 subsamples of *S* = 256 |
| `gcn-input`, leave-one-side ablation (Fig. 7 right) | one **further** stratified sample of *S* = 256 drawn *after* the repetition loop, so *R* = 1 |

The last row is why the leave-one-side bars are not the mean of the
per-repetition values printed above them in the log: they come from a different
sample. The per-repetition values are in the log; the bar is the final pass.

No panel carries error bars. The analysis code never emitted per-repetition
dispersion for these quantities, so none is drawn and no caption claims any.

Normalized ablation effect, used throughout:

```
Δ = (y_base − y_ablated) / (|y_base| + 1e−6)
```

Positive Δ means removal **lowers** the score (the removed part was net
supportive); negative Δ means removal **raises** it (net suppressive). Rankings
use |Δ|; the sign is reported separately. The denominator is small for pairs near
the decision boundary, so individual subsample means can take large values — this
is why signed ablation at some layers is reported as seed-unstable rather than as
a finding.

---

## Repository layout

```
├── main.py                        # preprocess / train / eval CLI
├── run_xai.py                     # explainability CLI
├── XAI_analysis.py                # attribution + ablation library
├── DL_ClassifierModel.py          # DTI_Bridge model (both fusions)
├── nnLayer.py                     # neural building blocks
├── utils.py                       # dataset classes, preprocessing, splits
├── metrics.py                     # evaluation metrics
├── paths.py                       # project-root path helpers
├── plotstyle.py                   # figure style + headless figure capture
├── progress.py                    # progress bars for the long loops
│
├── dataset_stats.py               # Table 1, Fig. 2 inputs
├── collect_table2.py              # Table 2 from the trained checkpoints
├── consensus_validation.py        # Table 7
├── export_atomfin_per_molecule.py # per-molecule fingerprint attributions
├── Raw_afin.py                    # fingerprint bits -> chemical fragments
├── fragment_frequency.py          # frequency-adjusted fragment ranking
├── cross_dataset_intersection.py  # cross-dataset consensus intersections
├── architecture_comparison.py     # robust / arch.-dependent / seed-unstable
├── atom_feature_mapping.py        # atom-channel index -> chemical meaning
├── check_preprocessed.py          # split and vocabulary sanity check
│
├── make_figure2.py                # composes Fig. 2
├── make_figures4to7.py            # composes Figs. 4-7
│
├── step1_train_all.sh             # the 36 training runs, resumable
├── run_everything.sh              # every analysis, resumable
│
├── requirements.txt
├── docs/overview.png
└── LICENSE
```

Created locally as you go, and git-ignored:

```
datasets/        raw data you downloaded
preprocessed/    .pkl files from preprocessing
Models/          trained checkpoints
results/         JSON results and results/figures/*.png
figures_paper/   composed manuscript figures
logs/ logs_all/  run logs
.done/           resume markers for run_everything.sh
report_*/        packaged result bundles
```

---

## Troubleshooting

**`size mismatch` when loading a checkpoint.** `--fusion` does not match how that
checkpoint was trained. Checkpoints from `step1_train_all.sh` carry the fusion in
the filename.

**`CUDA out of memory`.** Lower `SAMPLE` at the top of `run_everything.sh` to 128
or 64 and re-run; finished steps are skipped.

**Section H steps are skipped.** Normal until the `mul` checkpoints exist. If they
are still skipped afterwards, your filenames do not match the
`<dataset>_<fusion>_n<nodes>_s<seed>_<auc>.pkl` pattern — set `CKPT_*` at the top
of the script.

**`E_fragfreq_*` skipped.** Normal when `D_atomfin_export_*` failed; they are in
sequence.

**No output until a run finishes.** Python block-buffers into a pipe. Both scripts
set `PYTHONUNBUFFERED=1` and call `python -u`; add `-u` yourself if you run a
command by hand.

**`check_preprocessed.py` says the test fold is empty.** You preprocessed Human or
_C. elegans_ without `--test-size 0.1`. Re-preprocess; this also invalidates
checkpoints trained on the old split.

**RDKit or DeepChem import warnings about `torch_geometric` / `jax`.** Harmless —
DeepChem probes for optional backends at import. Nothing in this repository uses
them.

---

## Citation

```bibtex
@article{vefghi2026bridgexai,
  title   = {Where Black-box Drug-Target Interaction Prediction Models Look:
             Cross-Method Explainability},
  author  = {Vefghi, Ali and Rahmati, Zahed and Akbari, Mohammad},
  year    = {2026},
  note    = {Preprint}
}

@article{wu2022bridgedpi,
  title   = {BridgeDPI: a novel graph neural network for predicting
             drug-protein interactions},
  author  = {Wu, Yifan and Gao, Min and Zeng, Min and Zhang, Jie and Li, Min},
  journal = {Bioinformatics},
  volume  = {38},
  number  = {9},
  pages   = {2571--2578},
  year    = {2022}
}
```

## Acknowledgements

Model backbone and preprocessing follow [enai4bio/BridgeDPI](https://github.com/enai4bio/BridgeDPI).
Datasets follow Gao et al. and the Liu / Tsubaki CPI resources linked above.

## License

Apache License 2.0 — see [LICENSE](LICENSE) (upstream BridgeDPI terms). The
BridgeXAI analysis code is released for research use alongside the paper.
