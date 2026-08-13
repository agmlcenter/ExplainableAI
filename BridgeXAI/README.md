# BridgeXAI

<p align="center">
  <img src="docs/overview.png" alt="BridgeXAI overview" width="900"/>
</p>

**Where Black-box Drug–Target Interaction Prediction Models Look: Cross-Method Explainability**

Post-hoc interpretability audit of the [BridgeDPI](https://github.com/enai4bio/BridgeDPI) architecture on the **Gao** (BindingDB), **Human**, and **C. elegans** DTI benchmarks.

This repository contains **source code only**:

- BridgeDPI-style `DTI_Bridge` training and evaluation
- Multi-method XAI (Integrated Gradients, saliency, LRP, SmoothGrad, SmoothGrad-IG, occlusion ablation, strict intersection consensus)
- Layer-wise analyses of raw inputs, bridge similarity, and GCN input/output

**Not included in this repository:** raw datasets, preprocessed pickles, or trained model checkpoints. Download the original BridgeDPI datasets, preprocess them locally, and train your own checkpoints using the commands below.

> Explainability here is treated as **model criticism**, not as a substitute for structural or experimental ground truth.

## Citation

```bibtex
@article{vefghi2026bridgexai,
  title   = {Where Black-box Drug-Target Interaction Prediction Models Look: Cross-Method Explainability},
  author  = {Vefghi, Ali and Rahmati, Zahed and Akbari, Mohammad},
  year    = {2026},
  note    = {Preprint}
}

@article{wu2022bridgedpi,
  title   = {BridgeDPI: a novel graph neural network for predicting drug–protein interactions},
  author  = {Wu, Yifan and Gao, Min and Zeng, Min and Zhang, Jie and Li, Min},
  journal = {Bioinformatics},
  volume  = {38},
  number  = {9},
  pages   = {2571--2578},
  year    = {2022}
}
```

## Repository layout

```
├── main.py                 # preprocess / train / eval CLI
├── run_xai.py              # explainability CLI
├── XAI_analysis.py         # XAI library
├── Raw_afin.py             # fingerprint attributions → chemical fragments
├── DL_ClassifierModel.py   # DTI_Bridge model
├── nnLayer.py              # neural building blocks
├── utils.py                # dataset classes & preprocessing
├── metrics.py              # evaluation metrics
├── paths.py                # project-root path helpers
├── atom_feature_mapping.py # atom-channel descriptions
├── requirements.txt
├── docs/overview.png       # cover figure
└── LICENSE
```

After setup you will create locally (gitignored):

```
datasets/       # downloaded raw data
preprocessed/   # .pkl files from preprocessing
Models/         # trained .pkl checkpoints
results/        # XAI overlap / consensus outputs
```

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -r requirements.txt
```

**Notes**

- CUDA GPU recommended for training and XAI.
- Python 3.9–3.10 works best with the pinned dependencies.
- If RDKit fails via pip: `conda install -c conda-forge rdkit`
- Captum is required for IG / LRP in `XAI_analysis.py`.

## Datasets (download separately)

BridgeXAI uses the **same three benchmarks as BridgeDPI**. They are **not bundled** in this repo.

| Dataset | Description | Download |
|---------|-------------|----------|
| **Gao** | BindingDB IC50 subset (100 nM / 10 000 nM thresholds) | [IBM InterpretableDTIP](https://github.com/IBM/InterpretableDTIP) |
| **Human** | Balanced human CPI pairs | [Tsubaki CPI_prediction](https://github.com/masashitsubaki/CPI_prediction) |
| **C. elegans** | Balanced worm CPI pairs | [Tsubaki CPI_prediction](https://github.com/masashitsubaki/CPI_prediction) |

Place files locally under `datasets/`:

```
datasets/
├── Gao/data/{train,dev,test}/…          # IBM InterpretableDTIP layout
└── Tsubaki/dataset/
    ├── human/original/data.txt          # SMILES  protein  label
    └── celegans/original/data.txt
```

Preprocessing follows the BridgeDPI protocol (protein max length 1024, drug max length 128):

```bash
# Gao
python main.py preprocess --dataset gao \
  --data-path datasets/Gao/data \
  --out-dir preprocessed

# Human
python main.py preprocess --dataset human \
  --data-path datasets/Tsubaki/dataset/human/original/data.txt \
  --out-dir preprocessed

# C. elegans
python main.py preprocess --dataset celegans \
  --data-path datasets/Tsubaki/dataset/celegans/original/data.txt \
  --out-dir preprocessed
```

This writes pickles such as `preprocessed/preprocessed_human_withbitinfo.pkl`.

## Train checkpoints (not included)

Checkpoints are **not uploaded**. Train locally after preprocessing:

```bash
python main.py train --dataset celegans \
  --preprocessed preprocessed/preprocessed_celegans_withbitinfo.pkl \
  --save-path Models/BridgeDTI_celegans \
  --device auto

python main.py eval --dataset celegans \
  --preprocessed preprocessed/preprocessed_celegans_withbitinfo.pkl \
  --checkpoint Models/BridgeDTI_995_celegans.pkl \
  --device auto
```

Hyperparameters match the paper (Adam lr `1e-3`, weight decay `1e-3`, batch `512`, 100 epochs, patience 30, 64 bridge nodes, dropout 0.5).

For Human / C. elegans the held-out fold is the `valid` split from random preprocessing; for Gao use the official `test` split.

## Run explainability analyses

Point `--checkpoint` at a **locally trained** `.pkl` file:

```bash
python run_xai.py --dataset human \
  --preprocessed preprocessed/preprocessed_human_withbitinfo.pkl \
  --checkpoint Models/BridgeDTI_human.pkl \
  --analysis eval

python run_xai.py --dataset human \
  --preprocessed preprocessed/preprocessed_human_withbitinfo.pkl \
  --checkpoint Models/BridgeDTI_human.pkl \
  --analysis bridge

python run_xai.py --dataset celegans \
  --preprocessed preprocessed/preprocessed_celegans_withbitinfo.pkl \
  --checkpoint Models/BridgeDTI_celegans.pkl \
  --analysis gcn-output --sample-size 256 --runs 5

python run_xai.py --dataset human \
  --preprocessed preprocessed/preprocessed_human_withbitinfo.pkl \
  --checkpoint Models/BridgeDTI_human.pkl \
  --analysis raw --feature aminoCtr --sample-size 256 --runs 5
```

| `--analysis` | Paper reference |
|--------------|-----------------|
| `bridge` | Fig. 4 — bridge cosine scaffold |
| `gcn-edge` | Fig. 5 — edge IG + top-K ablation |
| `gcn-output` | Fig. 6 — GCN output attributions |
| `gcn-input` | Fig. 7 — GCN input (protein / drug / bridge) |
| `raw` | Table 4 — raw-input consensus |
| `protein-emb` | Table 4 — amino-acid / position consensus |
| `atom-fea` | Table 4 — atom graph features |

Fingerprint fragment mapping (Table 4 AtomFin):

```bash
python Raw_afin.py
```

Requires bitInfo-enabled preprocessed pickles and per-molecule AtomFin XAI dumps under `results2/` (generated by extended XAI runs).

## Acknowledgements

Model backbone and preprocessing follow [enai4bio/BridgeDPI](https://github.com/enai4bio/BridgeDPI). Datasets follow Gao et al. and Liu/Tsubaki CPI resources linked above.

## License

Apache License 2.0 — see [LICENSE](LICENSE) (upstream BridgeDPI terms). BridgeXAI analysis code is released for research use alongside the paper.
