"""
Train / evaluate BridgeDPI (DTI_Bridge) models used in the BridgeXAI study.

Examples
--------
# Preprocess C.elegans (Tsubaki format: SMILES protein label)
python main.py preprocess --dataset celegans \\
    --data-path datasets/Tsubaki/dataset/celegans/original/data.txt \\
    --out-dir preprocessed

# Preprocess Gao / BindingDB (IBM InterpretableDTIP layout)
python main.py preprocess --dataset gao \\
    --data-path datasets/Gao/data \\
    --out-dir preprocessed

# Train
python main.py train --dataset celegans \\
    --preprocessed preprocessed/preprocessed_celegans_withbitinfo.pkl \\
    --save-path Models/BridgeDTI_celegans

# Evaluate a locally trained checkpoint
python main.py eval --dataset celegans \\
    --preprocessed preprocessed/preprocessed_celegans_withbitinfo.pkl \\
    --checkpoint Models/BridgeDTI_celegans.pkl
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import torch

from paths import MODELS_DIR, PREPROCESSED_DIR, ROOT, ensure_dir
from utils import DataClass, DataClass_normal
from DL_ClassifierModel import DTI_Bridge
from metrics import Metrictor

warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*GetValence.*")


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _resolve(path: str | None, default: Path) -> Path:
    if path is None:
        return default
    p = Path(path)
    return p if p.is_absolute() else (ROOT / p)


def print_dataset_info(dataClass) -> None:
    print("\n=== Dataset Information ===")
    print(f"Training samples: {dataClass.trainSampleNum}")
    print(f"Validation samples: {dataClass.validSampleNum}")
    print(f"Test samples: {dataClass.testSampleNum}")
    print(f"Proteins: {len(dataClass.p2id)} | Drugs: {len(dataClass.d2id)}")
    print(f"Protein seq shape: {dataClass.pSeqTokenized.shape}")
    print(f"Protein k-mer shape: {dataClass.pContFeat.shape}")
    print(f"Drug graph shape: {dataClass.dGraphFeat.shape}")
    print(f"Drug fingerprint shape: {dataClass.dFinprFeat.shape}")
    print(f"Amino acids: {dataClass.amNum} | Atom types: {dataClass.atNum}")


def build_model(dataClass, device: torch.device, fusion: str = "cat", node_num: int = 64) -> DTI_Bridge:
    return DTI_Bridge(
        outSize=128,
        cHiddenSizeList=[1024],
        fHiddenSizeList=[1024, 256],
        fSize=1024,
        cSize=dataClass.pContFeat.shape[1],
        gcnHiddenSizeList=[128, 128],
        fcHiddenSizeList=[256],
        nodeNum=node_num,
        hdnDropout=0.5,
        fcDropout=0.5,
        device=device,
        fusion=fusion,
    )


def load_data(dataset: str, preprocessed: Path):
    if dataset == "gao":
        data = DataClass()
    else:
        data = DataClass_normal()
    data.load_preprocessed(load_path=str(preprocessed))
    return data


def cmd_preprocess(args) -> None:
    out_dir = _resolve(args.out_dir, PREPROCESSED_DIR)
    ensure_dir(out_dir)
    data_path = _resolve(args.data_path, ROOT / "datasets")

    if args.dataset == "gao":
        data = DataClass()
        data.preprocess_gao(
            dataPath=str(data_path),
            pDataPath=str(out_dir),
            pSeqMaxLen=args.p_max_len,
            dSeqMaxLen=args.d_max_len,
        )
    else:
        data = DataClass_normal()
        data.preprocess_human_elegans(
            dataPath=str(data_path),
            pDataPath=str(out_dir),
            pSeqMaxLen=args.p_max_len,
            dSeqMaxLen=args.d_max_len,
            sep=args.sep,
            validSize=args.valid_size,
            testSize=args.test_size,
            randomState=args.split_seed,
            save_name=f"preprocessed_{args.dataset}_withbitinfo.pkl",
        )
    print_dataset_info(data)
    print(f"Saved under: {out_dir}")


def cmd_train(args) -> None:
    device = _device(args.device)
    if getattr(args, "seed", None) is not None:
        # Without this the training runs are not reproducible: the original code
        # set no seed anywhere, so every run drew a different initialization.
        import random as _random
        _random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        print(f"Training seed: {args.seed}")
    default_name = (
        "preprocessed_gao_withbitinfo.pkl"
        if args.dataset == "gao"
        else f"preprocessed_{args.dataset}_withbitinfo.pkl"
    )
    preprocessed = _resolve(args.preprocessed, PREPROCESSED_DIR / default_name)
    data = load_data(args.dataset, preprocessed)
    print_dataset_info(data)

    ensure_dir(MODELS_DIR)
    save_path = _resolve(args.save_path, MODELS_DIR / f"BridgeDTI_{args.dataset}")
    # train() appends .pkl itself
    save_stem = str(save_path.with_suffix("")) if save_path.suffix == ".pkl" else str(save_path)

    model = build_model(data, device, fusion=args.fusion, node_num=args.node_num)
    model.train(
        data,
        batchSize=args.batch_size,
        epoch=args.epochs,
        lr=args.lr,
        earlyStop=args.patience,
        savePath=save_stem,
    )


def cmd_eval(args) -> None:
    device = _device(args.device)
    default_name = (
        "preprocessed_gao_withbitinfo.pkl"
        if args.dataset == "gao"
        else f"preprocessed_{args.dataset}_withbitinfo.pkl"
    )
    preprocessed = _resolve(args.preprocessed, PREPROCESSED_DIR / default_name)
    checkpoint = _resolve(args.checkpoint, MODELS_DIR / f"BridgeDTI_{args.dataset}.pkl")
    data = load_data(args.dataset, preprocessed)

    model = build_model(data, device, fusion=args.fusion, node_num=args.node_num)
    model.load(path=str(checkpoint), map_location=str(device), dataClass=data)
    model.to_eval_mode()

    # Gao always has an explicit test split. Human/C.elegans have one only if
    # the data was preprocessed with --test-size > 0; otherwise the held-out
    # fold is the early-stopping 'valid' fold.
    split = "test" if (args.dataset == "gao" or getattr(data, "testSampleNum", 0) > 0) else "valid"
    n = len(data.eSeqData["test"]) if args.dataset == "gao" else (
        len(data.testIdList) if split == "test" else len(data.validIdList))

    y_pre, y = model.calculate_y_prob_by_iterator(
        data.one_epoch_batch_data_stream(batchSize=n, type=split, device=device)
    )
    metrictor = Metrictor()
    metrictor.set_data(y_pre, y)
    print(f"\n{args.dataset} ({split}) metrics:")
    metrictor(["ACC", "AUC", "Precision", "Recall", "F1", "LOSS"])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="BridgeXAI / BridgeDPI training and evaluation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = p.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dataset", choices=["gao", "human", "celegans"], required=True)
    common.add_argument("--device", default="auto", help="cuda | cpu | auto")
    common.add_argument(
        "--fusion",
        choices=["cat", "mul"],
        default="cat",
        help="How protein and drug GCN outputs are combined: "
             "'mul' = original BridgeDPI element-wise product, "
             "'cat' = modified concatenation variant used for attribution",
    )
    common.add_argument(
        "--seed", type=int, default=None,
        help="Seed for initialization and batching, so a run can be reproduced. "
             "Does not affect the data split, which is fixed at preprocessing.",
    )
    common.add_argument(
        "--node-num",
        type=int,
        default=64,
        help="Number of bridge nodes; 0 disables the bridge/GCN module",
    )

    pp = sub.add_parser("preprocess", parents=[common], help="Build preprocessed .pkl from raw data")
    pp.add_argument("--data-path", required=True, help="Gao folder or Human/C.elegans data.txt")
    pp.add_argument("--out-dir", default="preprocessed")
    pp.add_argument("--p-max-len", type=int, default=1024)
    pp.add_argument("--d-max-len", type=int, default=128)
    pp.add_argument("--sep", default=" ", help="Field separator for Human/C.elegans txt")
    pp.add_argument("--valid-size", type=float, default=0.2,
                    help="Human/C.elegans: fraction used for early stopping")
    pp.add_argument("--test-size", type=float, default=0.0,
                    help="Human/C.elegans: fraction held out from training AND model "
                         "selection. 0.0 reproduces the original two-way split, in "
                         "which reported metrics come from the early-stopping fold. "
                         "Use 0.1 (with --valid-size 0.1) for a clean held-out test set.")
    pp.add_argument("--split-seed", type=int, default=None,
                    help="Seed for the split, so all configurations share it")
    pp.set_defaults(func=cmd_preprocess)

    tr = sub.add_parser("train", parents=[common], help="Train DTI_Bridge")
    tr.add_argument("--preprocessed", default=None, help="Path to preprocessed .pkl")
    tr.add_argument("--save-path", default=None, help="Checkpoint stem (without AUC suffix)")
    tr.add_argument("--batch-size", type=int, default=512)
    tr.add_argument("--epochs", type=int, default=100)
    tr.add_argument("--lr", type=float, default=0.001)
    tr.add_argument("--patience", type=int, default=30)
    tr.set_defaults(func=cmd_train)

    ev = sub.add_parser("eval", parents=[common], help="Evaluate a saved checkpoint")
    ev.add_argument("--preprocessed", default=None)
    ev.add_argument("--checkpoint", required=True)
    ev.set_defaults(func=cmd_eval)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
