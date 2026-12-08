"""
Run BridgeXAI post-hoc explainability analyses on a trained BridgeDPI checkpoint.

Analyses mirror the paper:
  - bridge:       rectified-cosine bridge scaffold summaries
  - gcn-edge:     adjacency IG / saliency + top-K edge ablation
  - gcn-output:   attributions + leave-one-side ablation at GCN output
  - gcn-input:    attributions at concatenated protein/drug/bridge nodes
  - raw:          IG / saliency / LRP / SmoothGrad(+IG) + occlusion consensus
                  on aminoCtr | atomFin | aminoSeq | atomFea

Examples
--------
python run_xai.py --dataset human \\
    --preprocessed preprocessed/preprocessed_human_withbitinfo.pkl \\
    --checkpoint Models/BridgeDTI_human.pkl \\
    --analysis gcn-output --sample-size 256 --runs 5

python run_xai.py --dataset celegans \\
    --preprocessed preprocessed/preprocessed_celegans_withbitinfo.pkl \\
    --checkpoint Models/BridgeDTI_celegans.pkl \\
    --analysis raw --feature aminoCtr --sample-size 256 --runs 5
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from paths import MODELS_DIR, PREPROCESSED_DIR, RESULTS_DIR, ROOT, ensure_dir
from utils import DataClass, DataClass_normal
from DL_ClassifierModel import DTI_Bridge
from metrics import Metrictor
from XAI_analysis import (
    bridge_importance,
    gcn_output_edge_only,
    run_gcn_output_averaged,
    run_concatenated_nodes_averaged,
    concatenated_nodes_leave_one_side_ablation,
    aggregate_raw_runs,
    aggregate_protein_embedding_runs,
    aggregate_atom_feature_runs,
    compare_method_vectors_with_ablation,
)


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _resolve(path: str | None, default: Path) -> Path:
    if path is None:
        return default
    p = Path(path)
    return p if p.is_absolute() else (ROOT / p)


def load_bundle(dataset: str, preprocessed: Path, checkpoint: Path, device: torch.device, fusion: str = "cat", node_num: int = 64):
    data = DataClass() if dataset == "gao" else DataClass_normal()
    data.load_preprocessed(load_path=str(preprocessed))

    model = DTI_Bridge(
        outSize=128,
        cHiddenSizeList=[1024],
        fHiddenSizeList=[1024, 256],
        fSize=1024,
        cSize=data.pContFeat.shape[1],
        gcnHiddenSizeList=[128, 128],
        fcHiddenSizeList=[256],
        nodeNum=node_num,
        hdnDropout=0.5,
        fcDropout=0.5,
        device=device,
        fusion=fusion,
    )
    model.load(path=str(checkpoint), map_location=str(device), dataClass=data)
    model.to_eval_mode()
    return data, model


def heldout_batch(data, dataset: str, device: torch.device, batch_size: int | None = None):
    # Use a genuinely held-out test fold when the preprocessing created one.
    split = "test" if (dataset == "gao" or getattr(data, "testSampleNum", 0) > 0) else "valid"
    if dataset == "gao":
        n = len(data.eSeqData["test"])
    else:
        n = len(data.testIdList) if split == "test" else len(data.validIdList)
    bs = n if batch_size is None else min(batch_size, n)
    stream = data.one_epoch_batch_data_stream(batchSize=bs, type=split, device=device)
    return next(stream), split, n


def eval_metrics(model, data, dataset: str, device: torch.device) -> None:
    split = "test" if (dataset == "gao" or getattr(data, "testSampleNum", 0) > 0) else "valid"
    if dataset == "gao":
        n = len(data.eSeqData["test"])
    else:
        n = len(data.testIdList) if split == "test" else len(data.validIdList)
    y_pre, y = model.calculate_y_prob_by_iterator(
        data.one_epoch_batch_data_stream(batchSize=n, type=split, device=device)
    )
    m = Metrictor()
    m.set_data(y_pre, y)
    print(f"\n{dataset} ({split}) metrics:")
    m(["ACC", "AUC", "Precision", "Recall", "F1", "LOSS"])


def cosine_scaffold(model, X_batch):
    with torch.no_grad():
        Xam = (model.cFcLinear(X_batch["aminoCtr"]).unsqueeze(1) if model.useFeatures["kmers"] else 0) + (
            model.pFcLinear(model.pCNN(model.amEmbedding(X_batch["aminoSeq"]))).unsqueeze(1)
            if model.useFeatures["pSeq"]
            else 0
        )
        Xat = (model.fFcLinear(X_batch["atomFin"]).unsqueeze(1) if model.useFeatures["FP"] else 0) + (
            model.dFcLinear(model.dCNN(X_batch["atomFea"])).unsqueeze(1) if model.useFeatures["dSeq"] else 0
        )
        node = model.nodeEmbedding.dropout2(
            model.nodeEmbedding.dropout1(model.nodeEmbedding.embedding.weight)
        ).repeat(len(Xat), 1, 1)
        node = torch.cat([Xam, Xat, node], dim=1)
        node_dist = torch.sqrt(torch.sum(node**2, dim=2, keepdim=True) + 1e-8)
        cos = torch.matmul(node, node.transpose(1, 2)) / (node_dist * node_dist.transpose(1, 2) + 1e-8)
        cos[cos < 0] = 0
        cos = cos.clone()
        cos[:, range(node.shape[1]), range(node.shape[1])] = 1
    return cos.mean(dim=0).cpu().numpy()


def run_bridge(model, X_batch, dataset: str) -> None:
    avg = cosine_scaffold(model, X_batch)
    print(f"\n=== Bridge cosine scaffold ({dataset}) ===")
    bridge_importance(avg, only_heatmap=False)


def run_raw(model, X_batch, Y_batch, args) -> None:
    ensure_dir(RESULTS_DIR)
    avg_methods, _, avg_ablation_abs = aggregate_raw_runs(
        model,
        X_batch,
        Y_batch,
        runs=args.runs,
        sbatchsize=args.sample_size,
        feature_type=args.feature,
        ig_mode=args.ig_mode,
        ig_baseline=args.ig_baseline,
        use_smoothgrad=True,
        use_lrp=True,
        chunk_size=1,
    )
    if avg_methods is None or avg_ablation_abs is None:
        print("Raw analysis produced no results.")
        return
    save_path = RESULTS_DIR / f"raw_{args.feature}_overlap_abs_{args.dataset}_{args.sample_size}_{args.runs}.json"
    compare_method_vectors_with_ablation(
        dict(avg_methods),
        avg_ablation_abs,
        topk_list=tuple(args.topk),
        label=f"Raw {args.feature} (absolute Δ)",
        print_results=True,
        save_path=str(save_path),
    )
    print(f"Saved: {save_path}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="BridgeXAI explainability runner",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--dataset", choices=["gao", "human", "celegans"], required=True)
    p.add_argument("--preprocessed", default=None)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--fusion", choices=["cat", "mul"], default="cat",
                   help="Must match the architecture the checkpoint was trained with")
    p.add_argument("--node-num", type=int, default=64)
    p.add_argument(
        "--analysis",
        choices=["eval", "bridge", "gcn-edge", "gcn-output", "gcn-input", "raw", "protein-emb", "atom-fea"],
        default="eval",
    )
    p.add_argument("--feature", choices=["aminoCtr", "atomFin", "aminoSeq", "atomFea"], default="aminoCtr")
    p.add_argument("--sample-size", type=int, default=256)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--ig-mode", choices=["joint", "marginal"], default="joint")
    p.add_argument("--ig-baseline", choices=["zero", "average"], default="average")
    p.add_argument("--topk", type=int, nargs="+", default=[10, 50, 100, 500])
    p.add_argument("--edge-topk", type=int, nargs="+", default=[16, 64],
                   help="K values for bridge-edge ablation; capped at --node-num")
    p.add_argument("--attr-method", choices=["ig", "saliency"], default="ig")
    p.add_argument("--no-metrics", action="store_true")
    return p


def main() -> None:
    args = build_parser().parse_args()
    device = _device(args.device)

    # Unattended runs: write every figure to disk instead of calling plt.show(),
    # which discards it under a headless backend.
    if os.environ.get("BRIDGEXAI_SAVE_FIGS"):
        import plotstyle
        plotstyle.capture_shows(
            outdir=os.environ.get("BRIDGEXAI_FIG_DIR", "results/figures"),
            # The fusion belongs in the prefix: the same analysis is run on the
            # original (mul) and modified (cat) architectures, and without it the
            # second run silently overwrites the first run's figures.
            prefix=f"{args.dataset}_{args.analysis}"
            + (f"_{args.feature}" if args.analysis == "raw" else "")
            + f"_{args.fusion}",
        )

    default_pkl = {
        "gao": PREPROCESSED_DIR / "preprocessed_gao_withbitinfo.pkl",
        "human": PREPROCESSED_DIR / "preprocessed_human_withbitinfo.pkl",
        "celegans": PREPROCESSED_DIR / "preprocessed_celegans_withbitinfo.pkl",
    }[args.dataset]
    preprocessed = _resolve(args.preprocessed, default_pkl)
    checkpoint = _resolve(args.checkpoint, MODELS_DIR / Path(args.checkpoint).name)

    if not preprocessed.exists():
        raise FileNotFoundError(f"Preprocessed file not found: {preprocessed}")
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    data, model = load_bundle(args.dataset, preprocessed, checkpoint, device,
                              fusion=args.fusion, node_num=args.node_num)
    if not args.no_metrics:
        eval_metrics(model, data, args.dataset, device)

    (X_batch, Y_batch), split, n = heldout_batch(data, args.dataset, device)
    print(f"Loaded held-out batch from '{split}' ({n} pairs available).")

    if args.analysis == "eval":
        return
    if args.analysis == "bridge":
        run_bridge(model, X_batch, args.dataset)
        return
    if args.analysis == "gcn-edge":
        gcn_output_edge_only(
            model, X_batch, Y_batch, sbatchsize=args.sample_size,
            dataset_label=args.dataset.title(), topK_list=tuple(args.edge_topk),
            attr_method=args.attr_method,
        )
        return
    if args.analysis == "gcn-output":
        run_gcn_output_averaged(
            model,
            X_batch,
            Y_batch,
            sample_size=args.sample_size,
            num_subsamples=args.runs,
            ig_mode=args.ig_mode,
            use_smoothgrad=True,
            use_lrp=True,
            dataset_label=args.dataset.title(),
        )
        return
    if args.analysis == "gcn-input":
        run_concatenated_nodes_averaged(
            model,
            X_batch,
            Y_batch,
            sample_size=args.sample_size,
            num_subsamples=args.runs,
            ig_mode=args.ig_mode,
            use_smoothgrad=True,
            use_lrp=True,
            dataset_label=args.dataset.title(),
        )
        concatenated_nodes_leave_one_side_ablation(
            model, X_batch, Y_batch, sbatchsize=args.sample_size, dataset_label=args.dataset.title()
        )
        return
    if args.analysis == "raw":
        run_raw(model, X_batch, Y_batch, args)
        return
    if args.analysis == "protein-emb":
        ensure_dir(RESULTS_DIR)
        res = aggregate_protein_embedding_runs(
            model,
            X_batch,
            Y_batch,
            runs=args.runs,
            sbatchsize=args.sample_size,
            ig_mode=args.ig_mode,
            use_smoothgrad=True,
            use_lrp=True,
            # Score the whole tokenizer vocabulary.  This used to default to a
            # fixed 20 rows, which dropped the rarest residues of each corpus
            # (cysteine on all three) because id2am is ordered by frequency and
            # rows 0/1 are <UNK>/<EOS>.
            n_aa=len(getattr(data, "id2am", [])) or None,
        )
        if res and res.get("methods_aminoacid") is not None and res.get("ablation_aminoacid_abs") is not None:
            sp = RESULTS_DIR / f"protein_embedding_aa_overlap_abs_{args.dataset}_{args.sample_size}_{args.runs}.json"
            compare_method_vectors_with_ablation(
                dict(res["methods_aminoacid"]),
                res["ablation_aminoacid_abs"],
                topk_list=(5, 10, 15, 20, len(getattr(data, 'id2am', [])) or 24),
                label="Protein Embedding (amino-acid index, absolute Δ)",
                print_results=True,
                save_path=str(sp),
            )
            print(f"Saved: {sp}")
            # The per-occurrence normalisation (ablation effect divided by the
            # number of occurrences of that residue) is computed by the
            # aggregator but was never persisted, so the per-occurrence block of
            # Table 4 had no consensus set behind it.  Save it the same way.
            if res.get("ablation_aminoacid_perocc_abs") is not None:
                sp2 = (RESULTS_DIR /
                       f"protein_embedding_aa_overlap_perocc_{args.dataset}_{args.sample_size}_{args.runs}.json")
                compare_method_vectors_with_ablation(
                    dict(res["methods_aminoacid"]),
                    res["ablation_aminoacid_perocc_abs"],
                    topk_list=(5, 10, 15, 20, len(getattr(data, 'id2am', [])) or 24),
                    label="Protein Embedding (amino-acid index, per-occurrence Δ)",
                    print_results=True,
                    save_path=str(sp2),
                )
                print(f"Saved: {sp2}")
        return
    if args.analysis == "atom-fea":
        ensure_dir(RESULTS_DIR)
        res = aggregate_atom_feature_runs(
            model,
            X_batch,
            Y_batch,
            runs=args.runs,
            sbatchsize=args.sample_size,
            ig_mode=args.ig_mode,
            use_smoothgrad=True,
            use_lrp=True,
        )
        if res:
            print("Atom-feature aggregation finished. See returned keys:", list(res.keys()))
            # The other modalities save the occlusion-vs-method comparison that the
            # strict consensus of Section "protocol" is built from; atom-fea only
            # printed per-method tables, so Table 4b's consensus rows had no
            # computed basis.  Emit the same JSON for both of its geometries.
            for axis, mkey, akey, klist, label in (
                ("pos", "methods_positional", "ablation_positional_abs", (5, 10, 15, 20),
                 "Atom Position (absolute Δ)"),
                ("feat", "methods_feature", "ablation_feature_abs", (5, 10, 15, 20),
                 "Atom Feature channel (absolute Δ)"),
            ):
                methods, abl = res.get(mkey), res.get(akey)
                if methods is None or abl is None:
                    print(f"  (no {axis} vectors to compare)")
                    continue
                sp = (RESULTS_DIR /
                      f"atom_fea_{axis}_overlap_abs_{args.dataset}_{args.sample_size}_{args.runs}.json")
                compare_method_vectors_with_ablation(
                    dict(methods), abl,
                    topk_list=klist, label=label,
                    print_results=True, save_path=str(sp),
                )
                print(f"Saved: {sp}")
        return


if __name__ == "__main__":
    # Avoid importing CUDA empty_cache side effects twice; quiet noisy TF logs from utils
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    main()
