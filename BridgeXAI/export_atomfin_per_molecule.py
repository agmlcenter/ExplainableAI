"""
Produce the per-molecule AtomFin attribution dump that Raw_afin.py consumes.

Nothing in the original repository wrote
`results2/per_molecule_atomfin_xai_results_<dataset>.json`, so the fingerprint
fragment results in Table 4 could not be regenerated from the code. This script
fills that gap, which also makes Section 5.3.2 and the frequency-adjusted
analysis reproducible end to end.

For every drug in the held-out split it records, per attribution method, the
score of each fingerprint bit that is active in that molecule. Scores are stored
sparsely ({bit: score}) to keep the file small; Raw_afin.py reads both the
sparse and the older dense form. When a drug occurs in several held-out pairs,
the per-bit maximum over those pairs is kept.

Usage
-----
python export_atomfin_per_molecule.py --dataset human \
    --preprocessed preprocessed/preprocessed_human_withbitinfo.pkl \
    --checkpoint Models/BridgeDTI_human.pkl --runs 5 --batch-size 128

Then, as before:
    python Raw_afin.py
    python fragment_frequency.py --dataset human ...
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np
import torch

from paths import MODELS_DIR, PREPROCESSED_DIR, ROOT, ensure_dir
from progress import pbar, step
from run_xai import _device, _resolve, load_bundle
from XAI_analysis import saliency_maps


def heldout_edges(data, dataset):
    """Return the held-out pairs as a list of [protein_id, drug_id, label]."""
    if dataset == "gao":
        return [list(e) for e in data.eSeqData["test"]]
    ids = list(getattr(data, "testIdList", []) or [])
    if not ids:
        print("NOTE: no test fold in this pickle; falling back to the valid fold. "
              "Preprocess with --test-size 0.1 for a genuinely held-out split.")
        ids = list(getattr(data, "validIdList", []))
    return [list(data.eSeqData[i]) for i in ids]


def make_batch(data, edges, device):
    p = [int(e[0]) for e in edges]
    d = [int(e[1]) for e in edges]
    X = {
        "aminoSeq": torch.tensor(data.pSeqTokenized[p], dtype=torch.long).to(device),
        "aminoCtr": torch.tensor(data.pContFeat[p], dtype=torch.float32).to(device),
        "atomFea": torch.tensor(data.dGraphFeat[d], dtype=torch.float32).to(device),
        "atomFin": torch.tensor(data.dFinprFeat[d], dtype=torch.float32).to(device),
    }
    Y = torch.tensor([float(e[2]) for e in edges], dtype=torch.float32).to(device)
    return X, Y, d


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["gao", "human", "celegans"], required=True)
    ap.add_argument("--preprocessed", default=None)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--fusion", choices=["cat", "mul"], default="cat")
    ap.add_argument("--node-num", type=int, default=64)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-pairs", type=int, default=0,
                    help="Cap on held-out pairs per run (0 = all). Use for a quick test.")
    ap.add_argument("--ig-baseline", choices=["zero", "average"], default="average")
    ap.add_argument("--out-dir", default="results2")
    args = ap.parse_args()

    device = _device(args.device)
    pre = _resolve(args.preprocessed,
                   PREPROCESSED_DIR / f"preprocessed_{args.dataset}_withbitinfo.pkl")
    ckpt = _resolve(args.checkpoint, MODELS_DIR / args.checkpoint)
    data, model = load_bundle(args.dataset, pre, ckpt, device,
                              fusion=args.fusion, node_num=args.node_num)

    if not hasattr(data, "dFinprBitInfo"):
        raise SystemExit("This pickle has no dFinprBitInfo. Re-run preprocessing "
                         "so that bit information is stored.")

    edges = heldout_edges(data, args.dataset)
    if args.max_pairs:
        edges = edges[:args.max_pairs]
    print(f"{len(edges)} held-out pairs, {len({int(e[1]) for e in edges})} distinct drugs.")

    runs_out = []
    for run in range(args.runs):
        print(f"\n=== run {run+1}/{args.runs} ===")
        best = defaultdict(dict)   # mol_idx -> method -> {bit: score}
        starts = list(range(0, len(edges), args.batch_size))
        for start in pbar(starts, desc=f"run {run+1}/{args.runs} batches"):
            chunk = edges[start:start + args.batch_size]
            X, Y, drug_ids = make_batch(data, chunk, device)
            res = saliency_maps(
                model, X, Y, len(chunk), target_layer="raw_atomFin",
                ig_mode="joint", use_smoothgrad=True, use_lrp=True,
                concise=True, return_results=True, ig_baseline=args.ig_baseline,
                show_plots=False, per_sample=True,
            )
            if not res or "method_vectors" not in res:
                raise SystemExit("saliency_maps returned no method_vectors; "
                                 "check that target_layer='raw_atomFin' is supported.")
            for method, vec in res["method_vectors"].items():
                arr = np.asarray(vec)
                if arr.ndim == 1:            # method collapsed the batch; skip it
                    print(f"  (skipping {method}: not per-sample)")
                    continue
                for row, mol in enumerate(drug_ids):
                    bitinfo = data.dFinprBitInfo[mol] if mol < len(data.dFinprBitInfo) else None
                    if not bitinfo:
                        continue
                    store = best[mol].setdefault(method, {})
                    for bit in bitinfo.keys():
                        b = int(bit)
                        if b < 0 or b >= arr.shape[1]:
                            continue
                        v = float(arr[row, b])
                        if b not in store or v > store[b]:
                            store[b] = v

        molecule_scores = {
            str(mol): {"attribution_scores":
                       {m: {str(b): round(v, 6) for b, v in bits.items()}
                        for m, bits in methods.items()}}
            for mol, methods in best.items()
        }
        runs_out.append({"molecule_scores": molecule_scores})
        print(f"  run {run+1}: {len(molecule_scores)} molecules recorded")

    out_dir = ROOT / args.out_dir
    ensure_dir(out_dir)
    out = out_dir / f"per_molecule_atomfin_xai_results_{args.dataset}.json"
    payload = {
        "dataset": args.dataset,
        "num_runs": len(runs_out),
        "total_molecules_processed": len(runs_out[0]["molecule_scores"]) if runs_out else 0,
        "fusion": args.fusion,
        "ig_baseline": args.ig_baseline,
        "score_format": "sparse: {bit_index: score} over bits active in that molecule",
        "runs": runs_out,
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"\nSaved: {out}  ({os.path.getsize(out)/1e6:.1f} MB)")
    print("Next:  python Raw_afin.py      then      python fragment_frequency.py ...")


if __name__ == "__main__":
    main()
