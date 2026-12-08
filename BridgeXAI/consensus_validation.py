"""
Consensus validation: does the strict cross-method consensus select features that
matter more than single-method or random selections?

Addresses Reviewer 3, major comment 3: because occlusion rankings are part of the
consensus, agreement with occlusion cannot by itself establish fidelity. Here the
selections are *held out* from the measurement: each selection rule proposes a set
of k features, that whole set is ablated jointly, and the resulting change in the
prediction is reported. Random selections give the null baseline.

Usage
-----
python consensus_validation.py --dataset human \
    --preprocessed preprocessed/preprocessed_human_withbitinfo.pkl \
    --checkpoint Models/BridgeDTI_human.pkl \
    --feature aminoCtr --sample-size 256 --runs 5 --topk 10 25 50 100 \
    --n-random 20

Writes results/consensus_validation_<feature>_<dataset>.json and prints a table
that can be pasted into the response letter.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from paths import MODELS_DIR, PREPROCESSED_DIR, RESULTS_DIR, ensure_dir
from progress import pbar, step
from run_xai import _device, _resolve, load_bundle, heldout_batch
from XAI_analysis import (
    ImprovedModelWrapper,
    aggregate_raw_runs,
    stratified_sampling,
)


def group_ablation_effect(model, X_batch, Y_batch, feature_type, indices,
                          sbatchsize=256, baseline_type="average", seed=0):
    """Ablate a whole set of feature indices at once and return the mean
    normalized change in the prediction (signed and absolute)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xb, Yb, bsz = stratified_sampling(X_batch, Y_batch, sbatchsize)
    raw = Xb[feature_type]
    if raw.dim() != 2:
        raise ValueError(f"group ablation expects a 2D feature, got {tuple(raw.shape)}")
    wrapper = ImprovedModelWrapper(model, start_layer="raw_input",
                                   feature_type=feature_type, X_batch=Xb)
    with torch.no_grad():
        base = wrapper(raw).detach().cpu()
        if baseline_type == "average":
            baseline = raw.mean(dim=0, keepdim=True).expand_as(raw)
        else:
            baseline = torch.zeros_like(raw)
        X_mod = raw.clone()
        idx = torch.as_tensor(sorted(int(i) for i in indices),
                              device=raw.device, dtype=torch.long)
        X_mod[:, idx] = baseline[:, idx]
        mod = wrapper(X_mod).detach().cpu()
    delta = (base - mod)
    nd = delta / (base.abs() + 1e-6)
    return float(nd.mean()), float(nd.abs().mean())


def topk_set(vec, k):
    return set(int(i) for i in np.argsort(-np.asarray(vec))[:k])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["gao", "human", "celegans"], required=True)
    ap.add_argument("--preprocessed", default=None)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--fusion", choices=["cat", "mul"], default="cat")
    ap.add_argument("--node-num", type=int, default=64)
    ap.add_argument("--feature", choices=["aminoCtr", "atomFin"], default="aminoCtr")
    ap.add_argument("--sample-size", type=int, default=256)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--topk", type=int, nargs="+", default=[10, 25, 50, 100])
    ap.add_argument("--n-random", type=int, default=20,
                    help="Random selections per k, for the null distribution")
    ap.add_argument("--ig-baseline", choices=["zero", "average"], default="average")
    args = ap.parse_args()

    device = _device(args.device)
    default_pkl = PREPROCESSED_DIR / f"preprocessed_{args.dataset}_withbitinfo.pkl"
    preprocessed = _resolve(args.preprocessed, default_pkl)
    checkpoint = _resolve(args.checkpoint, MODELS_DIR / args.checkpoint)
    data, model = load_bundle(args.dataset, preprocessed, checkpoint, device,
                              fusion=args.fusion, node_num=args.node_num)
    (X_batch, Y_batch), split, n = heldout_batch(data, args.dataset, device)
    print(f"Held-out split '{split}' with {n} pairs.")

    step(f"aggregating {args.runs} attribution runs for {args.feature}")
    avg_methods, _, avg_ablation_abs = aggregate_raw_runs(
        model, X_batch, Y_batch, runs=args.runs, sbatchsize=args.sample_size,
        feature_type=args.feature, ig_mode="joint", ig_baseline=args.ig_baseline,
        use_smoothgrad=True, use_lrp=True, chunk_size=1,
    )
    if avg_methods is None or avg_ablation_abs is None:
        raise SystemExit("No attribution vectors were produced.")

    methods = {k: np.asarray(v) for k, v in dict(avg_methods).items()
               if k.lower() != "ablation"}
    ablation = np.asarray(avg_ablation_abs)
    n_feat = ablation.shape[0]
    rng = np.random.default_rng(0)

    out = {"dataset": args.dataset, "feature": args.feature,
           "n_features": int(n_feat), "fusion": args.fusion,
           "sample_size": args.sample_size, "runs": args.runs,
           "ig_baseline": args.ig_baseline, "by_k": {}}

    print(f"\n{'k':>5} {'selection':<22} {'size':>5} {'|Δ| (mean)':>12} {'Δ (signed)':>12}")
    print("-" * 60)
    for k in pbar(args.topk, desc="cutoffs"):
        cons = topk_set(ablation, k)
        for vec in methods.values():
            cons &= topk_set(vec, k)
        entry = {"consensus_size": len(cons), "consensus_indices": sorted(cons),
                 "selections": {}}

        def record(name, idxs):
            if len(idxs) == 0:
                return
            signed, absolute = group_ablation_effect(
                model, X_batch, Y_batch, args.feature, idxs,
                sbatchsize=args.sample_size, baseline_type=args.ig_baseline)
            entry["selections"][name] = {"size": len(idxs), "abs": absolute,
                                         "signed": signed}
            print(f"{k:>5} {name:<22} {len(idxs):>5} {absolute:>12.4f} {signed:>12.4f}")

        # Consensus, and each single method / occlusion matched to the SAME set size
        m = max(len(cons), 1)
        record("consensus", cons)
        record("occlusion-only", topk_set(ablation, m))
        for name, vec in methods.items():
            record(f"{name}-only", topk_set(vec, m))

        rand_abs, rand_signed = [], []
        for r in pbar(range(args.n_random), desc=f"random sets k={k}", leave=False):
            idxs = rng.choice(n_feat, size=m, replace=False)
            s, a = group_ablation_effect(model, X_batch, Y_batch, args.feature,
                                         idxs, sbatchsize=args.sample_size,
                                         baseline_type=args.ig_baseline, seed=r)
            rand_abs.append(a)
            rand_signed.append(s)
        entry["selections"]["random"] = {
            "size": m, "n_draws": args.n_random,
            "abs_mean": float(np.mean(rand_abs)), "abs_std": float(np.std(rand_abs)),
            "signed_mean": float(np.mean(rand_signed)),
        }
        cons_abs = entry["selections"].get("consensus", {}).get("abs")
        if cons_abs is not None and np.std(rand_abs) > 0:
            entry["consensus_z_vs_random"] = float(
                (cons_abs - np.mean(rand_abs)) / np.std(rand_abs))
            entry["random_ge_consensus_fraction"] = float(
                np.mean(np.asarray(rand_abs) >= cons_abs))
        print(f"{k:>5} {'random (mean±sd)':<22} {m:>5} "
              f"{np.mean(rand_abs):>12.4f} {np.std(rand_abs):>12.4f}")
        if "consensus_z_vs_random" in entry:
            print(f"      -> consensus z vs random = {entry['consensus_z_vs_random']:.2f}, "
                  f"empirical p = {entry['random_ge_consensus_fraction']:.3f}")
        print("-" * 60)
        out["by_k"][str(k)] = entry

    ensure_dir(RESULTS_DIR)
    path = RESULTS_DIR / f"consensus_validation_{args.feature}_{args.dataset}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
