"""
Did the architectural change alter the explanations, beyond ordinary seed noise?

Reviewer 1 major 1 / Reviewer 3 major 1 ask whether the XAI findings describe
BridgeDPI or only the modified variant. Comparing one original model against one
modified model cannot answer that: two models differ in their random
initialisation and training trajectory as well as in their architecture, so a
disagreement between them may be seed noise rather than an effect of the change.

This script therefore measures both:

  WITHIN  two models of the SAME architecture, different seeds  -> the noise floor
  ACROSS  two models of DIFFERENT architectures                 -> the candidate effect

and classifies every claim the paper makes into one of three outcomes:

  ROBUST          agrees within AND across  -> report as a property of the model family
  ARCH-DEPENDENT  agrees within, differs across -> real effect of the modification;
                  the claim must be stated as specific to the modified variant
  SEED-UNSTABLE   disagrees even within one architecture -> the claim is not
                  reliable at all and should be dropped or reported with its spread

SEED-UNSTABLE is the outcome that most needs honesty: it means the finding was
never solid, independently of the architecture question.

Comparable quantities
---------------------
Latent layers (GCN input/output): only categorical claims are compared - which
modality carries the larger mean |attribution| under each method, and the sign
of each ablation. Latent dimension k of one trained model has no correspondence
to dimension k of another, so dimension-wise correlation there would be
meaningless.

Raw input layers (aminoCtr, atomFin): the index space IS shared across models -
column j is always the same k-mer or fingerprint bit - so Spearman correlation
and top-k overlap are meaningful and are used.

Per-model results are cached in results/archfp_*.json, so rerunning is cheap and
the script is resumable.

Usage
-----
python architecture_comparison.py --dataset human            # auto-discovers seeds
python architecture_comparison.py --dataset human --refresh  # recompute the cache
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import defaultdict
from itertools import combinations, product

import numpy as np
import torch

from paths import MODELS_DIR, PREPROCESSED_DIR, RESULTS_DIR, ensure_dir
from progress import pbar, step
from run_xai import _device, heldout_batch, load_bundle
from XAI_analysis import (
    aggregate_raw_runs,
    concatenated_nodes_leave_one_side_ablation,
    gcn_output_edge_only_collect,
    run_concatenated_nodes_averaged,
    run_gcn_output_averaged,
)

SIGNS = {1: "+", -1: "-", 0: "0"}


def sgn(x, tol=1e-9):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return 0
    if not np.isfinite(x) or abs(x) <= tol:
        return 0
    return 1 if x > 0 else -1


def spearman(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if a.size < 2 or a.size != b.size:
        return float("nan")
    with np.errstate(invalid="ignore"):
        c = np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1]
    return float(c)


def jaccard(a, b, k):
    A = set(np.argsort(-np.asarray(a, float).ravel())[:k].tolist())
    B = set(np.argsort(-np.asarray(b, float).ravel())[:k].tolist())
    return len(A & B) / max(len(A | B), 1)


# ----------------------------------------------------------------- fingerprint
def fingerprint(dataset, pkl, ckpt, fusion, device, sample, runs, features):
    """Reduce one trained model to the set of claims the paper makes about it."""
    data, model = load_bundle(dataset, pkl, ckpt, device, fusion=fusion, node_num=64)
    (X, Y), split, n = heldout_batch(data, dataset, device)
    step(f"  held-out '{split}', {n} pairs")

    claims = {}          # claim name -> categorical value
    vectors = {}         # claim name -> continuous vector (shared index space)

    step("  GCN output attributions")
    go = run_gcn_output_averaged(model, X, Y, sample_size=sample,
                                 num_subsamples=runs, dataset_label=f"{dataset}-{fusion}")
    step("  GCN input attributions")
    gi = run_concatenated_nodes_averaged(model, X, Y, sample_size=sample,
                                         num_subsamples=runs,
                                         dataset_label=f"{dataset}-{fusion}")
    for layer, res in (("gcn_out", go), ("gcn_in", gi)):
        for m, pair in (res.get("avg_vectors") or {}).items():
            try:
                p, d = float(np.mean(np.abs(pair[0]))), float(np.mean(np.abs(pair[1])))
            except Exception:
                continue
            claims[f"{layer}|larger |attr| ({m})"] = "protein" if p > d else "drug"
        abl = res.get("avg_ablation") or {}
        order = abl.get("methods") or []
        for side in ("protein", "drug"):
            vals = np.atleast_1d(np.asarray(abl.get(side), dtype=float))
            for j, m in enumerate(order):
                if j < vals.size:
                    claims[f"{layer}|ablation sign {side} ({m})"] = SIGNS[sgn(vals[j])]

    step("  leave-one-side ablation")
    los = concatenated_nodes_leave_one_side_ablation(
        model, X, Y, sbatchsize=sample, dataset_label=f"{dataset}-{fusion}",
        show_plot=False)
    for side in ("protein", "drug"):
        claims[f"leave_one_side|{side}"] = SIGNS[sgn(
            np.mean(np.asarray(los["delta_norm"][side], dtype=float)))]

    step("  bridge-edge attributions")
    ed = gcn_output_edge_only_collect(model, X, Y, sbatchsize=sample,
                                      topK_list=(8, 16, 32, 64))
    for K, v in ed["nd_by_K"].items():
        for fam in ("prot", "drug"):
            claims[f"bridge_edge|K={K} {fam}"] = SIGNS[sgn(v[fam])]

    for feat in pbar(features, desc="  raw modalities"):
        methods, _, abl = aggregate_raw_runs(
            model, X, Y, runs=runs, sbatchsize=sample, feature_type=feat,
            ig_mode="joint", ig_baseline="average", use_smoothgrad=True,
            use_lrp=True, chunk_size=1)
        if methods is None:
            continue
        for m, v in dict(methods).items():
            vectors[f"raw:{feat}|{m}"] = np.asarray(v, float).ravel().tolist()
        if abl is not None:
            vectors[f"raw:{feat}|occlusion"] = np.asarray(abl, float).ravel().tolist()

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"claims": claims, "vectors": vectors}


def get_fingerprint(dataset, pkl, ckpt, fusion, seed, device, args):
    cache = RESULTS_DIR / f"archfp_{dataset}_{fusion}_s{seed}.json"
    if cache.exists() and not args.refresh:
        step(f"cached: {cache.name}")
        with open(cache, encoding="utf-8") as f:
            return json.load(f)
    step(f"computing fingerprint: {dataset} {fusion} seed {seed}  ({os.path.basename(ckpt)})")
    fp = fingerprint(dataset, pkl, ckpt, fusion, device,
                     args.sample_size, args.runs, args.features)
    ensure_dir(RESULTS_DIR)
    with open(cache, "w", encoding="utf-8") as f:
        json.dump(fp, f)
    return fp


# ------------------------------------------------------------------ comparison
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["gao", "human", "celegans"], required=True)
    ap.add_argument("--preprocessed", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--sample-size", type=int, default=256)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--features", nargs="+", default=["aminoCtr", "atomFin"])
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--refresh", action="store_true", help="ignore cached fingerprints")
    args = ap.parse_args()

    device = _device(args.device)
    pkl = args.preprocessed or str(
        PREPROCESSED_DIR / f"preprocessed_{args.dataset}_withbitinfo.pkl")

    pat = re.compile(rf"{args.dataset}_(mul|cat)_n64_s(\d+)_\d+\.pkl$")
    models = defaultdict(dict)
    for p in sorted(glob.glob(str(MODELS_DIR / f"{args.dataset}_*_n64_s*.pkl"))):
        m = pat.search(p)
        if m:
            models[m.group(1)][int(m.group(2))] = p

    for fusion in ("mul", "cat"):
        print(f"{fusion}: seeds {sorted(models.get(fusion, {}))}")
    if len(models.get("mul", {})) < 1 or len(models.get("cat", {})) < 1:
        raise SystemExit("Need at least one checkpoint of each architecture. "
                         "Run step1_train_all.sh first.")
    if min(len(models["mul"]), len(models["cat"])) < 2:
        print("\nWARNING: fewer than two seeds for an architecture. The within-"
              "architecture noise floor cannot be estimated, so differences "
              "cannot be separated from seed variation. Train more seeds.")

    fps = {}
    for fusion, seeds in models.items():
        for seed, ckpt in sorted(seeds.items()):
            fps[(fusion, seed)] = get_fingerprint(args.dataset, pkl, ckpt,
                                                  fusion, seed, device, args)

    within = [(a, b) for f in ("mul", "cat")
              for a, b in combinations([k for k in fps if k[0] == f], 2)]
    across = [(a, b) for a, b in product([k for k in fps if k[0] == "mul"],
                                         [k for k in fps if k[0] == "cat"])]
    print(f"\n{len(within)} within-architecture pairs, {len(across)} across-architecture pairs")

    claim_names = sorted(set().union(*[set(v["claims"]) for v in fps.values()]))
    vec_names = sorted(set().union(*[set(v["vectors"]) for v in fps.values()]))

    def agree_cat(pairs, name):
        vals = [(fps[a]["claims"].get(name), fps[b]["claims"].get(name))
                for a, b in pairs]
        vals = [(x, y) for x, y in vals if x is not None and y is not None]
        return (np.mean([x == y for x, y in vals]) if vals else float("nan")), len(vals)

    def agree_vec(pairs, name):
        rs, js = [], []
        for a, b in pairs:
            va, vb = fps[a]["vectors"].get(name), fps[b]["vectors"].get(name)
            if va is None or vb is None or len(va) != len(vb):
                continue
            rs.append(spearman(va, vb))
            js.append(jaccard(va, vb, args.topk))
        return (float(np.mean(rs)) if rs else float("nan"),
                float(np.mean(js)) if js else float("nan"), len(rs))

    rows = []
    for name in claim_names:
        w, nw = agree_cat(within, name)
        a, na = agree_cat(across, name)
        if nw == 0:
            verdict = "NO BASELINE"
        elif w < 0.75:
            verdict = "SEED-UNSTABLE"
        elif a >= 0.75:
            verdict = "ROBUST"
        else:
            verdict = "ARCH-DEPENDENT"
        rows.append({"claim": name, "kind": "categorical",
                     "within_agreement": None if np.isnan(w) else round(w, 3),
                     "across_agreement": None if np.isnan(a) else round(a, 3),
                     "verdict": verdict})
    for name in vec_names:
        wr, wj, nw = agree_vec(within, name)
        ar, aj, na = agree_vec(across, name)
        if nw == 0:
            verdict = "NO BASELINE"
        elif wr < 0.7:
            verdict = "SEED-UNSTABLE"
        elif ar >= wr - 0.15:
            verdict = "ROBUST"
        else:
            verdict = "ARCH-DEPENDENT"
        rows.append({"claim": name, "kind": "vector",
                     "within_spearman": None if np.isnan(wr) else round(wr, 3),
                     "across_spearman": None if np.isnan(ar) else round(ar, 3),
                     f"within_jaccard@{args.topk}": None if np.isnan(wj) else round(wj, 3),
                     f"across_jaccard@{args.topk}": None if np.isnan(aj) else round(aj, 3),
                     "verdict": verdict})

    w = max(len(r["claim"]) for r in rows) + 2
    print(f"\n{'claim':<{w}}{'within':>10}{'across':>10}  verdict")
    print("-" * (w + 32))
    for r in rows:
        wv = r.get("within_agreement", r.get("within_spearman"))
        av = r.get("across_agreement", r.get("across_spearman"))
        f = lambda x: "  n/a" if x is None else f"{x:6.3f}"
        print(f"{r['claim']:<{w}}{f(wv):>10}{f(av):>10}  {r['verdict']}")

    counts = defaultdict(int)
    for r in rows:
        counts[r["verdict"]] += 1
    print("\n" + "=" * 60)
    for k in ("ROBUST", "ARCH-DEPENDENT", "SEED-UNSTABLE", "NO BASELINE"):
        if counts[k]:
            print(f"{k:<16} {counts[k]:>3}")
    print("=" * 60)
    print("""
How to report this:
  ROBUST          state as a finding about the model family.
  ARCH-DEPENDENT  state explicitly as specific to the modified variant, and give
                  the original architecture's result alongside it. These are the
                  rows the reviewers asked about.
  SEED-UNSTABLE   the claim does not survive a change of random seed. Drop it,
                  or report it with its variability. This is independent of the
                  architecture question and is the more serious finding.""")

    bridge = [r for r in rows if r["claim"].startswith("bridge_edge")
              or "bridge" in r["claim"].lower()]
    if bridge:
        bad = [r for r in bridge if r["verdict"] != "ROBUST"]
        print(f"\nBridge-node claims: {len(bridge)} compared, {len(bad)} not robust.")
        print("The manuscript states that concatenation removed the bridge nodes'\n"
              "role as mediators, so for bridge-node conclusions the ORIGINAL\n"
              "architecture is the appropriate model to report. Use the mul\n"
              "results as the primary bridge-node finding.")

    ensure_dir(RESULTS_DIR)
    out = RESULTS_DIR / f"architecture_comparison_{args.dataset}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"dataset": args.dataset,
                   "seeds": {k: sorted(v) for k, v in models.items()},
                   "n_within_pairs": len(within), "n_across_pairs": len(across),
                   "sample_size": args.sample_size, "runs": args.runs,
                   "thresholds": {"categorical_agreement": 0.75,
                                  "vector_spearman": 0.7,
                                  "across_within_margin": 0.15},
                   "summary": dict(counts), "comparisons": rows}, f, indent=2)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
