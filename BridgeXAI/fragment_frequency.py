"""
Frequency-adjusted ranking of fingerprint fragments, plus a positive/negative
pair comparison.

Addresses Reviewer 1 major 2 and Reviewer 3 major 4: the published ranking uses
    weighted_combo = sum_max * log1p(num_molecules)
which rewards prevalence, so ubiquitous one- and two-atom fragments (C, O, N, c)
float to the top. This script recomputes the ranking under four scores on the
same raw per-occurrence records:

  sum_max        sum over molecules of the per-molecule maximum score (as published)
  weighted_combo sum_max * log1p(n_mol)                               (as published)
  mean_max       sum_max / n_mol  -- prevalence-neutral
  lift           mean_max / (mean over all fragments of mean_max)     -- enrichment

and reports Spearman correlation between each score and molecule support, so the
dependence on prevalence is quantified rather than asserted.

It also splits molecules by the label of the held-out pairs they appear in and
reports mean_max separately for positive-pair and negative-pair molecules, with
the difference. Molecules occurring in both kinds of pair are counted in both.

Usage
-----
python fragment_frequency.py --dataset human \
    --raw-jsonl results3/raw_substructures_human.jsonl \
    --preprocessed preprocessed/preprocessed_human_withbitinfo.pkl \
    --method IG --min-support 5 --top-k 15
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict

import numpy as np

from paths import PREPROCESSED_DIR, RESULTS_DIR, ROOT, ensure_dir
from progress import pbar, step


def spearman(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.size < 2:
        return float("nan")
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def molecule_labels(dataset, preprocessed):
    """Map drug (molecule) index -> set of labels seen in the held-out split."""
    from utils import DataClass, DataClass_normal

    data = DataClass() if dataset == "gao" else DataClass_normal()
    data.load_preprocessed(load_path=str(preprocessed))
    pos, neg = set(), set()
    if dataset == "gao":
        edges = data.eSeqData.get("test", [])
    else:
        ids = getattr(data, "testIdList", []) or getattr(data, "validIdList", [])
        edges = [data.eSeqData[i] for i in ids]
    for e in edges:
        if len(e) < 3:
            continue
        mol, lab = int(e[1]), int(e[2])
        (pos if lab == 1 else neg).add(mol)
    print(f"Held-out molecules: {len(pos)} in positive pairs, {len(neg)} in negative pairs, "
          f"{len(pos & neg)} in both.")
    return pos, neg


def per_molecule_max(raw_jsonl, method_filter=None):
    """fragment -> {molecule_index: max score}, as in aggregate_top_substructures."""
    mol_frag_max = defaultdict(lambda: defaultdict(lambda: -1e30))
    n = 0
    total_lines = sum(1 for _ in open(raw_jsonl, "r", encoding="utf-8"))
    with open(raw_jsonl, "r", encoding="utf-8") as f:
        for line in pbar(f, total=total_lines, desc="reading records"):
            if not line.strip():
                continue
            r = json.loads(line)
            if method_filter and r.get("method") != method_filter:
                continue
            mol = int(r["molecule_index"])
            frag = r["fragment_smiles"]
            s = float(r["score"])
            if s > mol_frag_max[frag][mol]:
                mol_frag_max[frag][mol] = s
            n += 1
    print(f"Read {n} occurrence records covering {len(mol_frag_max)} distinct fragments.")
    return mol_frag_max


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["gao", "human", "celegans"], required=True)
    ap.add_argument("--raw-jsonl", default=None,
                    help="results3/raw_substructures_<dataset>.jsonl from Raw_afin.py")
    ap.add_argument("--preprocessed", default=None,
                    help="Needed only for the positive/negative split")
    ap.add_argument("--method", default=None, help="e.g. IG; default = all methods pooled")
    ap.add_argument("--min-support", type=int, default=5,
                    help="Minimum number of molecules a fragment must occur in")
    ap.add_argument("--min-heavy-atoms", type=int, default=0,
                    help="Drop fragments whose SMILES has fewer heavy-atom symbols "
                         "than this (crude filter for trivial singletons)")
    ap.add_argument("--top-k", type=int, default=15)
    ap.add_argument("--no-pos-neg", action="store_true")
    args = ap.parse_args()

    raw = args.raw_jsonl or str(ROOT / "results3" / f"raw_substructures_{args.dataset}.jsonl")
    mol_frag_max = per_molecule_max(raw, args.method)

    pos, neg = (set(), set())
    if not args.no_pos_neg:
        pre = args.preprocessed or str(
            PREPROCESSED_DIR / f"preprocessed_{args.dataset}_withbitinfo.pkl")
        pos, neg = molecule_labels(args.dataset, pre)

    rows = []
    for frag, mols in pbar(list(mol_frag_max.items()), desc="scoring fragments"):
        n_mol = len(mols)
        if n_mol < args.min_support:
            continue
        if args.min_heavy_atoms:
            heavy = sum(1 for ch in frag if ch.isalpha())
            if heavy < args.min_heavy_atoms:
                continue
        vals = np.array(list(mols.values()), dtype=float)
        sum_max = float(vals.sum())
        mean_max = float(vals.mean())
        row = {
            "smiles": frag,
            "num_molecules": n_mol,
            "score_sum_max": sum_max,
            "weighted_combo": sum_max * math.log1p(n_mol),
            "mean_max": mean_max,
        }
        if pos or neg:
            pv = [v for m, v in mols.items() if m in pos]
            nv = [v for m, v in mols.items() if m in neg]
            row["mean_max_pos"] = float(np.mean(pv)) if pv else None
            row["mean_max_neg"] = float(np.mean(nv)) if nv else None
            row["n_pos"], row["n_neg"] = len(pv), len(nv)
            if pv and nv:
                row["pos_minus_neg"] = row["mean_max_pos"] - row["mean_max_neg"]
        rows.append(row)

    if not rows:
        raise SystemExit("No fragments passed the filters; lower --min-support.")

    grand_mean = float(np.mean([r["mean_max"] for r in rows]))
    for r in rows:
        r["lift"] = r["mean_max"] / grand_mean if grand_mean else float("nan")

    support = [r["num_molecules"] for r in rows]
    corr = {s: spearman([r[s] for r in rows], support)
            for s in ("score_sum_max", "weighted_combo", "mean_max", "lift")}

    print(f"\n{len(rows)} fragments with support >= {args.min_support}.")
    print("Spearman correlation of each score with molecule support:")
    for s, c in corr.items():
        print(f"  {s:<16} rho = {c:+.3f}")

    out = {"dataset": args.dataset, "method": args.method,
           "min_support": args.min_support,
           "min_heavy_atoms": args.min_heavy_atoms,
           "n_fragments": len(rows),
           "spearman_score_vs_support": corr,
           "grand_mean_of_mean_max": grand_mean, "rankings": {}}

    for score in ("score_sum_max", "weighted_combo", "mean_max", "lift"):
        top = sorted(rows, key=lambda r: r[score], reverse=True)[:args.top_k]
        out["rankings"][f"top_by_{score}"] = top
        print(f"\nTop {args.top_k} by {score}:")
        for r in top:
            extra = ""
            if r.get("pos_minus_neg") is not None:
                extra = (f"  pos={r['mean_max_pos']:.4g} neg={r['mean_max_neg']:.4g} "
                         f"diff={r['pos_minus_neg']:+.4g}")
            print(f"  {r['smiles']:<28} n_mol={r['num_molecules']:<6} "
                  f"{score}={r[score]:.4g}{extra}")
    out["rankings"]["low_by_mean_max"] = sorted(rows, key=lambda r: r["mean_max"])[:args.top_k]

    if pos and neg:
        diffs = [r["pos_minus_neg"] for r in rows if r.get("pos_minus_neg") is not None]
        if diffs:
            out["pos_neg_summary"] = {
                "n_fragments_with_both": len(diffs),
                "mean_difference": float(np.mean(diffs)),
                "sd_difference": float(np.std(diffs)),
                "fraction_higher_in_positive": float(np.mean(np.asarray(diffs) > 0)),
            }
            print("\nPositive vs negative pairs "
                  f"({len(diffs)} fragments present in both): "
                  f"mean difference {np.mean(diffs):+.4g} "
                  f"(sd {np.std(diffs):.4g}); "
                  f"{100*np.mean(np.asarray(diffs) > 0):.1f}% of fragments score higher "
                  "on positive-pair molecules.")

    ensure_dir(RESULTS_DIR)
    # The heavy-atom-filtered run is a separate supplementary result, so it must
    # not overwrite the unfiltered one that Table 4b is built from.
    suffix = f"_minheavy{args.min_heavy_atoms}" if args.min_heavy_atoms > 0 else ""
    path = RESULTS_DIR / f"fragment_frequency_{args.dataset}{suffix}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
