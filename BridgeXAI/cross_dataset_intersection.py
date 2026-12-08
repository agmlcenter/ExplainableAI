"""
Turn the saved consensus indices into named features, and compute the
"Top intersections" rows of Table 4 explicitly.

Addresses Reviewer 1 major 2 ("define every intersection explicitly and provide
the underlying rankings, cutoffs, and intersection sizes") and Reviewer 3
major 3 ("Section 4.3 does not report the actual top-k thresholds").

For each modality it reports, per cutoff k:
  * the per-dataset consensus set size (occlusion AND all five methods)
  * the consensus members, named (k-mer strings, amino-acid letters, or indices)
  * the intersection of the three per-dataset consensus sets, named

Run after the run_xai `raw` / `protein-emb` / `atom-fea` analyses have written
their JSON files into results/.

Usage
-----
python cross_dataset_intersection.py
python cross_dataset_intersection.py --modality aminoCtr --k 500
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import OrderedDict

from paths import PREPROCESSED_DIR, RESULTS_DIR, ensure_dir

DATASETS = ["gao", "human", "celegans"]


def load_vocab(dataset, modality):
    """index -> readable token, when a vocabulary is available."""
    pkl = PREPROCESSED_DIR / f"preprocessed_{dataset}_withbitinfo.pkl"
    if not pkl.exists():
        return None
    try:
        from utils import DataClass, DataClass_normal
        data = DataClass() if dataset == "gao" else DataClass_normal()
        data.load_preprocessed(load_path=str(pkl))
    except Exception as e:
        print(f"  (could not load {pkl.name} for naming: {e})")
        return None
    if modality == "aminoCtr":
        names = getattr(data, "pContFeatNames", None)
        if names is None:
            print(f"  (no pContFeatNames in {pkl.name}; re-run preprocessing with the "
                  f"patched utils.py to record the k-mer vocabulary)")
            return None
        return {i: n for i, n in enumerate(names)}
    if modality == "aminoacid":
        id2am = getattr(data, "id2am", None)
        if id2am is None:
            return None
        return {i: str(t) for i, t in enumerate(id2am)}
    return None


def collect(modality):
    """dataset -> {k: [indices]} from the saved overlap JSONs."""
    patterns = {
        "aminoCtr": "raw_aminoCtr_overlap_abs_{ds}_*.json",
        "atomFin": "raw_atomFin_overlap_abs_{ds}_*.json",
        "aminoacid": "protein_embedding_aa_overlap_abs_{ds}_*.json",
    }
    pat = patterns.get(modality)
    if pat is None:
        return {}
    out = {}
    for ds in DATASETS:
        files = sorted(glob.glob(str(RESULTS_DIR / pat.format(ds=ds))),
                       key=os.path.getmtime)
        if not files:
            continue
        with open(files[-1], encoding="utf-8") as f:
            payload = json.load(f)
        cons = payload.get("consensus_all", {})
        out[ds] = ({int(k): v.get("overlap_indices", []) for k, v in cons.items()},
                   os.path.basename(files[-1]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modality", choices=["aminoCtr", "atomFin", "aminoacid", "all"],
                    default="all")
    ap.add_argument("--k", type=int, default=None,
                    help="Report only this cutoff (default: every cutoff present)")
    args = ap.parse_args()

    mods = ["aminoCtr", "atomFin", "aminoacid"] if args.modality == "all" else [args.modality]
    summary = OrderedDict()

    for modality in mods:
        found = collect(modality)
        print("\n" + "=" * 68)
        print(f"MODALITY: {modality}")
        print("=" * 68)
        if not found:
            print("  no result files yet; run the corresponding run_xai analysis first")
            continue
        vocab = {ds: load_vocab(ds, modality) for ds in found}
        ks = sorted(set().union(*[set(v[0].keys()) for v in found.values()]))
        if args.k:
            ks = [k for k in ks if k == args.k]
        mod_summary = {}
        for k in ks:
            print(f"\n-- cutoff k = {k} --")
            sets = {}
            for ds, (bykey, fname) in found.items():
                idxs = bykey.get(k)
                if idxs is None:
                    continue
                sets[ds] = set(idxs)
                v = vocab.get(ds)
                named = [v[i] for i in idxs if v and i in v] if v else []
                print(f"  {ds:<9} size {len(idxs):<4} from {fname}")
                print(f"            members: {named if named else idxs}")
            if len(sets) >= 2:
                # Intersect over TOKENS, not column indices.  The k-mer and
                # amino-acid vocabularies are built per dataset and ordered by
                # frequency, so the same index denotes a different feature on
                # each benchmark and an index-space intersection compares
                # unrelated features.  Fingerprint bits have no vocabulary (the
                # hashing is shared), so those fall back to indices.
                have_vocab = all(vocab.get(d) for d in sets)
                if have_vocab:
                    tok = {d: {vocab[d][i] for i in s if i in vocab[d]}
                           for d, s in sets.items()}
                    inter_tok = set.intersection(*tok.values())
                    named = sorted(inter_tok)
                    inter_size = len(inter_tok)
                else:
                    inter_idx = set.intersection(*sets.values())
                    named = sorted(inter_idx)
                    inter_size = len(inter_idx)
                print(f"  INTERSECTION across {len(sets)} datasets: size {inter_size}"
                      f" ({'tokens' if have_vocab else 'indices'})")
                print(f"            members: {named}")
                mod_summary[str(k)] = {
                    "per_dataset_sizes": {d: len(s) for d, s in sets.items()},
                    "per_dataset_members": {
                        d: ([vocab[d][i] for i in sorted(s) if vocab.get(d) and i in vocab[d]]
                            or sorted(s)) for d, s in sets.items()},
                    "intersection_size": inter_size,
                    "intersection_members": named,
                    "intersection_space": "token" if have_vocab else "index",
                    "note": ("intersection of the per-dataset consensus sets at this "
                             "cutoff, taken over tokens where a per-dataset vocabulary "
                             "exists; NOT an intersection across representations"),
                }
        summary[modality] = mod_summary

    ensure_dir(RESULTS_DIR)
    out = RESULTS_DIR / "intersections_summary.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved: {out}")
    print("Use the printed cutoffs and set sizes to fill the TODO values in "
          "Section 3.2 and the Table 4 captions.")


if __name__ == "__main__":
    main()
