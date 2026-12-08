"""
Recompute every number in Table 1 directly from the preprocessed pickles, so the
table can be verified rather than transcribed.

Addresses Reviewer 1 minor 4 and Reviewer 3 minor 1-2: it prints the drug/protein
atom and residue counts under both counting conventions (entities that take part
in at least one interaction, and the full catalog), the duplicacy index with its
formula, and each warm-entity percentage with its explicit denominator and the
name of the split it refers to.

Definitions used here, which match the table:
  duplicacy index (entity)  = (total interactions) / (unique entities occurring
                               in at least one interaction)
                            = mean interactions per entity
  warm protein fraction     = (held-out pairs whose protein also occurs in the
                               training split) / (held-out pairs)
  warm drug fraction        = same, for the drug side

Usage
-----
python dataset_stats.py --dataset gao \
    --preprocessed preprocessed/preprocessed_gao_withbitinfo.pkl
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np

from paths import PREPROCESSED_DIR, RESULTS_DIR, ensure_dir
from progress import pbar, step


def get_splits(data, dataset):
    """Return {split_name: list of [protein_id, drug_id, label]}."""
    if dataset == "gao":
        return {k: list(v) for k, v in data.eSeqData.items() if len(v) > 0}
    splits = {}
    for name, attr in (("train", "trainIdList"), ("valid", "validIdList"),
                       ("test", "testIdList")):
        ids = getattr(data, attr, None)
        if ids is not None and len(ids) > 0:
            splits[name] = [list(data.eSeqData[i]) for i in ids]
    return splits


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["gao", "human", "celegans"], required=True)
    ap.add_argument("--preprocessed", default=None)
    ap.add_argument("--plot", action="store_true",
                    help="Also write the Fig. 2 frequency panels for this dataset")
    args = ap.parse_args()

    from utils import DataClass, DataClass_normal

    pre = args.preprocessed or str(
        PREPROCESSED_DIR / f"preprocessed_{args.dataset}_withbitinfo.pkl")
    step(f"loading {pre}")
    data = DataClass() if args.dataset == "gao" else DataClass_normal()
    data.load_preprocessed(load_path=pre)

    splits = get_splits(data, args.dataset)
    all_edges = [e for v in splits.values() for e in v]
    prot_ids = [int(e[0]) for e in all_edges]
    drug_ids = [int(e[1]) for e in all_edges]
    prot_in = set(prot_ids)
    drug_in = set(drug_ids)
    n_edges = len(all_edges)

    pSeq = list(getattr(data, "pSeqData", []))
    dSeq = list(getattr(data, "dSeqData", []))

    def residues(ids):
        return int(sum(len(pSeq[i]) for i in ids if i < len(pSeq)))

    def atoms(ids):
        return int(sum(len(dSeq[i]) for i in ids if i < len(dSeq)))

    all_p = range(len(pSeq))
    all_d = range(len(dSeq))

    out = {"dataset": args.dataset, "preprocessed": pre}
    print(f"\n===== Table 1 recomputed: {args.dataset} =====")
    print("Format: value for entities occurring in interactions (value for the full catalog)\n")

    def row(label, a, b):
        print(f"{label:<42} {a}  ({b})")
        out[label] = {"in_interactions": a, "full_catalog": b}

    row("# Unique proteins", len(prot_in), len(pSeq))
    row("# Unique drugs", len(drug_in), len(dSeq))
    row("# Total amino acids", residues(prot_in), residues(all_p))
    row("# Total drug atoms (SMILES chars)", atoms(drug_in), atoms(all_d))
    row("Average protein sequence length",
        round(residues(prot_in) / max(len(prot_in), 1), 2),
        round(residues(all_p) / max(len(pSeq), 1), 2))
    row("Average drug sequence length",
        round(atoms(drug_in) / max(len(drug_in), 1), 2),
        round(atoms(all_d) / max(len(dSeq), 1), 2))
    print("\nNote: 'total drug atoms' counts characters of the stored drug sequence, "
          "the same quantity divided by the drug count to give the average length. "
          "The catalog value must be the LARGER of the two whenever the catalog is "
          "a superset of the interacting drugs.")

    print("\n--- Splits ---")
    out["splits"] = {}
    for name, edges in splits.items():
        labs = Counter(int(e[2]) for e in edges)
        print(f"{name:<8} {len(edges):>8} pairs  ({labs.get(1,0)} pos / {labs.get(0,0)} neg)")
        out["splits"][name] = {"n": len(edges), "pos": labs.get(1, 0), "neg": labs.get(0, 0)}

    train = splits.get("train", [])
    train_p = set(int(e[0]) for e in train)
    train_d = set(int(e[1]) for e in train)
    print("\n--- Warm-entity fractions (denominator = pairs in that split) ---")
    out["warm"] = {}
    for name, edges in splits.items():
        if name == "train" or not edges:
            continue
        wp = sum(1 for e in edges if int(e[0]) in train_p) / len(edges)
        wd = sum(1 for e in edges if int(e[1]) in train_d) / len(edges)
        print(f"{name:<8} protein warm {100*wp:6.1f} %   drug warm {100*wd:6.1f} %   "
              f"(n = {len(edges)})")
        out["warm"][name] = {"protein_warm_pct": round(100 * wp, 1),
                             "drug_warm_pct": round(100 * wd, 1),
                             "denominator_pairs": len(edges)}

    print("\n--- Duplicacy index = total interactions / unique entities in interactions ---")
    dup_p = n_edges / max(len(prot_in), 1)
    dup_d = n_edges / max(len(drug_in), 1)
    print(f"protein {dup_p:.2f}   (= {n_edges} / {len(prot_in)})")
    print(f"drug    {dup_d:.2f}   (= {n_edges} / {len(drug_in)})")
    out["duplicacy"] = {"total_interactions": n_edges,
                        "protein": round(dup_p, 2), "drug": round(dup_d, 2)}

    pc, dc = Counter(prot_ids), Counter(drug_ids)
    ge2_p = sum(1 for v in pc.values() if v >= 2) / max(len(pc), 1)
    ge2_d = sum(1 for v in dc.values() if v >= 2) / max(len(dc), 1)
    print(f"\n% proteins with >= 2 interactions: {100*ge2_p:.1f} %   "
          f"max edges/protein: {max(pc.values()) if pc else 0}")
    print(f"% drugs    with >= 2 interactions: {100*ge2_d:.1f} %   "
          f"max edges/drug:    {max(dc.values()) if dc else 0}")
    out["hubs"] = {"pct_proteins_ge2": round(100 * ge2_p, 1),
                   "pct_drugs_ge2": round(100 * ge2_d, 1),
                   "max_edges_per_protein": int(max(pc.values())) if pc else 0,
                   "max_edges_per_drug": int(max(dc.values())) if dc else 0}

    aa = Counter()
    for i in pbar(sorted(prot_in), desc="residue composition"):
        if i < len(pSeq):
            aa.update(pSeq[i])
    total_aa = sum(aa.values())
    bins = {"Aliphatic (A,V,L,I,M)": "AVLIM", "Polar uncharged (S,T,N,Q)": "STNQ",
            "Positive (K,R,H)": "KRH", "Aromatic (F,Y,W)": "FYW",
            "Sulfur (C,M)": "CM", "Special (G,P)": "GP", "Acidic (D,E)": "DE"}
    print("\n--- Residue composition (interacting proteins) ---")
    out["composition"] = {}
    for label, letters in bins.items():
        pct = 100 * sum(aa.get(c, 0) for c in letters) / max(total_aa, 1)
        print(f"{label:<28} {pct:5.2f} %")
        out["composition"][label] = round(pct, 2)
    out["n_unique_amino_acid_tokens"] = len(aa)
    print(f"\n# unique amino-acid tokens in interacting proteins: {len(aa)}")

    atom_counts = Counter()
    for i in pbar(sorted(drug_in), desc="atom composition"):
        if i < len(dSeq):
            seq = dSeq[i]
            # dSeqData holds a LIST of SMILES tokens.  str() on it would count the
            # list's own punctuation -- quotes, commas, spaces and the outer
            # brackets -- which swamps the real symbols (they made up ~79% of the
            # counts before this fix).  Iterate the tokens themselves instead.
            atom_counts.update(seq if isinstance(seq, (list, tuple)) else str(seq))
    out["n_unique_drug_tokens"] = len(atom_counts)

    if args.plot:
        import plotstyle  # noqa: F401  (restyles all figures)
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 1, figsize=(14, 8))
        for ax, counts, title in (
            (axes[0], aa, "Amino-acid frequencies (interacting proteins)"),
            (axes[1], atom_counts, "Atom-symbol frequencies (interacting drugs)")):
            total = sum(counts.values()) or 1
            items = sorted(counts.items(), key=lambda kv: -kv[1])
            ax.bar([k for k, _ in items], [100 * v / total for _, v in items])
            ax.set_title(f"{title} - {args.dataset}")
            ax.set_ylabel("Frequency (%)")
            ax.tick_params(axis="x", rotation=90)
        plotstyle.label_all(fig)
        fig.tight_layout()
        ensure_dir(RESULTS_DIR)
        plotstyle.save(fig, str(RESULTS_DIR / f"fig2_frequencies_{args.dataset}.png"))
        plt.close(fig)
        out["frequency_table"] = {
            "amino_acid_pct": {k: round(100 * v / max(sum(aa.values()), 1), 4)
                               for k, v in sorted(aa.items(), key=lambda kv: -kv[1])},
            "atom_symbol_pct": {k: round(100 * v / max(sum(atom_counts.values()), 1), 4)
                                for k, v in sorted(atom_counts.items(), key=lambda kv: -kv[1])},
        }

    ensure_dir(RESULTS_DIR)
    path = RESULTS_DIR / f"dataset_stats_{args.dataset}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
