"""
Do my preprocessed pickles need rebuilding?

Run this before a long job. It checks each pickle for the two things the patched
preprocessing adds, and tells you plainly whether to re-run preprocessing.

    python check_preprocessed.py
"""
from __future__ import annotations

import sys

from paths import PREPROCESSED_DIR

CMD = {
    "gao": ("python main.py preprocess --dataset gao \\\n"
            "    --data-path datasets/Gao/data --out-dir preprocessed"),
    "human": ("python main.py preprocess --dataset human \\\n"
              "    --data-path datasets/Tsubaki/dataset/human/original/data.txt \\\n"
              "    --out-dir preprocessed --valid-size 0.1 --test-size 0.1 --split-seed 1"),
    "celegans": ("python main.py preprocess --dataset celegans \\\n"
                 "    --data-path datasets/Tsubaki/dataset/celegans/original/data.txt \\\n"
                 "    --out-dir preprocessed --valid-size 0.1 --test-size 0.1 --split-seed 1"),
}


def main():
    from utils import DataClass, DataClass_normal

    need = []
    for ds in ("gao", "human", "celegans"):
        path = PREPROCESSED_DIR / f"preprocessed_{ds}_withbitinfo.pkl"
        print(f"\n=== {ds} ===")
        if not path.exists():
            print(f"  MISSING: {path}")
            need.append(ds)
            continue
        try:
            d = DataClass() if ds == "gao" else DataClass_normal()
            d.load_preprocessed(load_path=str(path))
        except Exception as e:
            print(f"  FAILED TO LOAD: {e}")
            need.append(ds)
            continue

        problems = []
        if not hasattr(d, "pContFeatNames"):
            problems.append("k-mer vocabulary missing (needed to name Table 4 k-mers)")
        else:
            print(f"  k-mer vocabulary: {len(d.pContFeatNames)} entries  OK")

        if not hasattr(d, "dFinprBitInfo"):
            problems.append("fingerprint bit info missing (needed for the fragment analysis)")
        else:
            print("  fingerprint bit info: present  OK")

        if ds == "gao":
            sizes = {k: len(v) for k, v in d.eSeqData.items()}
            print(f"  splits: {sizes}")
            if not sizes.get("test"):
                problems.append("no test split")
        else:
            tr = getattr(d, "trainSampleNum", 0)
            va = getattr(d, "validSampleNum", 0)
            te = getattr(d, "testSampleNum", 0)
            print(f"  splits: train={tr} valid={va} test={te}")
            if te == 0:
                problems.append(
                    "no test fold - this pickle still uses the old two-way split, "
                    "so reported metrics would come from the early-stopping fold")

        if problems:
            for p in problems:
                print(f"  PROBLEM: {p}")
            need.append(ds)
        else:
            print("  -> up to date, no need to re-run preprocessing")

    print("\n" + "=" * 62)
    if not need:
        print("All three pickles are up to date. Do NOT re-run preprocessing.")
        print("Go straight to:  bash step1_train_all.sh")
        return 0

    print("Re-run preprocessing for: " + ", ".join(need))
    print("\nIMPORTANT: re-preprocessing changes the data, so any checkpoint")
    print("trained on the old pickle is invalid and must be retrained.\n")
    for ds in need:
        print(CMD[ds] + "\n")
    print("Then:  bash step1_train_all.sh")
    return 1


if __name__ == "__main__":
    sys.exit(main())
