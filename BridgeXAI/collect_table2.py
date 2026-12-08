"""
Collect the new Table 2 from the checkpoints trained by step1_train_all.sh.

Evaluates every checkpoint on its dataset's held-out split, averages over seeds,
and prints ready-to-paste LaTeX rows for the four-configuration Table 2.

Usage:  python collect_table2.py
"""
from __future__ import annotations

import glob
import json
import re
from collections import defaultdict

import numpy as np
import torch

from paths import MODELS_DIR, PREPROCESSED_DIR, RESULTS_DIR, ROOT, ensure_dir
from progress import pbar, step
from metrics import Metrictor
from run_xai import _device, load_bundle

METRICS = ["ACC", "AUC", "Precision", "Recall", "F1"]
PRETTY = {"mul": "original (product)", "cat": "modified (concat)"}
DATASETS = ["gao", "human", "celegans"]
DISPLAY = {"gao": "Gao", "human": "Human", "celegans": "\\celeg{}"}


def main():
    device = _device("auto")
    pattern = re.compile(r"(gao|human|celegans)_(mul|cat)_n(\d+)_s(\d+)_[\d]+\.pkl$")
    found = defaultdict(list)
    for path in sorted(glob.glob(str(MODELS_DIR / "*.pkl"))):
        m = pattern.search(path)
        if m:
            ds, fusion, nodes, seed = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
            found[(ds, fusion, nodes)].append(path)

    if not found:
        raise SystemExit(
            "No checkpoints matching <dataset>_<fusion>_n<nodes>_s<seed>_<auc>.pkl "
            f"were found in {MODELS_DIR}. Run step1_train_all.sh first.")

    results = {}
    cache = {}
    total_ckpts = sum(len(v) for v in found.values())
    step(f"evaluating {total_ckpts} checkpoints across {len(found)} configurations")
    for (ds, fusion, nodes), paths in sorted(found.items()):
        rows = []
        for p in pbar(paths, desc=f"{ds} {fusion} n{nodes}"):
            pkl = PREPROCESSED_DIR / f"preprocessed_{ds}_withbitinfo.pkl"
            key = (ds, fusion, nodes, p)
            data, model = load_bundle(ds, pkl, p, device, fusion=fusion, node_num=nodes)
            split = "test" if (ds == "gao" or getattr(data, "testSampleNum", 0) > 0) else "valid"
            if ds == "gao":
                n = len(data.eSeqData["test"])
            else:
                n = len(data.testIdList) if split == "test" else len(data.validIdList)
            y_pre, y = model.calculate_y_prob_by_iterator(
                data.one_epoch_batch_data_stream(batchSize=n, type=split, device=device))
            mt = Metrictor()
            mt.set_data(y_pre, y)
            rows.append({k: float(mt._reporter_[k]()) for k in METRICS})
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        agg = {k: (float(np.mean([r[k] for r in rows])),
                   float(np.std([r[k] for r in rows]))) for k in METRICS}
        results[f"{ds}|{fusion}|{nodes}"] = {"n_seeds": len(rows), "metrics": agg}
        label = f"{DISPLAY[ds]} {PRETTY[fusion]}, {'with' if nodes else 'no'} bridge"
        print(f"{label:<42} n={len(rows)}  " +
              "  ".join(f"{k}={agg[k][0]:.4f}±{agg[k][1]:.4f}" for k in METRICS))

    print("\n% ---- paste into Table 2 ----")
    for ds in DATASETS:
        for fusion in ("mul", "cat"):
            for nodes in (64, 0):
                key = f"{ds}|{fusion}|{nodes}"
                if key not in results:
                    continue
                a = results[key]["metrics"]
                label = (f"{DISPLAY[ds]} {PRETTY[fusion]} "
                         f"{'w/ Bridge' if nodes else 'w/o Bridge'}")
                cells = " & ".join(
                    f"\\makecell{{{a[k][0]:.4f}\\\\$\\pm${a[k][1]:.4f}}}" for k in METRICS)
                print(f"{label} & {cells}\\\\[2pt]")
        print("\\midrule")

    ensure_dir(RESULTS_DIR)
    out = RESULTS_DIR / "table2_four_configurations.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
