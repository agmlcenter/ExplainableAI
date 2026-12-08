# -*- coding: utf-8 -*-
"""Rebuild manuscript Figure 2 from results/dataset_stats_*.json.

Layout: one row per dataset, left panel = amino-acid frequencies over
interacting proteins, right panel = atom-symbol frequencies over interacting
drugs.  Panels lettered (a)-(f), matching the caption in sn-article.tex.
Numbers are taken verbatim from the stored statistics; nothing is recomputed.
"""
import argparse
import io
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paths import RESULTS_DIR, ROOT, ensure_dir

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--results", default=str(RESULTS_DIR),
                help="Directory holding dataset_stats_<dataset>.json")
ap.add_argument("--out", default=str(ROOT / "figures_paper" / "2.png"),
                help="Where to write the composed figure")
args = ap.parse_args()

RES = args.results
OUT = args.out
ensure_dir(Path(OUT).resolve().parent)

DATASETS = [("gao", "Gao"), ("human", "Human"),
            ("celegans", "$\it{C.\ elegans}$")]
BLUE = "#1f77b4"

fig, axes = plt.subplots(3, 2, figsize=(13.0, 11.0))
letters = "abcdef"
li = 0

for r, (key, pretty) in enumerate(DATASETS):
    with io.open(os.path.join(RES, "dataset_stats_%s.json" % key),
                 encoding="utf-8") as fh:
        ft = json.load(fh)["frequency_table"]

    for c, (field, what, who) in enumerate(
            [("amino_acid_pct", "Amino-acid frequencies", "interacting proteins"),
             ("atom_symbol_pct", "Atom-symbol frequencies", "interacting drugs")]):
        d = ft[field]
        items = sorted(d.items(), key=lambda kv: -kv[1])
        labels = [k for k, _ in items]
        vals = [v for _, v in items]

        ax = axes[r][c]
        ax.bar(range(len(vals)), vals, color=BLUE, width=0.78)
        ax.set_xticks(range(len(labels)))
        n = len(labels)
        tick_fs = 13 if n <= 25 else (9 if n <= 40 else 7)
        ax.set_xticklabels(labels, rotation=90, fontsize=tick_fs)
        ax.tick_params(axis="y", labelsize=12)
        ax.set_ylabel("Frequency (%)", fontsize=13)
        title = u"%s (%s) – %s" % (what, who, pretty)
        ax.set_title(title, fontsize=13.5, pad=8)
        ax.grid(axis="y", color="0.88", linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.margins(x=0.01)
        ax.text(-0.085, 1.06, "(%s)" % letters[li], transform=ax.transAxes,
                fontsize=19, fontweight="bold", va="top", ha="left")
        li += 1

fig.tight_layout(h_pad=2.2, w_pad=2.6)
fig.savefig(OUT, dpi=300, facecolor="white")
print("wrote", OUT)

from PIL import Image

im = Image.open(OUT)
print("size", im.size, "aspect %.3f" % (im.size[0] / float(im.size[1])))
