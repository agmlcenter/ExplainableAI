# -*- coding: utf-8 -*-
"""Compose manuscript Figures 4-7 from the regenerated per-analysis PNGs.

Built from the runs of the architecture named in ARCH below.  For each panel the
stamped matplotlib title is cropped off and replaced by a title written here,
so that dataset names follow the manuscript's convention (Gao, Human,
C. elegans) instead of the run tag (Celegans).  Nothing inside the axes is
touched: only cropping, scaling, lettering and titling.
"""
import argparse
import os
from pathlib import Path

import matplotlib
from PIL import Image, ImageDraw, ImageFont

from paths import RESULTS_DIR, ROOT, ensure_dir

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--arch", choices=["cat", "mul"], default="cat",
                help="Which architecture's panels to compose: 'cat' is the "
                     "modified concatenation fusion analysed in the paper, "
                     "'mul' the original BridgeDPI product fusion")
ap.add_argument("--figures", default=str(RESULTS_DIR / "figures"),
                help="Directory holding the per-analysis PNGs")
ap.add_argument("--out-dir", default=str(ROOT / "figures_paper"),
                help="Where to write 4.png .. 7.png")
args = ap.parse_args()

FIG = args.figures
DEST = str(ensure_dir(Path(args.out_dir)))

# DejaVu ships with matplotlib, so the fonts are found wherever it is installed.
FDIR = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
BOLD = os.path.join(FDIR, "DejaVuSans-Bold.ttf")
REG = os.path.join(FDIR, "DejaVuSans.ttf")

ARCH = args.arch
GUT = 40
CEL = u"C. elegans"
DASH = u"\u2013"


import numpy as np


def _ink_rows(im, tol=248):
    a = np.asarray(im.convert("L"))
    return (a < tol).any(axis=1), (a < tol).any(axis=0)


def ink_bands(im, tol=248, step=2):
    rows, _ = _ink_rows(im, tol)
    bands, s = [], None
    for y, v in enumerate(rows):
        if v and s is None:
            s = y
        elif not v and s is not None:
            bands.append((s, y))
            s = None
    if s is not None:
        bands.append((s, len(rows)))
    return bands


def trim(im, tol=248):
    rows, cols = _ink_rows(im, tol)
    if not rows.any():
        return im
    ys = np.flatnonzero(rows)
    xs = np.flatnonzero(cols)
    h, w = im.size[1], im.size[0]
    return im.crop((max(0, int(xs[0]) - 4), max(0, int(ys[0]) - 4),
                    min(w, int(xs[-1]) + 5), min(h, int(ys[-1]) + 5)))


def strip_title(im, max_frac=0.12):
    """Erase the stamped matplotlib title, leaving everything else intact.

    The rows of the title are located from the central columns only, because a
    long rotated y-axis label can overflow above the axes at the left edge and
    merge with the title band.  Inside those rows every run of ink is painted
    over except a narrow run hugging the left edge, which is that y-label.
    """
    w, h = im.size
    ink = np.asarray(im.convert("L")) < 248
    centre_rows = ink[:, int(0.12 * w):int(0.96 * w)].any(axis=1)

    s0 = e0 = None
    for y, v in enumerate(centre_rows):
        if v and s0 is None:
            s0 = y
        elif not v and s0 is not None:
            e0 = y
            break
    if s0 is None or e0 is None:
        return im
    if (e0 - s0) > max_frac * h or s0 > 0.15 * h:
        return im

    col = ink[s0:e0, :].any(axis=0)
    runs, start, gap = [], None, 0
    for x in range(w):
        if col[x]:
            if start is None:
                start = x
            gap = 0
        elif start is not None:
            gap += 1
            if gap > 0.015 * w:
                runs.append((start, x - gap))
                start = None
    if start is not None:
        runs.append((start, w))

    out = im.copy()
    d = ImageDraw.Draw(out)
    erased = 0
    for x0, x1 in runs:
        if x0 <= 0.06 * w and (x1 - x0) <= 0.08 * w:
            continue                      # top of the rotated y-axis label
        d.rectangle([max(0, x0 - 8), max(0, s0 - 8),
                     min(w, x1 + 8), min(h, e0 + 8)], fill="white")
        erased += 1
    return out if erased else im


def panel(path, letter, title):
    """Trim, drop the stamped title, then add a lettered title band.

    Type is sized from the panel height, not its width: panels in one row are
    scaled to a common height, so height-proportional type ends up the same
    size on the page in every panel of the figure.
    """
    im = strip_title(trim(Image.open(path).convert("RGB")))
    w, h = im.size
    tpx = max(30, int(0.048 * h))
    f = ImageFont.truetype(REG, tpx)
    probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    while tpx > 24 and probe.textlength(title, font=f) > 0.97 * w:
        tpx -= 2
        f = ImageFont.truetype(REG, tpx)
    lpx = int(max(30, int(0.048 * h)) * 1.5)
    band = int(lpx * 1.5)
    pad_l = int(lpx * 1.9)

    out = Image.new("RGB", (w + pad_l, h + band), "white")
    out.paste(im, (pad_l, band))
    d = ImageDraw.Draw(out)
    d.text((6, int(band * 0.10)), "(%s)" % letter, fill="black",
           font=ImageFont.truetype(BOLD, lpx))
    tw = d.textlength(title, font=f)
    d.text((pad_l + max(0, (w - tw) / 2.0), int(band * 0.42)), title,
           fill="black", font=f)
    return out


def hconcat(ims):
    H = max(i.size[1] for i in ims)
    sc = [i.resize((max(1, int(i.size[0] * H / float(i.size[1]))), H),
                   Image.LANCZOS) for i in ims]
    W = sum(i.size[0] for i in sc) + GUT * (len(sc) - 1)
    out = Image.new("RGB", (W, H), "white")
    x = 0
    for i in sc:
        out.paste(i, (x, 0))
        x += i.size[0] + GUT
    return out


def vconcat(rows):
    W = max(r.size[0] for r in rows)
    sc = [r.resize((W, max(1, int(r.size[1] * W / float(r.size[0])))),
                   Image.LANCZOS) for r in rows]
    H = sum(r.size[1] for r in sc) + GUT * (len(sc) - 1)
    out = Image.new("RGB", (W, H), "white")
    y = 0
    for r in sc:
        out.paste(r, (0, y))
        y += r.size[1] + GUT
    return out


def build(name, rows, maxpx=4600):
    out = vconcat([hconcat(r) for r in rows])
    if out.size[0] > maxpx:
        out = out.resize((maxpx, int(out.size[1] * maxpx / float(out.size[0]))),
                         Image.LANCZOS)
    p = os.path.join(DEST, name)
    out.save(p, dpi=(300, 300))
    print("%-7s %5dx%-5d aspect %.2f" % (name, out.size[0], out.size[1],
                                         out.size[0] / float(out.size[1])))


def F(s):
    return os.path.join(FIG, s)


DS = [("gao", "Gao"), ("human", "Human"), ("celegans", CEL)]

# ---- Figure 4: bridge-node similarity ------------------------------------
build("4.png", [
    [panel(F("%s_bridge_%s_003.png" % (k, ARCH)), L,
           u"%s %s average node-to-node (bridge) importance" % (n, DASH))
     for L, (k, n) in zip("abc", DS)],
    [panel(F("gao_bridge_%s_001.png" % ARCH), "d",
           u"Gao %s node importance (row sum)" % DASH),
     panel(F("gao_bridge_%s_002.png" % ARCH), "e",
           u"Gao %s node importance (row mean)" % DASH)],
    [panel(F("gao_bridge_%s_004.png" % ARCH), "f",
           u"Gao %s degree strength of the learned bridge nodes" % DASH),
     panel(F("gao_bridge_%s_005.png" % ARCH), "g",
           u"Gao %s binary degree of the learned bridge nodes" % DASH)],
])

# ---- Figure 5: edge level, GCN input adjacency ---------------------------
build("5.png", [
    [panel(F("gao_gcn-edge_%s_001.png" % ARCH), "a",
           u"Gao %s per-edge IG attribution, GCN input adjacency" % DASH)],
    [panel(F("gao_gcn-edge_%s_002.png" % ARCH), "b",
           u"Gao %s top-K edge removal, GCN input adjacency" % DASH)],
])

# ---- Figure 6: GCN output -------------------------------------------------
build("6.png", [
    [panel(F("%s_gcn-output_%s_004.png" % (k, ARCH)), L1,
           u"%s %s GCN output: mean |attribution| by method" % (n, DASH)),
     panel(F("%s_gcn-output_%s_010.png" % (k, ARCH)), L2,
           u"%s %s GCN output: top-k latent ablation" % (n, DASH))]
    for (L1, L2), (k, n) in zip(["ab", "cd", "ef"], DS)
])

# ---- Figure 7: GCN input, concatenated nodes ------------------------------
build("7.png", [
    [panel(F("%s_gcn-input_%s_019.png" % (k, ARCH)), L1,
           u"%s %s concatenated nodes: mean |attribution| by method"
           % (n, DASH)),
     panel(F("%s_gcn-input_%s_026.png" % (k, ARCH)), L2,
           u"%s %s leave-one-side ablation" % (n, DASH))]
    for (L1, L2), (k, n) in zip(["ab", "cd", "ef"], DS)
])
