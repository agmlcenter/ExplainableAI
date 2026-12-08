"""
Larger, uniform figure typography for the revised manuscript figures.

Addresses Reviewer 1 minor 6: axis labels, legends and panel titles in Figs. 2
and 4-7 were smaller than the manuscript body text. Import this module before
any plotting call and the whole figure set is restyled at once:

    import plotstyle            # applies the settings on import
    import run_xai              # then run the analysis as usual

or from the command line:

    python -c "import plotstyle" && python run_xai.py ...

Use panel_label(ax, 'a') to stamp panel identifiers so captions and Results text
can refer to them (Reviewer 1 minor 6).
"""
from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt

# Figures are printed at roughly text width; 12 pt base keeps labels at about the
# same size as the manuscript body text after scaling.
RC = {
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "lines.linewidth": 1.8,
}

matplotlib.rcParams.update(RC)


def panel_label(ax, letter, x=-0.12, y=1.06, **kwargs):
    """Stamp a bold panel identifier (a, b, c, ...) on an axes."""
    ax.text(x, y, f"({letter})", transform=ax.transAxes,
            fontsize=15, fontweight="bold", va="bottom", ha="left", **kwargs)
    return ax


def _is_panel(ax):
    """True for a real data panel, False for a colorbar or other decoration.

    A colorbar is an axes too, so labelling every entry of fig.get_axes() would
    shift the letters out of step with the captions.
    """
    if getattr(ax, "get_label", lambda: "")() == "<colorbar>":
        return False
    # A colorbar created by fig.colorbar carries this attribute on modern
    # matplotlib; on older versions the label check above is the fallback.
    return not hasattr(ax, "_colorbar")


def label_all(fig, start="a", skip_single=True):
    """Label every data panel of a figure in creation order.

    Colorbars are skipped. A single-panel figure is left alone by default:
    stamping "(a)" on a figure that has no (b) is noise, and no caption in the
    paper refers to a panel of a one-panel figure.
    """
    o = ord(start)
    axes = [ax for ax in fig.get_axes() if _is_panel(ax)]
    if skip_single and len(axes) < 2:
        return fig
    for i, ax in enumerate(axes):
        panel_label(ax, chr(o + i))
    return fig


def save(fig, path):
    fig.savefig(path, dpi=RC["savefig.dpi"], bbox_inches="tight")
    print(f"Saved figure: {path}")
    return path


def capture_shows(outdir="results/figures", prefix="fig"):
    """Replace plt.show() so every figure is written to disk instead of being
    displayed. Needed for unattended runs: the analysis functions call
    plt.show(), which silently discards the figure under a headless backend.

    Returns the list that accumulates the saved paths.
    """
    import os
    os.makedirs(outdir, exist_ok=True)
    saved = []
    counter = {"n": 0}
    original_show = plt.show

    def _show(*args, **kwargs):
        fig = plt.gcf()
        if fig.get_axes():
            counter["n"] += 1
            path = os.path.join(outdir, f"{prefix}_{counter['n']:03d}.png")
            # NOTE: panel letters are deliberately NOT stamped here. Figs. 4-7
            # of the paper are composites assembled from several of these saved
            # figures (one run per dataset), so lettering each file separately
            # would put a second "(a)" inside the finished composite. Call
            # label_all(fig) when assembling, or letter the composite directly.
            try:
                fig.savefig(path, dpi=RC["savefig.dpi"], bbox_inches="tight")
                saved.append(path)
                print(f"[figure saved] {path}")
            except Exception as e:
                print(f"[figure save failed] {e}")
        plt.close(fig)

    plt.show = _show
    _show.original = original_show
    return saved
