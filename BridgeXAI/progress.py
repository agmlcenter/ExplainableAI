"""
One progress-bar helper for the whole project.

Uses tqdm when it is installed and falls back to a plain printed counter when it
is not, so no script ever fails merely because tqdm is missing. Bars write to
stderr, which keeps them out of the JSON and log text that gets parsed.

    from progress import pbar
    for item in pbar(items, desc="molecules"):
        ...
"""
from __future__ import annotations

import sys
import time

try:
    from tqdm.auto import tqdm as _tqdm
    HAVE_TQDM = True
except Exception:                      # tqdm missing or broken
    _tqdm = None
    HAVE_TQDM = False


class _Fallback:
    """Minimal stand-in for tqdm: prints a counter every few seconds."""

    def __init__(self, iterable=None, total=None, desc="", **_):
        self.iterable = iterable
        self.total = total if total is not None else (
            len(iterable) if hasattr(iterable, "__len__") else None)
        self.desc = desc
        self.n = 0
        self._t0 = time.time()
        self._last = 0.0

    def _draw(self, final=False):
        now = time.time()
        if not final and now - self._last < (2.0 if sys.stderr.isatty() else 10.0):
            return
        self._last = now
        elapsed = now - self._t0
        if self.total:
            pct = 100.0 * self.n / self.total
            eta = (elapsed / self.n * (self.total - self.n)) if self.n else 0.0
            msg = (f"\r{self.desc}: {self.n}/{self.total} ({pct:5.1f}%) "
                   f"elapsed {elapsed:6.1f}s eta {eta:6.1f}s")
        else:
            msg = f"\r{self.desc}: {self.n} elapsed {elapsed:6.1f}s"
        # newline rather than carriage return when writing to a file, so the
        # captured log stays readable
        sys.stderr.write(msg + ("\n" if (final or not sys.stderr.isatty()) else ""))
        sys.stderr.flush()

    def __iter__(self):
        for item in (self.iterable or []):
            yield item
            self.n += 1
            self._draw()
        self._draw(final=True)

    def update(self, k=1):
        self.n += k
        self._draw()

    def set_description(self, d):
        self.desc = d

    def set_postfix_str(self, _s):
        pass

    def close(self):
        self._draw(final=True)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
        return False


IS_TTY = sys.stderr.isatty()


def pbar(iterable=None, total=None, desc="", leave=True, **kwargs):
    """Progress bar over an iterable, or a manual bar when iterable is None.

    When stderr is a terminal the bar refreshes often. When it is redirected to
    a log file it refreshes at most every 10 seconds, so a long run leaves a
    readable log instead of thousands of redraw lines.
    """
    if HAVE_TQDM:
        kwargs.setdefault("mininterval", 0.1 if IS_TTY else 10.0)
        if not IS_TTY:
            kwargs.setdefault("ascii", True)
        return _tqdm(iterable, total=total, desc=desc, leave=leave,
                     file=sys.stderr, dynamic_ncols=IS_TTY, **kwargs)
    return _Fallback(iterable, total=total, desc=desc)


def step(msg):
    """Announce a named stage on stderr, so long gaps are explained."""
    sys.stderr.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
    sys.stderr.flush()
