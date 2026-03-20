"""
Shared plotting utilities for all notes.

Usage in any subject's Setup block:
    sys.path.insert(0, str(Path().resolve().parent))
    from utils.plotting import plot_signals, save_fig

All functions accept a ``savefig`` keyword argument.  Pass a file path
(e.g. ``savefig="my-plot.png"``) when running inside org-babel blocks so
the figure is saved and displayed inline; omit it (or pass ``None``) for
interactive use.
"""

import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

_SAVEFIG_DEFAULTS = dict(dpi=150, bbox_inches='tight')


def save_fig(fig, path):
    """Save *fig* to *path* using standard defaults, then close it."""
    import pathlib
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, **_SAVEFIG_DEFAULTS)
    plt.close(fig)


def _finish(fig, savefig):
    """Save-and-close when a path is given; show interactively otherwise."""
    if savefig:
        save_fig(fig, savefig)
    else:
        plt.show()


def plot_signals(signals, n_points=2000, cols=2, savefig=None):
    """
    Plot multiple signals in a configurable grid.

    Parameters
    ----------
    signals  : list of dicts produced by ``Signal.to_plot_dict(t_lo, t_hi)``
               Each dict has keys ``func``, ``label``, ``t_lo``, ``t_hi``.
    n_points : sample points per subplot
    cols     : grid columns
    savefig  : file path to save (org-babel); ``None`` for interactive display.
    """
    n    = len(signals)
    rows = math.ceil(n / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4 * rows))
    axes = np.array(axes).flatten()

    for ax, s in zip(axes, signals):
        t_plot = np.linspace(s['t_lo'], s['t_hi'], n_points)
        g_vals = np.vectorize(lambda tv: float(s['func'](float(tv))))(t_plot)

        ax.plot(t_plot, g_vals, color='steelblue', linewidth=2)
        ax.set_title(s['label'], fontsize=13)
        ax.set_xlabel("t")
        ax.set_ylabel("g(t)")
        ax.axhline(0, color='k', linewidth=0.6)
        ax.grid(True, alpha=0.3)

    for ax in axes[n:]:
        ax.set_visible(False)

    plt.tight_layout()
    _finish(fig, savefig)
