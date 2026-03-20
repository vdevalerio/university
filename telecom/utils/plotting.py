"""
Telecom-specific plotting helpers.

``plot_signals`` and the low-level ``_finish`` / ``save_fig`` helpers are
loaded from the shared university-level ``utils/plotting.py`` via an
absolute-path import so that sys.path ordering cannot cause a collision.

Telecom-specific additions (``plot_energy``, ``plot_power``) are defined here.
"""

import importlib.util as _ilu
from pathlib import Path as _Path

# ── Load shared plotting from university root ────────────────────────────────
_shared_path = _Path(__file__).resolve().parent.parent.parent / 'utils' / 'plotting.py'
_spec = _ilu.spec_from_file_location('_univ_plotting', str(_shared_path))
_mod  = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

plot_signals      = _mod.plot_signals
save_fig          = _mod.save_fig
_finish           = _mod._finish
_SAVEFIG_DEFAULTS = _mod._SAVEFIG_DEFAULTS

import matplotlib.pyplot as plt
import numpy as np


# ── Telecom-specific plots ───────────────────────────────────────────────────

def plot_energy(t_plot, g_vals, g2_vals, energy, label, savefig=None):
    """
    Plot g(t) and g²(t) side-by-side for energy visualisation.

    Parameters
    ----------
    t_plot  : time array
    g_vals  : g(t) values
    g2_vals : g²(t) values
    energy  : computed energy value (used in title annotation)
    label   : signal name
    savefig : file path to save (org-babel); ``None`` for interactive display.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(t_plot, g_vals, color='steelblue', linewidth=2)
    axes[0].set_title(f"Signal  {label}", fontsize=13)
    axes[0].set_xlabel("t")
    axes[0].set_ylabel("g(t)")
    axes[0].axhline(0, color='k', linewidth=0.6)
    axes[0].grid(True, alpha=0.3)

    axes[1].fill_between(t_plot, g2_vals, alpha=0.4, color='tomato')
    axes[1].plot(t_plot, g2_vals, color='tomato', linewidth=2)
    axes[1].set_title(
        f"Integrand  {label}²   (area = $E_g$ ≈ {energy:.4f})", fontsize=13
    )
    axes[1].set_xlabel("t")
    axes[1].set_ylabel("g²(t)")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    _finish(fig, savefig)


def plot_power(t_plot, g_vals, g2_vals, power, label, savefig=None):
    """
    Plot g(t) and g²(t) side-by-side for power visualisation.

    Parameters
    ----------
    t_plot  : time array
    g_vals  : g(t) values
    g2_vals : g²(t) values
    power   : computed power value (used in title annotation)
    label   : signal name
    savefig : file path to save (org-babel); ``None`` for interactive display.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(t_plot, g_vals, color='steelblue', linewidth=2)
    axes[0].set_title(f"Signal  {label}", fontsize=13)
    axes[0].set_xlabel("t")
    axes[0].set_ylabel("g(t)")
    axes[0].axhline(0, color='k', linewidth=0.6)
    axes[0].grid(True, alpha=0.3)

    axes[1].fill_between(t_plot, g2_vals, alpha=0.4, color='mediumseagreen')
    axes[1].plot(t_plot, g2_vals, color='mediumseagreen', linewidth=2)
    axes[1].set_title(
        f"Integrand  {label}²   ($P_g$ ≈ {power:.4f})", fontsize=13
    )
    axes[1].set_xlabel("t")
    axes[1].set_ylabel("g²(t)")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    _finish(fig, savefig)
