import sympy as sp
import numpy as np
from scipy import integrate

from ._helpers import detect_t, to_float_limit, build_numeric_func


def compute_energy_symbolic(g_expr, t_sym=None, limits=(-sp.oo, sp.oo)):
    """
    Compute signal energy symbolically via SymPy.

    Parameters
    ----------
    g_expr  : SymPy expression representing g(t)
    t_sym   : symbolic time variable (auto-detected if None)
    limits  : tuple (t_min, t_max), default (-inf, +inf)

    Returns
    -------
    E_g : simplified symbolic energy
    """
    if t_sym is None:
        t_sym = detect_t(g_expr)

    integrand = g_expr ** 2
    E_g = sp.simplify(sp.integrate(integrand, (t_sym, limits[0], limits[1])))

    print("Signal    g(t)  =", g_expr)
    print("Integrand g²(t) =", sp.expand(integrand))
    print()
    sp.pprint(sp.Eq(sp.Symbol('E_g'), E_g), use_unicode=True)
    return E_g


def compute_energy_numerical(g_func, t_min=-1e4, t_max=1e4,
                              label="g(t)", savefig=None, n_points=2000):
    """
    Compute signal energy numerically via adaptive quadrature (quad).

    Parameters
    ----------
    g_func   : Python callable g(t) -> float
    t_min    : lower limit (accepts sp.oo / np.inf)
    t_max    : upper limit (accepts sp.oo / np.inf)
    label    : signal name for the plot
    savefig  : file path to save the plot (org-babel); None to show/skip.
               Pass a path to get the plot inline; omit to suppress plotting.
    n_points : number of points for plotting

    Returns
    -------
    E_g   : computed energy
    error : numerical error estimate
    """
    t_min = to_float_limit(t_min)
    t_max = to_float_limit(t_max)

    E_g, error = integrate.quad(
        lambda t: g_func(float(t)) ** 2, t_min, t_max, limit=500
    )

    print(f"  Numerical energy of {label}:")
    print(f"  E_g  = {E_g:.6f}")
    print(f"  Error ≈ {error:.2e}")

    if savefig is not None:
        from .plotting import plot_energy
        t_lo = -10 if not np.isfinite(t_min) else t_min
        t_hi =  10 if not np.isfinite(t_max) else t_max
        t_plot = np.linspace(t_lo, t_hi, n_points)
        g_vals = np.vectorize(lambda t: g_func(float(t)))(t_plot)
        plot_energy(t_plot, g_vals, g_vals ** 2, E_g, label, savefig=savefig)

    return E_g, error


def compute_energy(g_expr, g_func=None, t_sym=None,
                   limits=(-sp.oo, sp.oo), label="g(t)", subs=None,
                   savefig=None):
    """
    Compute signal energy symbolically and numerically, then compare.

    Parameters
    ----------
    g_expr  : SymPy expression of g(t)
    g_func  : (optional) equivalent Python callable; built via lambdify if omitted
    t_sym   : symbolic integration variable (auto-detected if None)
    limits  : tuple (t_min, t_max)
    label   : signal name
    subs    : dict {symbol: value} for numeric parameter substitution
    savefig : file path to save the energy plot (org-babel); None to suppress.

    Returns
    -------
    E_sym : symbolic energy expression
    E_num : numerical energy value
    """
    if t_sym is None:
        t_sym = detect_t(g_expr)

    E_sym = compute_energy_symbolic(g_expr, t_sym=t_sym, limits=limits)

    g_func_num = build_numeric_func(g_expr, t_sym, g_func, subs)
    E_num, _ = compute_energy_numerical(
        g_func_num, t_min=limits[0], t_max=limits[1], label=label,
        savefig=savefig
    )

    E_sym_float = float(E_sym.subs(subs or {}).evalf())
    print(f"\nComparison:")
    print(f"  Symbolic : {E_sym_float:.6f}")
    print(f"  Numerical: {E_num:.6f}")
    print(f"  Diff     : {abs(E_sym_float - E_num):.2e}")

    return E_sym, E_num
