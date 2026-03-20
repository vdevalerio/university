import sympy as sp
import numpy as np
from scipy import integrate

from ._helpers import detect_t, build_numeric_func


def compute_power_symbolic(g_expr, t_sym=None, period=None):
    """
    Compute signal power symbolically.

    Parameters
    ----------
    g_expr  : SymPy expression representing g(t)
    t_sym   : symbolic time variable (auto-detected if None)
    period  : period T0 for periodic signals (SymPy expr or number).
              If None, uses the limit definition:
              lim_{T→∞} (1/2T) ∫_{-T}^{T} g²(t) dt

    Returns
    -------
    P_g : simplified symbolic power
    """
    if t_sym is None:
        t_sym = detect_t(g_expr)

    integrand = g_expr ** 2
    print("Signal    g(t)  =", g_expr)
    print("Integrand g²(t) =", sp.expand(integrand))
    print()

    if period is not None:
        T0 = period
        P_g = sp.simplify(sp.integrate(integrand, (t_sym, 0, T0)) / T0)
        print(f"Periodic signal — period T₀ = {T0}")
    else:
        T = sp.Symbol('T', positive=True)
        integral = sp.integrate(integrand, (t_sym, -T, T))
        P_g = sp.simplify(sp.limit(integral / (2 * T), T, sp.oo))

    sp.pprint(sp.Eq(sp.Symbol('P_g'), P_g), use_unicode=True)
    return P_g


def compute_power_numerical(g_func, period=None, T_window=1e3,
                             label="g(t)", savefig=None, n_points=2000):
    """
    Compute signal power numerically.

    Parameters
    ----------
    g_func   : Python callable g(t) -> float
    period   : period T0 for periodic signals (float).
               If None, integrates over [-T_window, T_window] / (2·T_window).
    T_window : integration window for non-periodic signals (default 1000)
    label    : signal name for the plot
    savefig  : file path to save the plot (org-babel); None to suppress.
    n_points : number of points for plotting

    Returns
    -------
    P_g        : computed power
    error_norm : normalised numerical error estimate
    """
    if period is not None:
        T0 = float(period)
        t_lo, t_hi, norm = 0.0, T0, T0
        print(f"  Periodic signal — period T₀ = {T0}")
    else:
        t_lo, t_hi, norm = -T_window, T_window, 2 * T_window

    integral, error = integrate.quad(
        lambda t: g_func(float(t)) ** 2, t_lo, t_hi, limit=500
    )
    P_g = integral / norm
    error_norm = error / norm

    print(f"  Numerical power of {label}:")
    print(f"  P_g  = {P_g:.6f}")
    print(f"  Error ≈ {error_norm:.2e}")

    if savefig is not None:
        from .plotting import plot_power
        t_plot = np.linspace(t_lo, t_hi, n_points)
        g_vals = np.vectorize(lambda t: g_func(float(t)))(t_plot)
        plot_power(t_plot, g_vals, g_vals ** 2, P_g, label, savefig=savefig)

    return P_g, error_norm


def compute_power(g_expr, g_func=None, t_sym=None, period=None,
                  T_window=1e3, label="g(t)", subs=None, savefig=None):
    """
    Compute signal power symbolically and numerically, then compare.

    Parameters
    ----------
    g_expr   : SymPy expression of g(t)
    g_func   : (optional) Python callable; built via lambdify if omitted
    t_sym    : symbolic integration variable (auto-detected if None)
    period   : period T0 for periodic signals (SymPy expr, number, or None)
    T_window : numerical window for non-periodic signals (default 1000)
    label    : signal name
    subs     : dict {symbol: value} for numeric parameters
    savefig  : file path to save the power plot (org-babel); None to suppress.

    Returns
    -------
    P_sym : symbolic power expression
    P_num : numerical power value
    """
    if t_sym is None:
        t_sym = detect_t(g_expr)

    P_sym = compute_power_symbolic(g_expr, t_sym=t_sym, period=period)

    g_func_num = build_numeric_func(g_expr, t_sym, g_func, subs)
    period_num = (
        float(period.subs(subs or {})) if isinstance(period, sp.Basic) else period
    )
    P_num, _ = compute_power_numerical(
        g_func_num, period=period_num, T_window=T_window, label=label,
        savefig=savefig
    )

    P_sym_float = float(P_sym.subs(subs or {}).evalf())
    print(f"\nComparison:")
    print(f"  Symbolic : {P_sym_float:.6f}")
    print(f"  Numerical: {P_num:.6f}")
    print(f"  Diff     : {abs(P_sym_float - P_num):.2e}")

    return P_sym, P_num
