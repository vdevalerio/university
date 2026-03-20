"""
Internal helpers shared across utils modules.
Not part of the public API.
"""
import sympy as sp
import numpy as np


def detect_t(expr):
    """Return the time symbol from a SymPy expression, preferring 't'."""
    free = expr.free_symbols
    for candidate in free:
        if candidate.name == 't':
            return candidate
    return next(iter(free)) if free else sp.Symbol('t')


def to_float_limit(v):
    """Convert a SymPy / numpy infinity value to a Python float."""
    try:
        if v == sp.oo:  return  np.inf
        if v == -sp.oo: return -np.inf
    except Exception:
        pass
    return float(v)


def build_numeric_func(g_expr, t_sym, g_func, subs):
    """
    Return a pure Python callable for g_expr.

    Uses g_func directly if provided and g_expr has no extra free symbols.
    Otherwise substitutes `subs` into g_expr and calls sp.lambdify.

    Raises ValueError if free symbols remain after substitution.
    """
    extra_syms = g_expr.free_symbols - {t_sym}
    if g_func is not None and not extra_syms:
        return g_func

    g_num = g_expr.subs(subs or {})
    remaining = g_num.free_symbols - {t_sym}
    if remaining:
        raise ValueError(
            f"g_expr still has free symbols {remaining} after substitution. "
            f"Pass subs={{symbol: value}} for all parameters."
        )
    return sp.lambdify(t_sym, g_num, modules='numpy')
