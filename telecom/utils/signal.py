import sympy as sp

from ._helpers import detect_t
from .energy import compute_energy, compute_energy_numerical
from .power import compute_power, compute_power_numerical


class Signal:
    """
    Represents a signal g(t) defined by a SymPy expression or a Python callable.

    SymPy-based signals support both symbolic and numerical computation.
    Callable-based signals support numerical computation only.

    Signal operations (shift, time scaling, reversal, addition, multiplication)
    always return new Signal instances and work for both types.
    """

    def __init__(self, expr, t_sym=None, label="g(t)", subs=None):
        """
        Parameters
        ----------
        expr   : SymPy expression OR Python callable
        t_sym  : SymPy time symbol (auto-detected for SymPy expressions)
        label  : human-readable signal name
        subs   : dict {symbol: value} for numeric parameter substitution
        """
        self._is_callable = callable(expr) and not isinstance(expr, sp.Basic)
        if self._is_callable:
            self._func = expr
            self.expr  = None
            self.t_sym = t_sym
        else:
            self.expr  = expr
            self.t_sym = t_sym or detect_t(expr)
        self.label = label
        self.subs  = subs or {}

    # --- Internal helpers -----------------------------------------------------

    def _to_func(self):
        """Return a pure numerical callable for this signal."""
        if self._is_callable:
            return self._func
        return sp.lambdify(self.t_sym, self.expr.subs(self.subs),
                modules='numpy')

    def to_plot_dict(self, t_lo=-10, t_hi=10):
        """Return a dict compatible with plot_signals()."""
        return {'func': self._to_func(), 'label': self.label,
                't_lo': t_lo, 't_hi': t_hi}

    # --- Plotting -------------------------------------------------------------

    def plot(self, t_lo=-10, t_hi=10, n_points=2000, savefig=None):
        """Plot g(t) over [t_lo, t_hi].  Pass savefig='path.png' for org-babel."""
        from .plotting import plot_signals
        plot_signals([self.to_plot_dict(t_lo, t_hi)], n_points=n_points, savefig=savefig)

    def plot_energy(self, t_lo, t_hi, energy, savefig=None, n_points=2000):
        """
        Plot g(t) and g^2(t) for a pre-computed energy value.
        """
        import numpy as np
        from .plotting import plot_energy as _pe
        func   = self._to_func()
        t_plot = np.linspace(t_lo, t_hi, n_points)
        g_vals = np.vectorize(lambda t: float(func(float(t))))(t_plot)
        _pe(t_plot, g_vals, g_vals ** 2, energy, self.label, savefig=savefig)

    def plot_power(self, t_lo, t_hi, power, savefig=None, n_points=2000):
        """
        Plot g(t) and g^2(t) for a pre-computed power value.
        """
        import numpy as np
        from .plotting import plot_power as _pp
        func   = self._to_func()
        t_plot = np.linspace(t_lo, t_hi, n_points)
        g_vals = np.vectorize(lambda t: float(func(float(t))))(t_plot)
        _pp(t_plot, g_vals, g_vals ** 2, power, self.label, savefig=savefig)

    # --- Energy & Power -------------------------------------------------------

    def energy(self, limits=(-sp.oo, sp.oo), subs=None, savefig=None):
        """
        Compute signal energy.

        SymPy signals  - symbolic + numerical result, returns (E_sym, E_num).
        Callable signals - numerical only, returns (E_num, error).

        Parameters
        ----------
        limits  : tuple (t_min, t_max)
        subs    : substitution dict override for this call
        savefig : file path to save the energy plot (org-babel); None to suppress.
        """
        if self._is_callable:
            return compute_energy_numerical(
                self._func, t_min=limits[0], t_max=limits[1],
                label=self.label, savefig=savefig
            )
        return compute_energy(
            self.expr, t_sym=self.t_sym, limits=limits,
            label=self.label, subs=subs or self.subs, savefig=savefig
        )

    def power(self, period=None, T_window=1e3, subs=None, savefig=None):
        """
        Compute signal power.

        SymPy signals  - symbolic + numerical result, returns (P_sym, P_num).
        Callable signals - numerical only, returns (P_num, error).

        Parameters
        ----------
        period   : period T0 for periodic signals (SymPy expr, number, or None)
        T_window : integration window for non-periodic signals
        subs     : substitution dict override for this call
        savefig  : file path to save the power plot (org-babel); None to suppress.
        """
        if self._is_callable:
            return compute_power_numerical(
                self._func, period=period, T_window=T_window,
                label=self.label, savefig=savefig
            )
        return compute_power(
            self.expr, t_sym=self.t_sym, period=period, T_window=T_window,
            label=self.label, subs=subs or self.subs, savefig=savefig
        )

    # --- Signal operations ----------------------------------------------------

    def shift(self, t0, label=None):
        """Time shift: returns Signal representing g(t − t0)."""
        lbl = label or f"{self.label}  [t−{t0}]"
        if self._is_callable:
            f = self._func
            return Signal(lambda t, _d=t0: f(t - _d), label=lbl)
        return Signal(
            self.expr.subs(self.t_sym, self.t_sym - t0),
            t_sym=self.t_sym, label=lbl, subs=self.subs
        )

    def time_scale(self, a, label=None):
        """Time scaling: returns Signal representing g(a·t)."""
        lbl = label or f"{self.label}  [{a}t]"
        if self._is_callable:
            f = self._func
            return Signal(lambda t, _a=a: f(_a * t), label=lbl)
        return Signal(
            self.expr.subs(self.t_sym, a * self.t_sym),
            t_sym=self.t_sym, label=lbl, subs=self.subs
        )

    def reverse(self, label=None):
        """Time reversal: returns Signal representing g(−t)."""
        lbl = label or f"{self.label}  [−t]"
        if self._is_callable:
            f = self._func
            return Signal(lambda t: f(-t), label=lbl)
        return Signal(
            self.expr.subs(self.t_sym, -self.t_sym),
            t_sym=self.t_sym, label=lbl, subs=self.subs
        )

    # --- Arithmetic -----------------------------------------------------------

    def __add__(self, other):
        if isinstance(other, Signal):
            lbl = f"({self.label}) + ({other.label})"
            if self._is_callable or other._is_callable:
                f1, f2 = self._to_func(), other._to_func()
                return Signal(lambda t: f1(t) + f2(t), label=lbl)
            return Signal(
                self.expr + other.expr, t_sym=self.t_sym,
                label=lbl, subs={**self.subs, **other.subs}
            )
        lbl = f"{self.label} + {other}"
        if self._is_callable:
            f = self._func
            return Signal(lambda t, _c=other: f(t) + _c, label=lbl)
        return Signal(self.expr + other, t_sym=self.t_sym, label=lbl, subs=self.subs)

    def __radd__(self, other):
        return self.__add__(other)

    def __mul__(self, other):
        if isinstance(other, Signal):
            lbl = f"({self.label})·({other.label})"
            if self._is_callable or other._is_callable:
                f1, f2 = self._to_func(), other._to_func()
                return Signal(lambda t: f1(t) * f2(t), label=lbl)
            return Signal(
                self.expr * other.expr, t_sym=self.t_sym,
                label=lbl, subs={**self.subs, **other.subs}
            )
        lbl = f"{other}·{self.label}"
        if self._is_callable:
            f = self._func
            return Signal(lambda t, _c=other: _c * f(t), label=lbl)
        return Signal(other * self.expr, t_sym=self.t_sym, label=lbl, subs=self.subs)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __neg__(self):
        return self.__mul__(-1)

    def __sub__(self, other):
        return self.__add__(-other if isinstance(other, Signal) else -other)

    def __rsub__(self, other):
        return (-self).__add__(other)

    def __repr__(self):
        if self._is_callable:
            return f"Signal(label='{self.label}', type=callable)"
        return f"Signal(expr={self.expr}, label='{self.label}')"
