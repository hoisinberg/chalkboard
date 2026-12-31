"""Section 1: curves and their Gauss map."""

import sympy as sp

# Derivatives of a plane curve (x(t), y(t)) at a point, treated as independent symbols.
xp, yp, xpp, ypp = sp.symbols("xp yp xpp ypp", real=True)
speed = sp.sqrt(xp**2 + yp**2)
kappa = (xp * ypp - yp * xpp) / speed**3


def d_dt(expr):
    """Chain rule: d/dt of an expression in (xp, yp)."""
    return sp.diff(expr, xp) * xpp + sp.diff(expr, yp) * ypp


def test_unit_normal_turns_at_rate_kappa():
    """nu = T rotated by +90 degrees satisfies nu' = -kappa T and T' = kappa nu (d/ds)."""
    T = sp.Matrix([xp, yp]) / speed
    nu = sp.Matrix([-yp, xp]) / speed
    dT_ds = T.applyfunc(d_dt) / speed
    dnu_ds = nu.applyfunc(d_dt) / speed
    assert sp.simplify(dnu_ds + kappa * T) == sp.zeros(2, 1)
    assert sp.simplify(dT_ds - kappa * nu) == sp.zeros(2, 1)


def test_graph_formula():
    fp, fpp = sp.symbols("fp fpp", real=True)
    graph_kappa = kappa.subs({xp: 1, xpp: 0, yp: fp, ypp: fpp})
    assert sp.simplify(graph_kappa - fpp / (1 + fp**2) ** sp.Rational(3, 2)) == 0


def test_circle_and_line():
    t, r = sp.symbols("t r", positive=True)
    circle = {xp: -r * sp.sin(t), yp: r * sp.cos(t), xpp: -r * sp.cos(t), ypp: -r * sp.sin(t)}
    assert sp.simplify(kappa.subs(circle)) == 1 / r
    line = {xp: 2, yp: 3, xpp: 0, ypp: 0}
    assert kappa.subs(line) == 0
