"""Sections 2-3: first fundamental form, isometric pairs, and the Gauss map."""

import sympy as sp

from geometry import (
    first_fundamental_form,
    gaussian_curvature_extrinsic,
    numerically_zero,
    unit_normal,
)
from surfaces import (
    R,
    catenoid,
    cylinder,
    f_generic,
    graph,
    helicoid,
    r,
    saddle,
    sphere,
    torus,
    u,
    v,
    wavy,
    x,
    y,
)


def test_lagrange_identity():
    a = sp.Matrix(sp.symbols("a1:4", real=True))
    b = sp.Matrix(sp.symbols("b1:4", real=True))
    c = a.cross(b)
    assert sp.expand(c.dot(c) - (a.dot(a) * b.dot(b) - a.dot(b) ** 2)) == 0


def test_sphere_first_fundamental_form():
    E, F, G = (sp.simplify(q) for q in first_fundamental_form(sphere(), u, v))
    assert (E, F, G) == (r**2 * sp.cos(v) ** 2, 0, r**2)


def test_catenoid_and_helicoid_share_metric():
    cat = [sp.simplify(q) for q in first_fundamental_form(catenoid(), u, v)]
    hel = [sp.simplify(q) for q in first_fundamental_form(helicoid(), u, v)]
    assert cat == hel == [sp.cosh(v) ** 2, 0, sp.cosh(v) ** 2]


def test_plane_and_cylinder_share_metric():
    assert [sp.simplify(q) for q in first_fundamental_form(cylinder(1), u, v)] == [1, 0, 1]


def test_sphere_normal_is_outward():
    """The (longitude, latitude) parametrization gives n = x / r."""
    X = sphere()
    diff = unit_normal(X, u, v) - X / r
    for comp in diff:
        assert numerically_zero(comp.subs(r, 2), [u, v], [(-3, 3), (-1.5, 1.5)])


def gauss_map_identity_residual(X, a, b):
    """Components of n_a x n_b - K (x_a x x_b): the section 3 proposition."""
    n = unit_normal(X, a, b)
    K = gaussian_curvature_extrinsic(X, a, b)
    return n.diff(a).cross(n.diff(b)) - K * X.diff(a).cross(X.diff(b))


def test_gauss_map_area_ratio_proposition():
    cases = [
        (sphere().subs(r, 2), u, v, [(-3, 3), (-1.4, 1.4)]),
        (torus().subs({r: 1, R: 3}), u, v, [(-3, 3), (-3, 3)]),
        (saddle, x, y, [(-2, 2), (-2, 2)]),
        (wavy, x, y, [(-1, 1), (-1, 1)]),
        (catenoid(), u, v, [(-3, 3), (-1, 1)]),
        (helicoid(), u, v, [(-3, 3), (-1, 1)]),
    ]
    for X, a, b, ranges in cases:
        for comp in gauss_map_identity_residual(X, a, b):
            assert numerically_zero(comp, [a, b], ranges, tol=1e-8)


def test_sphere_curvature():
    assert sp.simplify(gaussian_curvature_extrinsic(sphere(), u, v)) == 1 / r**2


def test_cylinder_gauss_map_has_zero_area():
    X = cylinder()
    n = unit_normal(X, u, v)
    assert sp.simplify(n.diff(u).cross(n.diff(v))) == sp.zeros(3, 1)
    assert sp.simplify(gaussian_curvature_extrinsic(X, u, v)) == 0


def test_saddle_curvature_and_orientation_reversal():
    K = sp.simplify(gaussian_curvature_extrinsic(saddle, x, y))
    assert sp.simplify(K + 1 / (1 + x**2 + y**2) ** 2) == 0
    n = unit_normal(saddle, x, y)
    signed = sp.simplify(n.diff(x).cross(n.diff(y)).dot(n))
    assert all(signed.subs({x: a, y: b}) < 0 for a, b in [(0, 0), (1, -2), (-0.5, 3)])


def test_graph_curvature_formula():
    f = f_generic
    K = gaussian_curvature_extrinsic(graph(f), x, y)
    fx, fy = f.diff(x), f.diff(y)
    expected = (f.diff(x, 2) * f.diff(y, 2) - f.diff(x, y) ** 2) / (1 + fx**2 + fy**2) ** 2
    assert sp.simplify(K - expected) == 0
