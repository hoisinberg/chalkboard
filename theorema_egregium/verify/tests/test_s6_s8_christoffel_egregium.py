"""Sections 6-8: Christoffel symbols, the classical Gauss equation, and intrinsic examples."""

import sympy as sp

from geometry import (
    christoffel_by_projection,
    christoffel_from_metric,
    gaussian_curvature_classical_gauss_equation,
    gaussian_curvature_extrinsic,
    gaussian_curvature_orthogonal,
    metric_matrix,
    numerically_zero,
)
from surfaces import (
    R,
    catenoid,
    cone,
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

E_fn = sp.Function("E")(u, v)
G_fn = sp.Function("G")(u, v)


def test_christoffel_metric_formula_matches_gauss_formulas():
    """Key Lemma (section 6) on a generic graph, where F != 0."""
    X = graph(f_generic)
    from_metric = christoffel_from_metric(metric_matrix(X, x, y), (x, y))
    projected = christoffel_by_projection(X, x, y)
    for k in range(2):
        for i in range(2):
            for j in range(2):
                assert sp.simplify(from_metric[k][i][j] - projected[k][i][j]) == 0


def test_orthogonal_christoffel_symbols():
    g = sp.diag(E_fn, G_fn)
    gam = christoffel_from_metric(g, (u, v))
    E, G = E_fn, G_fn
    expected = {
        (0, 0, 0): E.diff(u) / (2 * E),
        (1, 0, 0): -E.diff(v) / (2 * G),
        (0, 0, 1): E.diff(v) / (2 * E),
        (1, 0, 1): G.diff(u) / (2 * G),
        (0, 1, 1): -G.diff(u) / (2 * E),
        (1, 1, 1): G.diff(v) / (2 * G),
    }
    for (k, i, j), value in expected.items():
        assert sp.simplify(gam[k][i][j] - value) == 0
        assert sp.simplify(gam[k][j][i] - value) == 0


def test_polar_coordinates_have_nonzero_christoffel_symbols():
    rho, theta = sp.symbols("rho theta", positive=True)
    gam = christoffel_from_metric(sp.diag(1, rho**2), (rho, theta))
    assert sp.simplify(gam[0][1][1]) == -rho
    assert sp.simplify(gam[1][0][1]) == 1 / rho


def test_classical_gauss_equation_on_generic_graph():
    """The section 7 formula holds for a general (non-orthogonal) metric."""
    X = graph(f_generic)
    intrinsic = gaussian_curvature_classical_gauss_equation(metric_matrix(X, x, y), x, y)
    extrinsic = gaussian_curvature_extrinsic(X, x, y)
    assert sp.simplify(intrinsic - extrinsic) == 0


def test_classical_gauss_equation_on_examples():
    for X, a, b in [(sphere(), u, v), (torus(), u, v), (catenoid(), u, v), (helicoid(), u, v), (saddle, x, y)]:
        intrinsic = gaussian_curvature_classical_gauss_equation(metric_matrix(X, a, b), a, b)
        assert sp.simplify(intrinsic - gaussian_curvature_extrinsic(X, a, b)) == 0


def test_classical_gauss_equation_numerically_on_wavy_surface():
    intrinsic = gaussian_curvature_classical_gauss_equation(metric_matrix(wavy, x, y), x, y)
    expr = intrinsic - gaussian_curvature_extrinsic(wavy, x, y)
    assert numerically_zero(expr, [x, y], [(-1, 1), (-1, 1)])


def test_orthogonal_corollary_matches_classical_formula():
    classical = gaussian_curvature_classical_gauss_equation(sp.diag(E_fn, G_fn), u, v)
    orthogonal = gaussian_curvature_orthogonal(E_fn, G_fn, u, v)
    expr = (classical - orthogonal).subs({E_fn: sp.exp(sp.Function("a")(u, v)), G_fn: sp.exp(sp.Function("b")(u, v))})
    assert sp.simplify(expr) == 0


def test_geodesic_parallel_coordinates_formula():
    """E = 1, F = 0 gives K = -(sqrt G)_uu / sqrt G."""
    h = sp.Function("h", positive=True)(u, v)  # h = sqrt(G)
    K = gaussian_curvature_orthogonal(sp.Integer(1), h**2, u, v)
    assert sp.simplify(K + h.diff(u, 2) / h) == 0


def test_surface_of_revolution_orthogonal_formula():
    rho = sp.Function("rho", positive=True)(v)
    z = sp.Function("z")(v)
    X = sp.Matrix([rho * sp.cos(u), rho * sp.sin(u), z])
    g = metric_matrix(X, u, v).applyfunc(sp.simplify)
    assert g[0, 1] == 0
    K_int = gaussian_curvature_orthogonal(g[0, 0], g[1, 1], u, v)
    assert sp.simplify(K_int - gaussian_curvature_extrinsic(X, u, v)) == 0


def test_intrinsic_examples_section_8():
    lat = v
    K_sphere = gaussian_curvature_orthogonal(r**2 * sp.cos(lat) ** 2, r**2, u, v)
    assert numerically_zero((K_sphere - 1 / r**2).subs(r, 2), [u, v], [(-3, 3), (-1.5, 1.5)])
    K_torus = gaussian_curvature_orthogonal((R + r * sp.cos(v)) ** 2, r**2, u, v)
    expected = sp.cos(v) / (r * (R + r * sp.cos(v)))
    assert numerically_zero((K_torus - expected).subs({r: 1, R: 3}), [u, v], [(-3, 3), (-3, 3)])
    K_cat = gaussian_curvature_orthogonal(sp.cosh(v) ** 2, sp.cosh(v) ** 2, u, v)
    assert sp.simplify(K_cat + 1 / sp.cosh(v) ** 4) == 0
    for X in (cylinder(), cone()):
        assert sp.simplify(gaussian_curvature_extrinsic(X, u, v)) == 0


def test_upper_half_plane_metric():
    yy = sp.Symbol("yy", positive=True)
    xx = sp.Symbol("xx", real=True)
    assert sp.simplify(gaussian_curvature_orthogonal(1 / yy**2, 1 / yy**2, xx, yy)) == -1
