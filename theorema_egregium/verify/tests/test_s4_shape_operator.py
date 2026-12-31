"""Section 4: shape operator, principal curvatures, Euler's formula, torus."""

import sympy as sp

from geometry import (
    gaussian_curvature_extrinsic,
    metric_matrix,
    numerically_zero,
    second_fundamental_form,
    unit_normal,
)
from surfaces import R, cylinder, r, sphere, torus, u, v, wavy, x, y


def shape_operator_matrix(X, a, b):
    """Weingarten: matrix of S in the basis (x_a, x_b) is I^{-1} II."""
    L, M, N = second_fundamental_form(X, a, b)
    return metric_matrix(X, a, b).inv() * sp.Matrix([[L, M], [M, N]])


def test_self_adjoint():
    n = unit_normal(wavy, x, y)
    expr = n.diff(x).dot(wavy.diff(y)) - n.diff(y).dot(wavy.diff(x))
    assert numerically_zero(expr, [x, y], [(-1, 1), (-1, 1)])


def test_weingarten_matrix_represents_minus_dn():
    """Columns of I^{-1} II give S(x_a) = -n_a in the basis (x_a, x_b)."""
    for X, a, b, ranges in [
        (wavy, x, y, [(-1, 1), (-1, 1)]),
        (torus().subs({r: 1, R: 3}), u, v, [(-3, 3), (-3, 3)]),
    ]:
        S = shape_operator_matrix(X, a, b)
        n = unit_normal(X, a, b)
        Xa, Xb = X.diff(a), X.diff(b)
        for col, partial in [(0, n.diff(a)), (1, n.diff(b))]:
            residual = S[0, col] * Xa + S[1, col] * Xb + partial
            for comp in residual:
                assert numerically_zero(comp, [a, b], ranges, tol=1e-8)


def test_K_is_det_S():
    S = shape_operator_matrix(wavy, x, y)
    expr = S.det() - gaussian_curvature_extrinsic(wavy, x, y)
    assert numerically_zero(expr, [x, y], [(-1, 1), (-1, 1)])


def test_sphere_principal_curvatures_with_outward_normal():
    """|v| < pi/2, so cos(v) > 0; check numerically to avoid Abs(cos(v)) artifacts."""
    S = shape_operator_matrix(sphere(), u, v).subs(r, 2)
    expected = sp.diag(-sp.Rational(1, 2), -sp.Rational(1, 2))
    for i in range(2):
        for j in range(2):
            assert numerically_zero(S[i, j] - expected[i, j], [u, v], [(-3, 3), (-1.5, 1.5)])
    assert numerically_zero(S.trace() / 2 + sp.Rational(1, 2), [u, v], [(-3, 3), (-1.5, 1.5)])


def test_cylinder_mean_curvature():
    S = shape_operator_matrix(cylinder(), u, v).applyfunc(sp.simplify)
    assert S == sp.diag(-1 / r, 0)
    assert sp.simplify(S.trace() / 2) == -1 / (2 * r)
    assert S.det() == 0


def test_torus_curvature():
    K = gaussian_curvature_extrinsic(torus(), u, v)
    assert sp.simplify(K - sp.cos(v) / (r * (R + r * sp.cos(v)))) == 0


def test_euler_formula_on_torus():
    """On the torus F = M = 0, so the coordinate directions are principal."""
    X = torus().subs({r: 1, R: 3})
    E_, F_, G_ = metric_matrix(X, u, v)[0, 0], metric_matrix(X, u, v)[0, 1], metric_matrix(X, u, v)[1, 1]
    L, M, N = second_fundamental_form(X, u, v)
    assert sp.simplify(F_) == 0 and sp.simplify(M) == 0
    k1, k2 = L / E_, N / G_
    theta = sp.Symbol("theta", real=True)
    # Unit tangent w = cos(theta) x_u/|x_u| + sin(theta) x_v/|x_v| in coordinates (du, dv).
    du, dv = sp.cos(theta) / sp.sqrt(E_), sp.sin(theta) / sp.sqrt(G_)
    kn = L * du**2 + 2 * M * du * dv + N * dv**2
    expr = kn - (k1 * sp.cos(theta) ** 2 + k2 * sp.sin(theta) ** 2)
    assert numerically_zero(expr, [u, v, theta], [(-3, 3), (-3, 3), (-3, 3)])
