"""Shared helpers for checking the formulas in the Theorema Egregium notes.

Conventions match outline.md:
    n = (x_u x x_v) / |x_u x x_v|,  S = -dn,  L = x_uu . n,  M = x_uv . n,  N = x_vv . n.
Christoffel symbols are indexed as gamma[k][i][j] = Gamma^k_{ij} with 0-based indices,
so Gamma^2_{12} in the notes is gamma[1][0][1] here.
"""

import random

import sympy as sp


def first_fundamental_form(X, u, v):
    """Return (E, F, G) for the patch X(u, v)."""
    Xu, Xv = X.diff(u), X.diff(v)
    return Xu.dot(Xu), Xu.dot(Xv), Xv.dot(Xv)


def metric_matrix(X, u, v):
    E, F, G = first_fundamental_form(X, u, v)
    return sp.Matrix([[E, F], [F, G]])


def unit_normal(X, u, v):
    c = X.diff(u).cross(X.diff(v))
    return c / sp.sqrt(c.dot(c))


def second_fundamental_form(X, u, v):
    """Return (L, M, N) using the unit normal n = x_u x x_v / |x_u x x_v|."""
    n = unit_normal(X, u, v)
    return X.diff(u, 2).dot(n), X.diff(u, v).dot(n), X.diff(v, 2).dot(n)


def gaussian_curvature_extrinsic(X, u, v):
    """K = (LN - M^2) / (EG - F^2), computed without square roots.

    With c = x_u x x_v we have L = x_uu . c / |c| (etc.) and |c|^2 = EG - F^2, so
    K = ((x_uu . c)(x_vv . c) - (x_uv . c)^2) / (EG - F^2)^2.
    """
    c = X.diff(u).cross(X.diff(v))
    E, F, G = first_fundamental_form(X, u, v)
    num = X.diff(u, 2).dot(c) * X.diff(v, 2).dot(c) - X.diff(u, v).dot(c) ** 2
    return num / (E * G - F**2) ** 2


def christoffel_from_metric(g, coords):
    """Gamma^k_{ij} = (1/2) g^{kl} (d_i g_{jl} + d_j g_{il} - d_l g_{ij})."""
    ginv = g.inv()
    n = len(coords)
    return [
        [
            [
                sp.Rational(1, 2)
                * sum(
                    ginv[k, l]
                    * (
                        sp.diff(g[j, l], coords[i])
                        + sp.diff(g[i, l], coords[j])
                        - sp.diff(g[i, j], coords[l])
                    )
                    for l in range(n)
                )
                for j in range(n)
            ]
            for i in range(n)
        ]
        for k in range(n)
    ]


def christoffel_by_projection(X, u, v):
    """Gamma^k_{ij} from the Gauss formulas: tangential part of x_ij, i.e. g^{kl} (x_ij . x_l)."""
    coords = (u, v)
    g = metric_matrix(X, u, v)
    ginv = g.inv()
    tangent = [X.diff(u), X.diff(v)]
    return [
        [
            [
                sum(ginv[k, l] * X.diff(coords[i]).diff(coords[j]).dot(tangent[l]) for l in range(2))
                for j in range(2)
            ]
            for i in range(2)
        ]
        for k in range(2)
    ]


def gaussian_curvature_classical_gauss_equation(g, u, v):
    """K from the classical Gauss equation in outline section 7:

    -E K = (G^2_12)_u - (G^2_11)_v + G^1_12 G^2_11 + G^2_12 G^2_12 - G^2_11 G^2_22 - G^1_11 G^2_12.
    """
    gam = christoffel_from_metric(g, (u, v))
    E = g[0, 0]
    rhs = (
        sp.diff(gam[1][0][1], u)
        - sp.diff(gam[1][0][0], v)
        + gam[0][0][1] * gam[1][0][0]
        + gam[1][0][1] * gam[1][0][1]
        - gam[1][0][0] * gam[1][1][1]
        - gam[0][0][0] * gam[1][0][1]
    )
    return -rhs / E


def gaussian_curvature_orthogonal(E, G, u, v):
    """Orthogonal-coordinates corollary (F = 0) from outline section 7."""
    root = sp.sqrt(E * G)
    return -1 / (2 * root) * (sp.diff(sp.diff(E, v) / root, v) + sp.diff(sp.diff(G, u) / root, u))


def is_zero(expr):
    """Symbolic zero test, trying progressively stronger simplification."""
    expr = sp.together(expr)
    if sp.cancel(expr) == 0:
        return True
    return sp.simplify(expr) == 0


def numerically_zero(expr, symbols, ranges, trials=8, tol=1e-9, seed=0):
    """Evaluate expr at random points; ranges is a list of (lo, hi) per symbol."""
    rng = random.Random(seed)
    f = sp.lambdify(symbols, expr, "mpmath")
    for _ in range(trials):
        point = [rng.uniform(lo, hi) for lo, hi in ranges]
        value = complex(f(*point))
        if abs(value) > tol:
            return False
    return True
