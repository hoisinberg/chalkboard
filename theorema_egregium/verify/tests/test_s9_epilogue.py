"""Section 9: Mercator metric, total curvature, Gauss-Bonnet examples."""

import sympy as sp

from geometry import numerically_zero
from surfaces import R, r, u, v


def test_mercator_metric_is_sech_squared():
    """Latitude phi = 2 atan(e^y) - pi/2 pulls cos^2(phi) dlam^2 + dphi^2 back to sech^2(y)(dx^2 + dy^2)."""
    yy = sp.Symbol("y", real=True)
    phi = 2 * sp.atan(sp.exp(yy)) - sp.pi / 2
    E = sp.cos(phi) ** 2
    G = sp.diff(phi, yy) ** 2
    target = 1 / sp.cosh(yy) ** 2
    assert numerically_zero(E - target, [yy], [(-4, 4)], trials=20)
    assert numerically_zero(G - target, [yy], [(-4, 4)], trials=20)


def test_total_curvature_of_sphere_and_torus():
    K_dA_sphere = (1 / r**2) * r**2 * sp.cos(v)  # K * sqrt(EG - F^2) in (longitude, latitude)
    assert sp.integrate(K_dA_sphere, (u, 0, 2 * sp.pi), (v, -sp.pi / 2, sp.pi / 2)) == 4 * sp.pi
    K_dA_torus = sp.cos(v) / (r * (R + r * sp.cos(v))) * r * (R + r * sp.cos(v))
    assert sp.integrate(sp.simplify(K_dA_torus), (u, 0, 2 * sp.pi), (v, 0, 2 * sp.pi)) == 0


def test_octant_triangle_angle_excess():
    """Unit sphere octant: angle sum 3pi/2 = pi + integral of K dA."""
    total_K = sp.integrate(sp.cos(v), (u, 0, sp.pi / 2), (v, 0, sp.pi / 2))
    assert total_K == sp.pi / 2
    assert 3 * (sp.pi / 2) == sp.pi + total_K


def test_lune_angle_excess():
    """A lune of angle alpha (two vertices): angle sum 2 alpha = (2 - 2) pi + area."""
    alpha = sp.Symbol("alpha", positive=True)
    area = sp.integrate(sp.cos(v), (u, 0, alpha), (v, -sp.pi / 2, sp.pi / 2))
    assert sp.simplify(2 * alpha - (0 * sp.pi + area)) == 0
