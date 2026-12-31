"""Computational verification for pair e (sections 8-9 and hints 08-09)."""

import sympy as sp

from geometry import (
    christoffel_from_metric,
    first_fundamental_form,
    gaussian_curvature_classical_gauss_equation,
    gaussian_curvature_extrinsic,
    gaussian_curvature_orthogonal,
    is_zero,
    metric_matrix,
    numerically_zero,
    second_fundamental_form,
    unit_normal,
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
    x,
    y,
)


def test_s8_orthogonal_gauss_formula():
    """sections/08-examples.tex:7 — Orthogonal Gauss formula matches classical Gauss equation when F = 0."""
    a_fn = sp.Function("a")(u, v)
    b_fn = sp.Function("b")(u, v)
    E = sp.exp(a_fn)
    G = sp.exp(b_fn)
    root = sp.exp((a_fn + b_fn) / 2)
    K_classical = gaussian_curvature_classical_gauss_equation(sp.diag(E, G), u, v)
    K_orth_helper = gaussian_curvature_orthogonal(E, G, u, v)
    K_draft = -1 / (2 * root) * (sp.diff(sp.diff(E, v) / root, v) + sp.diff(sp.diff(G, u) / root, u))
    assert is_zero(K_classical - K_draft)
    assert is_zero(K_orth_helper - K_draft)


def test_s8_sphere_first_fundamental_form():
    """sections/08-examples.tex:15 — Sphere metric E = r^2 cos^2 v, F = 0, G = r^2, sqrt(EG) = r^2 cos v."""
    E, F, G = first_fundamental_form(sphere(), u, v)
    assert is_zero(E - r**2 * sp.cos(v) ** 2)
    assert is_zero(F)
    assert is_zero(G - r**2)
    assert numerically_zero(
        sp.sqrt(E * G) - r**2 * sp.cos(v),
        [r, u, v],
        [(0.2, 5.0), (0.1, 6.1), (-1.5, 1.5)],
    )


def test_s8_sphere_orthogonal_intermediate_derivatives():
    """sections/08-examples.tex:18 — Sphere G_u = 0, E_v, E_v/sqrt(EG) = -2 sin v, (E_v/sqrt(EG))_v = -2 cos v."""
    E, _, G = first_fundamental_form(sphere(), u, v)
    root = sp.sqrt(E * G)
    assert is_zero(sp.diff(G, u))
    assert is_zero(sp.diff(E, v) - (-2 * r**2 * sp.cos(v) * sp.sin(v)))
    assert numerically_zero(
        sp.diff(E, v) / root - (-2 * sp.sin(v)),
        [r, u, v],
        [(0.2, 5.0), (0.1, 6.1), (-1.5, 1.5)],
    )
    assert numerically_zero(
        sp.diff(sp.diff(E, v) / root, v) - (-2 * sp.cos(v)),
        [r, u, v],
        [(0.2, 5.0), (0.1, 6.1), (-1.5, 1.5)],
    )


def test_s8_sphere_intrinsic_curvature():
    """sections/08-examples.tex:21 — Sphere intrinsic curvature K = 1/r^2 matches extrinsic curvature."""
    E, _, G = first_fundamental_form(sphere(), u, v)
    K_int = gaussian_curvature_orthogonal(E, G, u, v)
    K_ext = gaussian_curvature_extrinsic(sphere(), u, v)
    assert is_zero(K_ext - 1 / r**2)
    assert numerically_zero(
        K_int - 1 / r**2,
        [r, u, v],
        [(0.2, 5.0), (0.1, 6.1), (-1.5, 1.5)],
    )


def test_s8_sphere_latitude_circle_circumference():
    """sections/08-examples.tex:24 — Latitude circle circumference is 2 pi r cos v with negative second v-derivative."""
    E, _, _ = first_fundamental_form(sphere(), u, v)
    circ = sp.integrate(sp.sqrt(E), (u, 0, 2 * sp.pi))
    assert numerically_zero(
        circ - 2 * sp.pi * r * sp.cos(v),
        [r, v],
        [(0.2, 5.0), (-1.5, 1.5)],
    )
    circ_exact = 2 * sp.pi * r * sp.cos(v)
    assert is_zero(sp.diff(circ_exact, v, 2) - (-2 * sp.pi * r * sp.cos(v)))


def test_s8_torus_first_fundamental_form():
    """sections/08-examples.tex:30 — Torus metric E = (R + r cos v)^2, F = 0, G = r^2, sqrt(EG) = r(R + r cos v)."""
    d = sp.Symbol("d", positive=True)
    E, F, G = first_fundamental_form(torus(), u, v)
    assert is_zero(E - (R + r * sp.cos(v)) ** 2)
    assert is_zero(F)
    assert is_zero(G - r**2)
    assert numerically_zero(
        sp.sqrt(E * G).subs(R, r + d) - r * (r + d + r * sp.cos(v)),
        [r, d, u, v],
        [(0.2, 3.0), (0.2, 3.0), (-3.1, 3.1), (-3.1, 3.1)],
    )


def test_s8_torus_orthogonal_intermediate_derivatives():
    """sections/08-examples.tex:32 — Torus G_u = 0, E_v, E_v/sqrt(EG) = -2 sin v, (E_v/sqrt(EG))_v = -2 cos v."""
    d = sp.Symbol("d", positive=True)
    E, _, G = first_fundamental_form(torus(), u, v)
    root = sp.sqrt(E * G)
    assert is_zero(sp.diff(G, u))
    assert is_zero(sp.diff(E, v) - (-2 * r * (R + r * sp.cos(v)) * sp.sin(v)))
    assert numerically_zero(
        (sp.diff(E, v) / root).subs(R, r + d) - (-2 * sp.sin(v)),
        [r, d, u, v],
        [(0.2, 3.0), (0.2, 3.0), (-3.1, 3.1), (-3.1, 3.1)],
    )
    assert numerically_zero(
        sp.diff(sp.diff(E, v) / root, v).subs(R, r + d) - (-2 * sp.cos(v)),
        [r, d, u, v],
        [(0.2, 3.0), (0.2, 3.0), (-3.1, 3.1), (-3.1, 3.1)],
    )


def test_s8_torus_intrinsic_curvature():
    """sections/08-examples.tex:34 — Torus intrinsic curvature K = cos(v) / (r(R + r cos v)) matches extrinsic K."""
    d = sp.Symbol("d", positive=True)
    E, _, G = first_fundamental_form(torus(), u, v)
    K_int = gaussian_curvature_orthogonal(E, G, u, v)
    K_ext = gaussian_curvature_extrinsic(torus(), u, v)
    expected = sp.cos(v) / (r * (R + r * sp.cos(v)))
    assert is_zero(K_ext - expected)
    assert numerically_zero(
        (K_int - expected).subs(R, r + d),
        [r, d, u, v],
        [(0.2, 3.0), (0.2, 3.0), (-3.1, 3.1), (-3.1, 3.1)],
    )


def test_s8_torus_circumference_and_curvature_regions():
    """sections/08-examples.tex:37 — Torus u-circle circumference 2 pi (R + r cos v) and sign regions of K."""
    d = sp.Symbol("d", positive=True)
    E, _, _ = first_fundamental_form(torus(), u, v)
    circ = sp.integrate(sp.sqrt(E), (u, 0, 2 * sp.pi))
    assert numerically_zero(
        circ.subs(R, r + d) - 2 * sp.pi * (r + d + r * sp.cos(v)),
        [r, d, v],
        [(0.2, 3.0), (0.2, 3.0), (-3.1, 3.1)],
    )
    K_tor = sp.cos(v) / (r * (R + r * sp.cos(v)))
    assert sp.simplify(K_tor.subs({v: 0, R: r + d})) > 0
    assert sp.simplify(K_tor.subs({v: sp.pi, R: r + d})) < 0
    assert K_tor.subs(v, sp.pi / 2) == 0
    assert K_tor.subs(v, -sp.pi / 2) == 0


def test_s8_plane_and_cylinder_curvatures():
    """sections/08-examples.tex:43 — Plane and cylinder have E_v = G_u = 0 and K = 0, while cylinder has H = +-1/(2r)."""
    X_plane = sp.Matrix([u, v, 0])
    Ep, Fp, Gp = first_fundamental_form(X_plane, u, v)
    assert (Ep, Fp, Gp) == (1, 0, 1)
    assert sp.diff(Ep, v) == 0 and sp.diff(Gp, u) == 0
    assert is_zero(gaussian_curvature_orthogonal(Ep, Gp, u, v))
    assert is_zero(gaussian_curvature_extrinsic(X_plane, u, v))

    X_cyl = cylinder()
    Ec, Fc, Gc = first_fundamental_form(X_cyl, u, v)
    assert is_zero(Ec - r**2) and is_zero(Fc) and is_zero(Gc - 1)
    assert sp.diff(Ec, v) == 0 and sp.diff(Gc, u) == 0
    assert is_zero(gaussian_curvature_orthogonal(Ec, Gc, u, v))
    assert is_zero(gaussian_curvature_extrinsic(X_cyl, u, v))

    Lc, Mc, Nc = second_fundamental_form(X_cyl, u, v)
    S_cyl = metric_matrix(X_cyl, u, v).inv() * sp.Matrix([[Lc, Mc], [Mc, Nc]])
    H_cyl = sp.Rational(1, 2) * S_cyl.trace()
    assert is_zero(H_cyl - (-1 / (2 * r)))


def test_s8_cone_first_fundamental_form():
    """sections/08-examples.tex:44 — Cone on v > 0 is regular with E = v^2, F = 0, G = 2."""
    vp = sp.Symbol("vp", positive=True)
    X_cone = cone().subs(v, vp)
    E, F, G = first_fundamental_form(X_cone, u, vp)
    assert is_zero(E - vp**2)
    assert is_zero(F)
    assert is_zero(G - 2)
    c = X_cone.diff(u).cross(X_cone.diff(vp))
    assert is_zero(sp.sqrt(c.dot(c)) - sp.sqrt(2) * vp)


def test_s8_cone_christoffel_and_polar_isometry():
    """sections/08-examples.tex:45 — Cone has nonzero Christoffel symbols and matches polar metric via rho = sqrt(2) v, theta = u/sqrt(2)."""
    vp = sp.Symbol("vp", positive=True)
    X_cone = cone().subs(v, vp)
    gam = christoffel_from_metric(metric_matrix(X_cone, u, vp), (u, vp))
    assert is_zero(gam[1][0][0] - (-vp / 2))
    assert is_zero(gam[0][0][1] - 1 / vp)

    du_s, dv_s = sp.symbols("du dv", real=True)
    rho = sp.sqrt(2) * vp
    drho = sp.sqrt(2) * dv_s
    dtheta = du_s / sp.sqrt(2)
    polar_metric = drho**2 + rho**2 * dtheta**2
    cone_metric = vp**2 * du_s**2 + 2 * dv_s**2
    assert is_zero(polar_metric - cone_metric)


def test_s8_cone_intrinsic_curvature():
    """sections/08-examples.tex:46 — Cone on v > 0 has sqrt(EG) = sqrt(2) v, E_v/sqrt(EG) = sqrt(2), and K = 0."""
    vp = sp.Symbol("vp", positive=True)
    X_cone = cone().subs(v, vp)
    E, _, G = first_fundamental_form(X_cone, u, vp)
    root = sp.sqrt(E * G)
    assert is_zero(root - sp.sqrt(2) * vp)
    assert is_zero(sp.diff(E, vp) / root - sp.sqrt(2))
    assert is_zero(sp.diff(sp.diff(E, vp) / root, vp))
    assert is_zero(gaussian_curvature_orthogonal(E, G, u, vp))
    assert is_zero(gaussian_curvature_extrinsic(X_cone, u, vp))


def test_s8_catenoid_unruled_and_helicoid_ruled():
    """sections/08-examples.tex:55 — Catenoid contains no straight lines, while helicoid is ruled by horizontal lines u = const."""
    s = sp.Symbol("s", real=True)
    X_hel_ruling = helicoid().subs(sp.sinh(v), s)
    assert is_zero(X_hel_ruling.diff(s, 2)[0])
    assert is_zero(X_hel_ruling.diff(s, 2)[1])
    assert is_zero(X_hel_ruling.diff(s, 2)[2])
    assert X_hel_ruling.diff(s)[2] == 0
    assert is_zero(X_hel_ruling.diff(s).dot(X_hel_ruling.diff(s)) - 1)

    t = sp.Symbol("t", real=True)
    p1, p2, p3, d1, d2, d3 = sp.symbols("p1 p2 p3 d1 d2 d3", real=True)
    cat_implicit = (p1 + t * d1) ** 2 + (p2 + t * d2) ** 2 - sp.cosh(p3 + t * d3) ** 2
    assert is_zero(sp.diff(cat_implicit, t, 2).subs(d3, 0) - 2 * (d1**2 + d2**2))
    assert is_zero(sp.diff(cat_implicit, t, 4) - (-8 * d3**4 * sp.cosh(2 * (p3 + t * d3))))


def test_s8_catenoid_and_helicoid_shared_metric():
    """sections/08-examples.tex:56 — Catenoid and helicoid share E = G = cosh^2 v, F = 0."""
    E_cat, F_cat, G_cat = first_fundamental_form(catenoid(), u, v)
    E_hel, F_hel, G_hel = first_fundamental_form(helicoid(), u, v)
    for expr in (E_cat - sp.cosh(v) ** 2, G_cat - sp.cosh(v) ** 2, E_hel - sp.cosh(v) ** 2, G_hel - sp.cosh(v) ** 2):
        assert is_zero(expr)
    assert is_zero(F_cat) and is_zero(F_hel)


def test_s8_catenoid_and_helicoid_intrinsic_curvature():
    """sections/08-examples.tex:57 — Shared metric gives E_v/sqrt(EG) = 2 tanh v, (E_v/sqrt(EG))_v = 2/cosh^2 v, K = -1/cosh^4 v."""
    E = sp.cosh(v) ** 2
    G = sp.cosh(v) ** 2
    root = sp.sqrt(E * G)
    assert is_zero(root - sp.cosh(v) ** 2)
    assert is_zero(sp.diff(G, u))
    assert is_zero(sp.diff(E, v) / root - 2 * sp.tanh(v))
    assert is_zero(sp.diff(sp.diff(E, v) / root, v) - 2 / sp.cosh(v) ** 2)
    K_int = gaussian_curvature_orthogonal(E, G, u, v)
    assert is_zero(K_int - (-1 / sp.cosh(v) ** 4))
    assert is_zero(gaussian_curvature_extrinsic(catenoid(), u, v) - (-1 / sp.cosh(v) ** 4))
    assert is_zero(gaussian_curvature_extrinsic(helicoid(), u, v) - (-1 / sp.cosh(v) ** 4))


def test_s8_catenoid_and_helicoid_extrinsic_comparison():
    """sections/08-examples.tex:62 — Normals, periodicity, II_cat = -du^2 + dv^2, II_hel = 2 du dv, LN - M^2 = -1."""
    n_cat = unit_normal(catenoid(), u, v)
    n_hel = unit_normal(helicoid(), u, v)
    expected_n_cat = sp.Matrix([sp.cos(u), sp.sin(u), -sp.sinh(v)]) / sp.cosh(v)
    expected_n_hel = sp.Matrix([-sp.sin(u), sp.cos(u), -sp.sinh(v)]) / sp.cosh(v)
    for idx in range(3):
        assert is_zero(n_cat[idx] - expected_n_cat[idx])
        assert is_zero(n_hel[idx] - expected_n_hel[idx])

    # |n_cat . n_hel| = tanh^2 v < 1 everywhere, so normals never coincide (or even align).
    assert is_zero(1 - n_cat.dot(n_hel) - 1 / sp.cosh(v) ** 2)

    assert catenoid().subs(u, u + 2 * sp.pi) == catenoid()
    assert helicoid().subs(u, u + 2 * sp.pi) - helicoid() == sp.Matrix([0, 0, 2 * sp.pi])

    L_cat, M_cat, N_cat = second_fundamental_form(catenoid(), u, v)
    L_hel, M_hel, N_hel = second_fundamental_form(helicoid(), u, v)
    assert is_zero(L_cat - (-1)) and is_zero(M_cat) and is_zero(N_cat - 1)
    assert is_zero(L_hel) and is_zero(M_hel - 1) and is_zero(N_hel)
    assert is_zero(L_cat * N_cat - M_cat**2 - (-1))
    assert is_zero(L_hel * N_hel - M_hel**2 - (-1))

    E, F, G = first_fundamental_form(catenoid(), u, v)
    assert is_zero((L_cat * N_cat - M_cat**2) / (E * G - F**2) - (-1 / sp.cosh(v) ** 4))


def test_s8_catenoid_helicoid_deformation_derivatives_and_endpoints():
    """sections/08-examples.tex:69 — Associate family endpoints x_0, x_{pi/2} and Cauchy-Riemann-like derivative identities."""
    alpha = sp.Symbol("alpha", real=True)
    a_vec = sp.Matrix([sp.cosh(v) * sp.cos(u), sp.cosh(v) * sp.sin(u), v])
    b_vec = sp.Matrix([sp.sinh(v) * sp.sin(u), -sp.sinh(v) * sp.cos(u), u])
    X_alpha = sp.cos(alpha) * a_vec + sp.sin(alpha) * b_vec

    assert X_alpha.subs(alpha, 0) == catenoid()
    Rz_minus_90 = sp.Matrix([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    assert X_alpha.subs(alpha, sp.pi / 2) == Rz_minus_90 * helicoid()

    for idx in range(3):
        assert is_zero(b_vec.diff(u)[idx] - a_vec.diff(v)[idx])
        assert is_zero(b_vec.diff(v)[idx] + a_vec.diff(u)[idx])
        assert is_zero(X_alpha.diff(u)[idx] - (sp.cos(alpha) * a_vec.diff(u) + sp.sin(alpha) * a_vec.diff(v))[idx])
        assert is_zero(X_alpha.diff(v)[idx] - (-sp.sin(alpha) * a_vec.diff(u) + sp.cos(alpha) * a_vec.diff(v))[idx])


def test_s8_catenoid_helicoid_deformation_isometry_and_minimality():
    """sections/08-examples.tex:80 — Deformation family preserves E = G = cosh^2 v, F = 0, II_alpha, and H_alpha = 0."""
    alpha = sp.Symbol("alpha", real=True)
    a_vec = sp.Matrix([sp.cosh(v) * sp.cos(u), sp.cosh(v) * sp.sin(u), v])
    b_vec = sp.Matrix([sp.sinh(v) * sp.sin(u), -sp.sinh(v) * sp.cos(u), u])
    X_alpha = sp.cos(alpha) * a_vec + sp.sin(alpha) * b_vec

    assert is_zero(sp.sqrt(a_vec.diff(u).dot(a_vec.diff(u))) - sp.cosh(v))
    assert is_zero(sp.sqrt(a_vec.diff(v).dot(a_vec.diff(v))) - sp.cosh(v))
    assert is_zero(a_vec.diff(u).dot(a_vec.diff(v)))

    Ea, Fa, Ga = first_fundamental_form(X_alpha, u, v)
    assert is_zero(Ea - sp.cosh(v) ** 2)
    assert is_zero(Fa)
    assert is_zero(Ga - sp.cosh(v) ** 2)

    La, Ma, Na = second_fundamental_form(X_alpha, u, v)
    assert is_zero(La - (-sp.cos(alpha)))
    assert is_zero(Ma - sp.sin(alpha))
    assert is_zero(Na - sp.cos(alpha))

    S_alpha = metric_matrix(X_alpha, u, v).inv() * sp.Matrix([[La, Ma], [Ma, Na]])
    H_alpha = sp.Rational(1, 2) * S_alpha.trace()
    assert is_zero(H_alpha)


def test_s8_pizza_zero_gaussian_curvature_constraint():
    """sections/08-examples.tex:87 — Isometric bending of a flat sheet with curved cross-section forces zero lengthwise principal curvature."""
    theta_fn = sp.Function("theta", real=True)(u)
    # Unit-speed profile curve (xi'(u), zeta'(u)) = (cos theta(u), sin theta(u)) bent in the transverse u-direction:
    Xu = sp.Matrix([sp.cos(theta_fn), 0, sp.sin(theta_fn)])
    Xv = sp.Matrix([0, 1, 0])
    E, F, G = Xu.dot(Xu), Xu.dot(Xv), Xv.dot(Xv)
    assert is_zero(E - 1) and is_zero(F) and is_zero(G - 1)

    c = Xu.cross(Xv)
    n = c / sp.sqrt(c.dot(c))
    Xuu = Xu.diff(u)
    L = Xuu.dot(n)
    M = sp.Integer(0)
    N = sp.Integer(0)
    S = sp.Matrix([[L, M], [M, N]])
    kappa_1 = S[0, 0]
    kappa_2 = S[1, 1]
    assert is_zero(kappa_1 - theta_fn.diff(u))
    assert kappa_2 == 0
    assert is_zero(kappa_1 * kappa_2)


def test_s8_exercise_saddle_intrinsic():
    """sections/08-examples.tex:95 — Saddle z = xy has E = 1 + y^2, F = xy != 0, G = 1 + x^2, K = -1/(1 + x^2 + y^2)^2."""
    E, F, G = first_fundamental_form(saddle, x, y)
    assert is_zero(E - (1 + y**2))
    assert is_zero(F - x * y)
    assert is_zero(G - (1 + x**2))
    assert F.subs({x: 1, y: 1}) != 0

    K_int = gaussian_curvature_classical_gauss_equation(metric_matrix(saddle, x, y), x, y)
    K_ext = gaussian_curvature_extrinsic(saddle, x, y)
    expected = -1 / (1 + x**2 + y**2) ** 2
    assert is_zero(K_int - expected)
    assert is_zero(K_ext - expected)

    # Confirm Corollary (orthogonal) does not apply even at (0, 0):
    K_wrong_orth = gaussian_curvature_orthogonal(E, G, x, y)
    assert sp.simplify(K_wrong_orth.subs({x: 0, y: 0}) - expected.subs({x: 0, y: 0})) != 0


def test_s8_exercise_surface_of_revolution():
    """sections/08-examples.tex:102 — Surface of revolution intrinsic K formulas, unit-speed specialization, and sphere check."""
    rho = sp.Function("rho", positive=True)(v)
    z = sp.Function("z", real=True)(v)
    X_rev = sp.Matrix([rho * sp.cos(u), rho * sp.sin(u), z])
    E, F, G = first_fundamental_form(X_rev, u, v)
    assert is_zero(E - rho**2)
    assert is_zero(F)
    assert is_zero(G - (rho.diff(v) ** 2 + z.diff(v) ** 2))

    K_orth = gaussian_curvature_orthogonal(E, G, u, v)
    K_formula_1 = -1 / (rho * sp.sqrt(G)) * sp.diff(rho.diff(v) / sp.sqrt(G), v)
    K_formula_2 = z.diff(v) * (rho.diff(v) * z.diff(v, 2) - rho.diff(v, 2) * z.diff(v)) / (
        rho * (rho.diff(v) ** 2 + z.diff(v) ** 2) ** 2
    )
    assert is_zero(K_orth - K_formula_1)
    assert is_zero(K_formula_1 - K_formula_2)
    assert is_zero(K_formula_2 - gaussian_curvature_extrinsic(X_rev, u, v))

    # Unit-speed profile G = 1 gives K = -rho'' / rho:
    K_unit_speed = (-1 / (rho * sp.Integer(1)) * sp.diff(rho.diff(v) / sp.Integer(1), v))
    assert is_zero(K_unit_speed - (-rho.diff(v, 2) / rho))

    # Sphere profile rho(v) = r cos(v/r), z(v) = r sin(v/r):
    rho_sph = r * sp.cos(v / r)
    z_sph = r * sp.sin(v / r)
    assert is_zero(rho_sph.diff(v) ** 2 + z_sph.diff(v) ** 2 - 1)
    assert is_zero(-rho_sph.diff(v, 2) / rho_sph - 1 / r**2)


def test_s8_exercise_poincare_half_plane():
    """sections/08-examples.tex:111 — Poincare upper half-plane metric (dx^2 + dy^2)/y^2 has K = -1."""
    yp = sp.Symbol("yp", positive=True)
    K_orth = gaussian_curvature_orthogonal(1 / yp**2, 1 / yp**2, x, yp)
    K_gauss = gaussian_curvature_classical_gauss_equation(sp.diag(1 / yp**2, 1 / yp**2), x, yp)
    assert is_zero(K_orth - (-1))
    assert is_zero(K_gauss - (-1))


def test_h8_saddle_christoffel_and_gauss_reduction():
    """hints/08.tex:5 — Saddle partials, det g, all six Christoffel symbols, and reduced Gauss equation."""
    assert saddle.diff(x) == sp.Matrix([1, 0, y])
    assert saddle.diff(y) == sp.Matrix([0, 1, x])
    E, F, G = first_fundamental_form(saddle, x, y)
    assert is_zero(E * G - F**2 - (1 + x**2 + y**2))
    assert is_zero(sp.diff(E, x))
    assert is_zero(sp.diff(G, y))
    assert is_zero(2 * sp.diff(F, x) - sp.diff(E, y))
    assert is_zero(2 * sp.diff(F, y) - sp.diff(G, x))

    gam = christoffel_from_metric(metric_matrix(saddle, x, y), (x, y))
    assert is_zero(gam[0][0][0])
    assert is_zero(gam[1][0][0])
    assert is_zero(gam[0][1][1])
    assert is_zero(gam[1][1][1])
    assert is_zero(gam[0][0][1] - y / (1 + x**2 + y**2))
    assert is_zero(gam[1][0][1] - x / (1 + x**2 + y**2))

    reduced_rhs = sp.diff(gam[1][0][1], x) + gam[1][0][1] ** 2
    assert is_zero(reduced_rhs - (1 + y**2) / (1 + x**2 + y**2) ** 2)
    K = -reduced_rhs / E
    assert is_zero(K - (-1 / (1 + x**2 + y**2) ** 2))


def test_h8_surface_of_revolution_hint_identities():
    """hints/08.tex:10 — Surface of revolution hint derivatives E_v/sqrt(EG) = 2 rho'/sqrt(G) and G' = 2(rho' rho'' + z' z'')."""
    rho = sp.Function("rho", positive=True)(v)
    z = sp.Function("z", real=True)(v)
    X_rev = sp.Matrix([rho * sp.cos(u), rho * sp.sin(u), z])
    assert X_rev.diff(u) == sp.Matrix([-rho * sp.sin(u), rho * sp.cos(u), 0])
    assert X_rev.diff(v) == sp.Matrix([rho.diff(v) * sp.cos(u), rho.diff(v) * sp.sin(u), z.diff(v)])

    E, F, G = first_fundamental_form(X_rev, u, v)
    root = sp.sqrt(E * G)
    assert is_zero(F)
    assert is_zero(root - rho * sp.sqrt(G))
    assert is_zero(sp.diff(G, u))
    assert is_zero(sp.diff(E, v) / root - 2 * rho.diff(v) / sp.sqrt(G))
    assert is_zero(sp.diff(G, v) - 2 * (rho.diff(v) * rho.diff(v, 2) + z.diff(v) * z.diff(v, 2)))


def test_h8_poincare_half_plane_hint_steps():
    """hints/08.tex:15 — Poincare half-plane intermediate steps E_y/sqrt(EG) = -2 y^{-1}, (E_y/sqrt(EG))_y = 2 y^{-2}, K = -1."""
    yp = sp.Symbol("yp", positive=True)
    E = yp ** (-2)
    G = yp ** (-2)
    root = sp.sqrt(E * G)
    assert is_zero(root - yp ** (-2))
    assert is_zero(sp.diff(G, x))
    assert is_zero(sp.diff(E, yp) / root - (-2 * yp ** (-1)))
    assert is_zero(sp.diff(sp.diff(E, yp) / root, yp) - 2 * yp ** (-2))
    assert is_zero(-1 / (2 * root) * sp.diff(sp.diff(E, yp) / root, yp) - (-1))


def test_s9_no_flat_map_proof_curvatures():
    """sections/09-epilogue.tex:19 — Planar patch has constant normal and K = 0; sphere |x - c| = r has n_u x n_v = r^{-2}(x_u x x_v) and K = 1/r^2."""
    p0 = sp.Matrix(sp.symbols("p0_1 p0_2 p0_3", real=True))
    a_fn = sp.Function("a", real=True)(u, v)
    b_fn = sp.Function("b", real=True)(u, v)
    # Regular planar patch in any plane with orthonormal basis e1 = (1,0,0), e2 = (0,1,0):
    X_plane = p0 + a_fn * sp.Matrix([1, 0, 0]) + b_fn * sp.Matrix([0, 1, 0])
    assert is_zero(gaussian_curvature_extrinsic(X_plane, u, v))

    c_vec = sp.Matrix(sp.symbols("c1 c2 c3", real=True))
    X_sph = c_vec + sphere()
    diff_vec = X_sph - c_vec
    assert is_zero(diff_vec.dot(diff_vec) - r**2)
    assert is_zero(diff_vec.dot(X_sph.diff(u)))
    assert is_zero(diff_vec.dot(X_sph.diff(v)))

    cross_x = X_sph.diff(u).cross(X_sph.diff(v))
    for sign in (1, -1):
        n_sph = sign * diff_vec / r
        cross_n = n_sph.diff(u).cross(n_sph.diff(v))
        for idx in range(3):
            assert is_zero(cross_n[idx] - cross_x[idx] / r**2)
    assert is_zero(gaussian_curvature_extrinsic(X_sph, u, v) - 1 / r**2)


def test_s9_mercator_transformation_and_metric():
    """sections/09-epilogue.tex:27 — Mercator y = ln(sec v + tan v) <-> v = 2 atan(e^y) - pi/2 pulls sphere metric to sech^2(y)(dx^2 + dy^2)."""
    y_of_v = sp.ln(sp.sec(v) + sp.tan(v))
    v_of_y = 2 * sp.atan(sp.exp(y)) - sp.pi / 2

    assert numerically_zero(v_of_y.subs(y, y_of_v) - v, [v], [(-1.5, 1.5)], trials=16)
    assert numerically_zero(y_of_v.subs(v, v_of_y) - y, [y], [(-4.0, 4.0)], trials=16)

    dv_dy = sp.diff(v_of_y, y)
    assert is_zero((dv_dy - 1 / sp.cosh(y)).rewrite(sp.exp))
    assert numerically_zero(dv_dy - sp.cos(v_of_y), [y], [(-4.0, 4.0)], trials=16)

    E_merc = sp.cos(v_of_y) ** 2
    G_merc = dv_dy**2
    target = 1 / sp.cosh(y) ** 2
    assert numerically_zero(E_merc - target, [y], [(-4.0, 4.0)], trials=16)
    assert is_zero(G_merc - target)


def test_s9_mercator_area_and_linear_distortion():
    """sections/09-epilogue.tex:31 — Mercator inflates area by cosh^2 y = sec^2 v and linear scale by cosh y = sec v."""
    v_of_y = 2 * sp.atan(sp.exp(y)) - sp.pi / 2
    E_merc = 1 / sp.cosh(y) ** 2
    G_merc = 1 / sp.cosh(y) ** 2
    area_ratio = 1 / sp.sqrt(E_merc * G_merc)
    linear_ratio = 1 / sp.sqrt(E_merc)
    assert is_zero(area_ratio - sp.cosh(y) ** 2)
    assert numerically_zero(area_ratio - sp.sec(v_of_y) ** 2, [y], [(-4.0, 4.0)], trials=16)
    assert is_zero(linear_ratio - sp.cosh(y))
    assert numerically_zero(linear_ratio - sp.sec(v_of_y), [y], [(-4.0, 4.0)], trials=16)


def test_s9_lambert_cylindrical_equal_area():
    """sections/09-epilogue.tex:33 — Lambert projection (x, y) = (u, sin v) has dx dy = cos v du dv = sqrt(EG - F^2) du dv."""
    X_unit = sphere(radius=sp.Integer(1))
    E, F, G = first_fundamental_form(X_unit, u, v)
    jac = sp.Matrix([u, sp.sin(v)]).jacobian([u, v]).det()
    assert is_zero(jac - sp.cos(v))
    assert numerically_zero(jac - sp.sqrt(E * G - F**2), [u, v], [(-3.0, 3.0), (-1.5, 1.5)])

    # In map coordinates (x, y) with y = sin v in (-1, 1), metric is (1 - y^2) dx^2 + (1 - y^2)^{-1} dy^2 (non-conformal for y != 0):
    E_lam = 1 - y**2
    G_lam = 1 / (1 - y**2)
    assert is_zero(sp.sqrt(E_lam * G_lam) - 1)
    assert (E_lam - G_lam).subs(y, sp.Rational(1, 2)) != 0


def test_s9_gnomonic_projection_properties():
    """sections/09-epilogue.tex:35 — Gnomonic projection onto z = 1 gives (cot v cos u, cot v sin u), sends great circles to lines, distorts angles and areas."""
    X_unit = sphere(radius=sp.Integer(1))
    proj = X_unit / X_unit[2]
    x_gnom = sp.cot(v) * sp.cos(u)
    y_gnom = sp.cot(v) * sp.sin(u)
    assert is_zero(proj[0] - x_gnom)
    assert is_zero(proj[1] - y_gnom)
    assert is_zero(proj[2] - 1)

    A, B, C = sp.symbols("A B C", real=True)
    plane_eq = A * X_unit[0] + B * X_unit[1] + C * X_unit[2]
    line_eq = A * x_gnom + B * y_gnom + C
    assert is_zero(plane_eq / sp.sin(v) - line_eq)

    # Area distortion: |det d(x, y)/d(u, v)| / cos v = csc^3 v != 1 on (0, pi/2)
    jac_gnom = sp.Matrix([x_gnom, y_gnom]).jacobian([u, v]).det()
    assert is_zero(sp.trigsimp(jac_gnom) - sp.cot(v) / sp.sin(v) ** 2)
    assert sp.simplify(abs(jac_gnom.subs(v, sp.pi / 4)) / sp.cos(sp.pi / 4)) != 1

    # Angle distortion: pullback of dx^2 + dy^2 on unit sphere is cot^2(v) du^2 + csc^4(v) dv^2, not proportional to cos^2(v) du^2 + dv^2
    E_map_pull = x_gnom.diff(u) ** 2 + y_gnom.diff(u) ** 2
    G_map_pull = x_gnom.diff(v) ** 2 + y_gnom.diff(v) ** 2
    ratio_u = sp.simplify(E_map_pull / sp.cos(v) ** 2)
    ratio_v = sp.simplify(G_map_pull / 1)
    assert sp.simplify((ratio_u - ratio_v).subs(v, sp.pi / 4)) != 0


def test_s9_octant_triangle_gauss_bonnet():
    """sections/09-epilogue.tex:48 — Octant geodesic triangle on unit sphere has 3 right angles, area pi/2, and 3pi/2 = pi + 4pi/8."""
    X_unit = sphere(radius=sp.Integer(1))
    assert X_unit.subs({u: 0, v: 0}) == sp.Matrix([1, 0, 0])
    assert X_unit.subs({u: sp.pi / 2, v: 0}) == sp.Matrix([0, 1, 0])
    assert X_unit.subs({u: 0, v: sp.pi / 2}) == sp.Matrix([0, 0, 1])

    # Planes z = 0, y = 0, x = 0 have pairwise orthogonal normals => interior angles pi/2, pi/2, pi/2
    normals = [sp.Matrix([0, 0, 1]), sp.Matrix([0, 1, 0]), sp.Matrix([1, 0, 0])]
    for i in range(3):
        for j in range(i + 1, 3):
            assert normals[i].dot(normals[j]) == 0

    E, F, G = first_fundamental_form(X_unit, u, v)
    K = gaussian_curvature_extrinsic(X_unit, u, v)
    area_elem = sp.simplify(sp.sqrt(E * G - F**2).subs(sp.Abs(sp.cos(v)), sp.cos(v)))
    integral_K = sp.integrate(sp.simplify(K * area_elem), (v, 0, sp.pi / 2), (u, 0, sp.pi / 2))
    assert integral_K == sp.pi / 2
    assert integral_K == sp.Rational(1, 8) * (4 * sp.pi)
    assert 3 * (sp.pi / 2) == sp.pi + (4 * sp.pi) / 8
    assert 3 * (sp.pi / 2) == sp.pi + integral_K


def test_s9_global_gauss_bonnet_sphere_and_torus():
    """sections/09-epilogue.tex:53 — Total curvature of sphere is 4 pi; on torus K dA = cos v du dv integrates to 0."""
    X_sph = sphere()
    Es, Fs, Gs = first_fundamental_form(X_sph, u, v)
    Ks = gaussian_curvature_extrinsic(X_sph, u, v)
    dA_sph = r**2 * sp.cos(v)
    assert numerically_zero(
        sp.sqrt(Es * Gs - Fs**2) - dA_sph,
        [r, u, v],
        [(0.2, 5.0), (0.1, 6.1), (-1.5, 1.5)],
    )
    assert sp.integrate(sp.simplify(Ks * dA_sph), (v, -sp.pi / 2, sp.pi / 2), (u, 0, 2 * sp.pi)) == 4 * sp.pi

    d = sp.Symbol("d", positive=True)
    X_tor = torus()
    Et, Ft, Gt = first_fundamental_form(X_tor, u, v)
    Kt = gaussian_curvature_extrinsic(X_tor, u, v)
    dA_tor = r * (R + r * sp.cos(v))
    assert numerically_zero(
        (sp.sqrt(Et * Gt - Ft**2) - dA_tor).subs(R, r + d),
        [r, d, u, v],
        [(0.2, 3.0), (0.2, 3.0), (-3.1, 3.1), (-3.1, 3.1)],
    )
    assert is_zero(Kt * dA_tor - sp.cos(v))
    assert sp.integrate(sp.cos(v), (v, 0, 2 * sp.pi), (u, 0, 2 * sp.pi)) == 0


def test_s9_geodesic_equation_from_normal_acceleration():
    """sections/09-epilogue.tex:66 — Curve acceleration in R^3 is purely normal iff u_tt^k + Gamma^k_{ij} u_t^i u_t^j = 0."""
    t = sp.Symbol("t", real=True)
    x_t = sp.Function("xt", real=True)(t)
    y_t = sp.Function("yt", real=True)(t)
    X = graph(f_generic)
    g = metric_matrix(X, x, y)
    ginv = g.inv()
    gam = christoffel_from_metric(g, (x, y))

    subs_curve = {x: x_t, y: y_t}
    gamma_curve = X.subs(subs_curve)
    gamma_dd = gamma_curve.diff(t, 2)
    tangents = [X.diff(x).subs(subs_curve), X.diff(y).subs(subs_curve)]
    ginv_curve = ginv.subs(subs_curve)
    u_dot = [x_t.diff(t), y_t.diff(t)]
    u_ddot = [x_t.diff(t, 2), y_t.diff(t, 2)]

    for k in range(2):
        tangential_comp = sum(ginv_curve[k, l] * gamma_dd.dot(tangents[l]) for l in range(2))
        geodesic_lhs = u_ddot[k] + sum(
            gam[k][i][j].subs(subs_curve) * u_dot[i] * u_dot[j] for i in range(2) for j in range(2)
        )
        assert is_zero(tangential_comp - geodesic_lhs)


def test_s9_exercise_mercator_ode_and_intrinsic_curvature():
    """sections/09-epilogue.tex:77 — Conformality ODE dy/dv = sec v integrates to ln(sec v + tan v), and sech^2 y metric has K = 1."""
    yp_fn = sp.Function("y", real=True)(v)
    # Pulling cos^2(v) du^2 + dv^2 to (x, y) = (u, y(v)) gives cos^2(v) dx^2 + (1 / y'(v)^2) dy^2:
    assert is_zero(sp.diff(sp.ln(sp.sec(v) + sp.tan(v)), v) - sp.sec(v))
    assert sp.ln(sp.sec(0) + sp.tan(0)) == 0
    # When y'(v) = sec v, 1/y'(v)^2 - cos^2(v) = 0:
    assert is_zero((1 / yp_fn.diff(v) ** 2 - sp.cos(v) ** 2).subs(yp_fn.diff(v), sp.sec(v)))

    K_merc = gaussian_curvature_orthogonal(1 / sp.cosh(y) ** 2, 1 / sp.cosh(y) ** 2, x, y)
    assert is_zero(K_merc - 1)


def test_s9_exercise_spherical_lune():
    """sections/09-epilogue.tex:87 — Spherical lune L_alpha has integral of K dA = 2 alpha and satisfies 2-gon Gauss-Bonnet."""
    alpha = sp.Symbol("alpha", positive=True)
    integral_K = sp.integrate(sp.cos(v), (v, -sp.pi / 2, sp.pi / 2), (u, 0, alpha))
    assert is_zero(integral_K - 2 * alpha)
    n = 2
    assert is_zero(((n - 2) * sp.pi + integral_K) - (alpha + alpha))


def test_h9_mercator_hint_identities():
    """hints/09.tex:6 — Mercator cosh y = ((sec v + tan v) + (sec v - tan v))/2 = sec v and orthogonal K = 1 steps."""
    exp_y = sp.sec(v) + sp.tan(v)
    exp_minus_y = 1 / exp_y
    assert is_zero(exp_minus_y - (sp.sec(v) - sp.tan(v)))
    cosh_y = sp.Rational(1, 2) * ((sp.sec(v) + sp.tan(v)) + (sp.sec(v) - sp.tan(v)))
    assert is_zero(cosh_y - sp.sec(v))
    assert is_zero(1 / cosh_y - sp.cos(v))

    E = 1 / sp.cosh(y) ** 2
    G = 1 / sp.cosh(y) ** 2
    root = sp.sqrt(E * G)
    assert is_zero(root - 1 / sp.cosh(y) ** 2)
    assert is_zero(sp.diff(G, x))
    assert is_zero(sp.diff(E, y) / root - (-2 * sp.tanh(y)))
    assert is_zero(sp.diff(sp.diff(E, y) / root, y) - (-2 / sp.cosh(y) ** 2))
    assert is_zero(-1 / (2 * root) * sp.diff(sp.diff(E, y) / root, y) - 1)


def test_h9_conformal_and_area_preserving_implies_flat_metric():
    """hints/09.tex:11 — Preserving orthogonality of (1,0),(0,1) and (1,1),(1,-1) plus area forces E = G = 1, F = 0."""
    Es, Fs, Gs = sp.symbols("Es Fs Gs", real=True)
    lam = sp.Symbol("lam", positive=True)
    g = sp.Matrix([[Es, Fs], [Fs, Gs]])
    e1, e2 = sp.Matrix([1, 0]), sp.Matrix([0, 1])
    d1, d2 = sp.Matrix([1, 1]), sp.Matrix([1, -1])

    cond1 = (e1.T * g * e2)[0]
    cond2 = (d1.T * g * d2)[0]
    assert is_zero(cond1 - Fs)
    assert is_zero(cond2 - (Es - Gs))

    g_conformal = g.subs({Fs: 0, Es: lam**2, Gs: lam**2})
    area_factor = sp.sqrt(g_conformal.det())
    assert is_zero(area_factor - lam**2)

    sol = sp.solve(area_factor - 1, lam)
    assert sol == [1]
    g_both = g_conformal.subs(lam, 1)
    assert g_both == sp.eye(2)
    assert is_zero(gaussian_curvature_classical_gauss_equation(g_both, x, y))


def test_h9_spherical_lune_equator_split():
    """hints/09.tex:15 — Equator splits lune L_alpha into two geodesic triangles of area alpha and angles alpha, pi/2, pi/2."""
    alpha = sp.Symbol("alpha", positive=True)
    north_area = sp.integrate(sp.cos(v), (v, 0, sp.pi / 2), (u, 0, alpha))
    south_area = sp.integrate(sp.cos(v), (v, -sp.pi / 2, 0), (u, 0, alpha))
    assert is_zero(north_area - alpha)
    assert is_zero(south_area - alpha)
    assert is_zero((alpha + sp.pi / 2 + sp.pi / 2) - (sp.pi + north_area))

    X_unit = sphere(radius=sp.Integer(1))
    # Equator meets meridians orthogonally:
    assert is_zero(X_unit.diff(u).dot(X_unit.diff(v)))
    # Meridian unit tangents leaving north pole along u = 0 and u = alpha have angle alpha (for 0 < alpha < pi):
    t_0 = -X_unit.diff(v).subs({u: 0, v: sp.pi / 2})
    t_alpha = -X_unit.diff(v).subs({u: alpha, v: sp.pi / 2})
    assert is_zero(t_0.dot(t_alpha) - sp.cos(alpha))
