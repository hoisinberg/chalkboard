"""Verification tests for pair d (sections 6-7 and hints 06-07):
Gauss formulas, Weingarten equations, Christoffel symbols, and the Theorema Egregium.
"""

import sympy as sp

from geometry import (
    christoffel_by_projection,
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
    wavy,
    x,
    y,
)


# ---------------------------------------------------------------------------
# Section 6: sections/06-christoffel.tex
# ---------------------------------------------------------------------------


def test_moving_frame_is_basis():
    """sections/06-christoffel.tex:15 — (x_1, x_2, n) is a basis of R^3 with n unit and orthogonal to x_1, x_2."""
    X = graph(f_generic)
    x1, x2 = X.diff(x), X.diff(y)
    n = unit_normal(X, x, y)
    E, F, G = first_fundamental_form(X, x, y)

    assert is_zero(n.dot(x1))
    assert is_zero(n.dot(x2))
    assert is_zero(n.dot(n) - 1)

    frame_matrix = sp.Matrix.hstack(x1, x2, n)
    assert is_zero(frame_matrix.det() - sp.sqrt(E * G - F**2))


def test_gauss_formulas_normal_component_and_decomposition():
    """sections/06-christoffel.tex:30 — Gauss formulas x_ij = Gamma^k_ij x_k + h_ij n."""
    X = graph(f_generic)
    coords = (x, y)
    tangents = [X.diff(x), X.diff(y)]
    n = unit_normal(X, x, y)
    L, M, N = second_fundamental_form(X, x, y)
    h = [[L, M], [M, N]]
    gam = christoffel_from_metric(metric_matrix(X, x, y), coords)

    for i in range(2):
        for j in range(2):
            x_ij = X.diff(coords[i]).diff(coords[j])
            assert is_zero(x_ij.dot(n) - h[i][j])
            reconstructed = gam[0][i][j] * tangents[0] + gam[1][i][j] * tangents[1] + h[i][j] * n
            for comp in range(3):
                assert is_zero(x_ij[comp] - reconstructed[comp])


def test_christoffel_lower_index_symmetry_and_count():
    """sections/06-christoffel.tex:39 — Gamma^k_ij = Gamma^k_ji reduces 8 symbols to 6 functions."""
    X = graph(f_generic)
    gam = christoffel_by_projection(X, x, y)
    all_triples = [(k, i, j) for k in range(2) for i in range(2) for j in range(2)]
    assert len(all_triples) == 8

    for k in range(2):
        assert is_zero(gam[k][0][1] - gam[k][1][0])


def test_weingarten_equations_and_proof_identities():
    """sections/06-christoffel.tex:48 — Weingarten equations n_i = -h_i^k x_k with h_i^k = g^{kl} h_{li}."""
    X = wavy
    coords = (x, y)
    tangents = [X.diff(x), X.diff(y)]
    n = unit_normal(X, x, y)
    g = metric_matrix(X, x, y)
    ginv = g.inv()
    L, M, N = second_fundamental_form(X, x, y)
    h = sp.Matrix([[L, M], [M, N]])

    # h_i^k = g^{kl} h_{li}
    h_mixed = [[sum(ginv[k, l] * h[l, i] for l in range(2)) for k in range(2)] for i in range(2)]

    for i in range(2):
        n_i = n.diff(coords[i])
        # Proof steps (lines 54-55): n_i . n = 0 and n_i . x_l = -h_{li}
        assert numerically_zero(n_i.dot(n), [x, y], [(-1, 1), (-1, 1)])
        for l in range(2):
            assert numerically_zero(n_i.dot(tangents[l]) + h[l, i], [x, y], [(-1, 1), (-1, 1)])
        # Equation (48): n_i = -h_i^k x_k
        rhs = -h_mixed[i][0] * tangents[0] - h_mixed[i][1] * tangents[1]
        for comp in range(3):
            assert numerically_zero(n_i[comp] - rhs[comp], [x, y], [(-1, 1), (-1, 1)])


def test_tangential_projection_identity():
    """sections/06-christoffel.tex:67 — x_ij . x_l = Gamma^m_ij g_{ml}."""
    X = graph(f_generic)
    coords = (x, y)
    tangents = [X.diff(x), X.diff(y)]
    g = metric_matrix(X, x, y)
    gam = christoffel_from_metric(g, coords)

    for i in range(2):
        for j in range(2):
            x_ij = X.diff(coords[i]).diff(coords[j])
            for l in range(2):
                rhs = sum(gam[m][i][j] * g[m, l] for m in range(2))
                assert is_zero(x_ij.dot(tangents[l]) - rhs)


def test_christoffel_cyclic_permutation_identity_and_metric_lemma():
    """sections/06-christoffel.tex:75 — Lemma 6.4 metric formula and cyclic-permutation identity."""
    X = graph(f_generic)
    coords = (x, y)
    tangents = [X.diff(x), X.diff(y)]
    g = metric_matrix(X, x, y)

    # Proof line 87: d_i g_{jl} + d_j g_{il} - d_l g_{ij} = 2 x_{ij} . x_l
    for i in range(2):
        for j in range(2):
            x_ij = X.diff(coords[i]).diff(coords[j])
            for l in range(2):
                cyclic = (
                    sp.diff(g[j, l], coords[i])
                    + sp.diff(g[i, l], coords[j])
                    - sp.diff(g[i, j], coords[l])
                )
                assert is_zero(cyclic - 2 * x_ij.dot(tangents[l]))

    from_metric = christoffel_from_metric(g, coords)
    from_proj = christoffel_by_projection(X, x, y)
    for k in range(2):
        for i in range(2):
            for j in range(2):
                assert is_zero(from_metric[k][i][j] - from_proj[k][i][j])


def test_inverse_metric_and_c11_intermediate_coefficients():
    """sections/06-christoffel.tex:98 — Explicit 2x2 inverse metric and c_{111}, c_{112} formulas."""
    E_fn = sp.Function("E")(u, v)
    F_fn = sp.Function("F")(u, v)
    G_fn = sp.Function("G")(u, v)
    g = sp.Matrix([[E_fn, F_fn], [F_fn, G_fn]])
    ginv_claimed = sp.Matrix([[G_fn, -F_fn], [-F_fn, E_fn]]) / (E_fn * G_fn - F_fn**2)
    assert (g * ginv_claimed).applyfunc(sp.simplify) == sp.eye(2)

    coords = (u, v)

    def c(i, j, l):
        return sp.Rational(1, 2) * (
            sp.diff(g[j, l], coords[i]) + sp.diff(g[i, l], coords[j]) - sp.diff(g[i, j], coords[l])
        )

    assert is_zero(c(0, 0, 0) - sp.Rational(1, 2) * E_fn.diff(u))
    assert is_zero(c(0, 0, 1) - (F_fn.diff(u) - sp.Rational(1, 2) * E_fn.diff(v)))

    gam = christoffel_from_metric(g, coords)
    for k in range(2):
        assert is_zero(gam[k][0][0] - (ginv_claimed[k, 0] * c(0, 0, 0) + ginv_claimed[k, 1] * c(0, 0, 1)))


def test_explicit_christoffel_efg_formulas():
    """sections/06-christoffel.tex:104 — All six Christoffel symbols in terms of E, F, G."""
    E = sp.Function("E")(u, v)
    F = sp.Function("F")(u, v)
    G = sp.Function("G")(u, v)
    g = sp.Matrix([[E, F], [F, G]])
    gam = christoffel_from_metric(g, (u, v))
    denom = 2 * (E * G - F**2)

    expected = {
        (0, 0, 0): (G * E.diff(u) - 2 * F * F.diff(u) + F * E.diff(v)) / denom,
        (1, 0, 0): (2 * E * F.diff(u) - E * E.diff(v) - F * E.diff(u)) / denom,
        (0, 0, 1): (G * E.diff(v) - F * G.diff(u)) / denom,
        (1, 0, 1): (E * G.diff(u) - F * E.diff(v)) / denom,
        (0, 1, 1): (2 * G * F.diff(v) - G * G.diff(u) - F * G.diff(v)) / denom,
        (1, 1, 1): (E * G.diff(v) - 2 * F * F.diff(v) + F * G.diff(u)) / denom,
    }
    for (k, i, j), formula in expected.items():
        assert is_zero(gam[k][i][j] - formula)
        assert is_zero(gam[k][j][i] - formula)


def test_standard_parametrizations_are_orthogonal():
    """sections/06-christoffel.tex:110 — Standard parametrizations (sphere, cylinder, cone, torus, catenoid, helicoid, surface of revolution) have F = 0."""
    rho_fn = sp.Function("rho", positive=True)(v)
    z_fn = sp.Function("z")(v)
    surf_rev = sp.Matrix([rho_fn * sp.cos(u), rho_fn * sp.sin(u), z_fn])

    for patch in [sphere(), cylinder(), cone(), torus(), catenoid(), helicoid(), surf_rev]:
        _, F_val, _ = first_fundamental_form(patch, u, v)
        assert is_zero(F_val)


def test_orthogonal_christoffel_formulas():
    """sections/06-christoffel.tex:112 — Orthogonal (F = 0) Christoffel symbol formulas."""
    E = sp.Function("E", positive=True)(u, v)
    G = sp.Function("G", positive=True)(u, v)
    gam = christoffel_from_metric(sp.diag(E, G), (u, v))

    expected = {
        (0, 0, 0): E.diff(u) / (2 * E),
        (1, 0, 0): -E.diff(v) / (2 * G),
        (0, 0, 1): E.diff(v) / (2 * E),
        (1, 0, 1): G.diff(u) / (2 * G),
        (0, 1, 1): -G.diff(u) / (2 * E),
        (1, 1, 1): G.diff(v) / (2 * G),
    }
    for (k, i, j), formula in expected.items():
        assert is_zero(gam[k][i][j] - formula)
        assert is_zero(gam[k][j][i] - formula)


def test_coordinate_curve_acceleration_and_polar_remark():
    """sections/06-christoffel.tex:124 — Remark 6.5: x_11 decomposition and polar coordinates on the flat plane."""
    # Coordinate-curve acceleration x_11 = Gamma^1_11 x_1 + Gamma^2_11 x_2 + L n
    X = graph(f_generic)
    gam_x = christoffel_from_metric(metric_matrix(X, x, y), (x, y))
    L, _, _ = second_fundamental_form(X, x, y)
    n = unit_normal(X, x, y)
    accel_diff = X.diff(x, 2) - (gam_x[0][0][0] * X.diff(x) + gam_x[1][0][0] * X.diff(y) + L * n)
    for comp in range(3):
        assert is_zero(accel_diff[comp])

    # Polar coordinates x(rho, theta) = (rho cos theta, rho sin theta, 0)
    rho, theta = sp.symbols("rho theta", positive=True)
    X_polar = sp.Matrix([rho * sp.cos(theta), rho * sp.sin(theta), 0])
    E, F, G = first_fundamental_form(X_polar, rho, theta)
    assert is_zero(E - 1)
    assert is_zero(F)
    assert is_zero(G - rho**2)

    gam_p = christoffel_from_metric(sp.diag(E, G), (rho, theta))
    assert is_zero(gam_p[0][1][1] - (-rho))
    assert is_zero(gam_p[1][0][1] - 1 / rho)

    x_tt_diff = X_polar.diff(theta, 2) - (-rho * X_polar.diff(rho))
    for comp in range(3):
        assert is_zero(x_tt_diff[comp])


# ---------------------------------------------------------------------------
# Hints for Section 6: hints/06.tex (and section 6 exercises)
# ---------------------------------------------------------------------------


def test_hint_s6_efg_c_coefficients():
    """hints/06.tex:5 — Exercise 6.1 c_{121}, c_{122}, c_{221}, c_{222} values."""
    E = sp.Function("E")(u, v)
    F = sp.Function("F")(u, v)
    G = sp.Function("G")(u, v)
    g = sp.Matrix([[E, F], [F, G]])
    coords = (u, v)

    def c(i, j, l):
        return sp.Rational(1, 2) * (
            sp.diff(g[j, l], coords[i]) + sp.diff(g[i, l], coords[j]) - sp.diff(g[i, j], coords[l])
        )

    assert is_zero(c(0, 1, 0) - sp.Rational(1, 2) * E.diff(v))
    assert is_zero(c(0, 1, 1) - sp.Rational(1, 2) * G.diff(u))
    assert is_zero(c(1, 1, 0) - (F.diff(v) - sp.Rational(1, 2) * G.diff(u)))
    assert is_zero(c(1, 1, 1) - sp.Rational(1, 2) * G.diff(v))


def test_hint_s6_polar_all_christoffel_and_direct_gauss():
    """hints/06.tex:9 — Exercise 6.2 all Christoffel symbols and direct Gauss decomposition in polar coordinates."""
    rho = sp.Symbol("rho", positive=True)
    theta = sp.Symbol("theta", real=True)
    X = sp.Matrix([rho * sp.cos(theta), rho * sp.sin(theta), 0])
    g = metric_matrix(X, rho, theta)
    assert is_zero(g[1, 1].diff(rho) - 2 * rho)

    gam = christoffel_from_metric(g, (rho, theta))
    expected = {
        (0, 0, 0): 0,
        (1, 0, 0): 0,
        (0, 0, 1): 0,
        (0, 1, 0): 0,
        (1, 0, 1): 1 / rho,
        (1, 1, 0): 1 / rho,
        (0, 1, 1): -rho,
        (1, 1, 1): 0,
    }
    for (k, i, j), val in expected.items():
        assert is_zero(gam[k][i][j] - val)

    # Direct partials (hints/06.tex:10)
    assert X.diff(rho, 2) == sp.Matrix([0, 0, 0])
    assert (X.diff(rho, theta) - (1 / rho) * X.diff(theta)).applyfunc(sp.simplify) == sp.Matrix([0, 0, 0])
    assert (X.diff(theta, 2) - (-rho) * X.diff(rho)).applyfunc(sp.simplify) == sp.Matrix([0, 0, 0])
    L, M, N = second_fundamental_form(X, rho, theta)
    assert is_zero(L) and is_zero(M) and is_zero(N)


def test_hint_s6_sphere_christoffel():
    """hints/06.tex:13 — Exercise 6.3(a) metric and Christoffel symbols of the sphere of radius r."""
    v_lat = sp.Symbol("v_lat", real=True)
    X = sp.Matrix([r * sp.cos(v_lat) * sp.cos(u), r * sp.cos(v_lat) * sp.sin(u), r * sp.sin(v_lat)])
    E, F, G = first_fundamental_form(X, u, v_lat)
    assert is_zero(E - r**2 * sp.cos(v_lat) ** 2)
    assert is_zero(F)
    assert is_zero(G - r**2)

    gam = christoffel_from_metric(sp.diag(E, G), (u, v_lat))
    gam_proj = christoffel_by_projection(X, u, v_lat)
    expected = {
        (0, 0, 0): 0,
        (1, 0, 0): sp.sin(v_lat) * sp.cos(v_lat),
        (0, 0, 1): -sp.tan(v_lat),
        (0, 1, 0): -sp.tan(v_lat),
        (1, 0, 1): 0,
        (1, 1, 0): 0,
        (0, 1, 1): 0,
        (1, 1, 1): 0,
    }
    for (k, i, j), val in expected.items():
        assert is_zero(gam[k][i][j] - val)
        assert is_zero(gam_proj[k][i][j] - val)


def test_hint_s6_surface_of_revolution_christoffel_and_arclength():
    """hints/06.tex:14 — Exercise 6.3(b) Christoffel symbols of a surface of revolution and arc-length specialization."""
    rho = sp.Function("rho", positive=True)(v)
    z = sp.Function("z")(v)
    X = sp.Matrix([rho * sp.cos(u), rho * sp.sin(u), z])
    E, F, G = first_fundamental_form(X, u, v)
    assert is_zero(E - rho**2)
    assert is_zero(F)
    assert is_zero(G - (rho.diff(v) ** 2 + z.diff(v) ** 2))

    gam = christoffel_from_metric(sp.diag(E, G), (u, v))
    speed_sq = rho.diff(v) ** 2 + z.diff(v) ** 2
    expected = {
        (0, 0, 0): 0,
        (1, 0, 0): -rho * rho.diff(v) / speed_sq,
        (0, 0, 1): rho.diff(v) / rho,
        (0, 1, 0): rho.diff(v) / rho,
        (1, 0, 1): 0,
        (1, 1, 0): 0,
        (0, 1, 1): 0,
        (1, 1, 1): (rho.diff(v) * rho.diff(v, 2) + z.diff(v) * z.diff(v, 2)) / speed_sq,
    }
    for (k, i, j), val in expected.items():
        assert is_zero(gam[k][i][j] - val)

    # Arc-length specialization rho'^2 + z'^2 = 1 tested on a unit-speed profile (rho, z) = (3 + cos v, sin v)
    rho_unit = 3 + sp.cos(v)
    z_unit = sp.sin(v)
    assert is_zero(rho_unit.diff(v) ** 2 + z_unit.diff(v) ** 2 - 1)
    X_unit = sp.Matrix([rho_unit * sp.cos(u), rho_unit * sp.sin(u), z_unit])
    gam_unit = christoffel_by_projection(X_unit, u, v)
    assert is_zero(gam_unit[1][0][0] - (-rho_unit * rho_unit.diff(v)))
    assert is_zero(gam_unit[0][0][1] - rho_unit.diff(v) / rho_unit)
    assert is_zero(gam_unit[1][1][1])


def test_hint_s6_catenoid_helicoid_shared_christoffel():
    """hints/06.tex:17 — Exercise 6.4(a) shared metric and Christoffel symbols of catenoid and helicoid."""
    X_cat = catenoid()
    X_hel = helicoid()
    E_c, F_c, G_c = first_fundamental_form(X_cat, u, v)
    E_h, F_h, G_h = first_fundamental_form(X_hel, u, v)

    for expr in [E_c - sp.cosh(v) ** 2, G_c - sp.cosh(v) ** 2, F_c, E_h - sp.cosh(v) ** 2, G_h - sp.cosh(v) ** 2, F_h]:
        assert is_zero(expr)

    gam_c = christoffel_by_projection(X_cat, u, v)
    gam_h = christoffel_by_projection(X_hel, u, v)
    expected = {
        (0, 0, 0): 0,
        (1, 0, 0): -sp.tanh(v),
        (0, 0, 1): sp.tanh(v),
        (0, 1, 0): sp.tanh(v),
        (1, 0, 1): 0,
        (1, 1, 0): 0,
        (0, 1, 1): 0,
        (1, 1, 1): sp.tanh(v),
    }
    for (k, i, j), val in expected.items():
        assert is_zero(gam_c[k][i][j] - val)
        assert is_zero(gam_h[k][i][j] - val)


def test_hint_s6_catenoid_helicoid_normals_partials_and_h_matrices():
    """hints/06.tex:18 — Exercise 6.4(b) unit normals, Gauss decompositions of second partials, and (h_ij), (tilde{h}_ij)."""
    X_cat = catenoid()
    X_hel = helicoid()
    n_cat = unit_normal(X_cat, u, v)
    n_hel = unit_normal(X_hel, u, v)

    n_cat_claimed = sp.Matrix([sp.cos(u) / sp.cosh(v), sp.sin(u) / sp.cosh(v), -sp.tanh(v)])
    n_hel_claimed = sp.Matrix([-sp.sin(u), sp.cos(u), -sp.sinh(v)]) / sp.cosh(v)
    for comp in range(3):
        assert is_zero(n_cat[comp] - n_cat_claimed[comp])
        assert is_zero(n_hel[comp] - n_hel_claimed[comp])

    # Catenoid second partials
    xu, xv = X_cat.diff(u), X_cat.diff(v)
    for comp in range(3):
        assert is_zero(X_cat.diff(u, 2)[comp] - (-sp.tanh(v) * xv - n_cat)[comp])
        assert is_zero(X_cat.diff(u, v)[comp] - (sp.tanh(v) * xu)[comp])
        assert is_zero(X_cat.diff(v, 2)[comp] - (sp.tanh(v) * xv + n_cat)[comp])

    # Helicoid second partials
    txu, txv = X_hel.diff(u), X_hel.diff(v)
    for comp in range(3):
        assert is_zero(X_hel.diff(u, 2)[comp] - (-sp.tanh(v) * txv)[comp])
        assert is_zero(X_hel.diff(u, v)[comp] - (sp.tanh(v) * txu + n_hel)[comp])
        assert is_zero(X_hel.diff(v, 2)[comp] - (sp.tanh(v) * txv)[comp])

    L_c, M_c, N_c = second_fundamental_form(X_cat, u, v)
    L_h, M_h, N_h = second_fundamental_form(X_hel, u, v)
    assert sp.Matrix([[L_c, M_c], [M_c, N_c]]).applyfunc(sp.simplify) == sp.Matrix([[-1, 0], [0, 1]])
    assert sp.Matrix([[L_h, M_h], [M_h, N_h]]).applyfunc(sp.simplify) == sp.Matrix([[0, 1], [1, 0]])


# ---------------------------------------------------------------------------
# Section 7: sections/07-theorema-egregium.tex
# ---------------------------------------------------------------------------


def test_mixed_third_partials_compatibility():
    """sections/07-theorema-egregium.tex:12 — Compatibility condition x_112 = x_121."""
    X = graph(f_generic)
    x_112 = X.diff(x, 2).diff(y)
    x_121 = X.diff(x).diff(y).diff(x)
    for comp in range(3):
        assert is_zero(x_112[comp] - x_121[comp])


def test_classical_gauss_equation_general_and_examples():
    """sections/07-theorema-egregium.tex:21 — Proposition 7.1 classical Gauss equation -EK = ..."""
    X_gen = graph(f_generic)
    g_gen = metric_matrix(X_gen, x, y)
    K_int = gaussian_curvature_classical_gauss_equation(g_gen, x, y)
    K_ext = gaussian_curvature_extrinsic(X_gen, x, y)
    assert is_zero(K_int - K_ext)

    for patch, a, b in [(sphere(), u, v), (torus(), u, v), (catenoid(), u, v), (helicoid(), u, v), (saddle, x, y)]:
        assert is_zero(
            gaussian_curvature_classical_gauss_equation(metric_matrix(patch, a, b), a, b)
            - gaussian_curvature_extrinsic(patch, a, b)
        )

    assert numerically_zero(
        gaussian_curvature_classical_gauss_equation(metric_matrix(wavy, x, y), x, y)
        - gaussian_curvature_extrinsic(wavy, x, y),
        [x, y],
        [(-1, 1), (-1, 1)],
    )


def test_x112_and_x121_frame_expansions():
    """sections/07-theorema-egregium.tex:40 — Frame expansions (eq:s7-x112-expanded) and (eq:s7-x121-expanded)."""
    X = wavy
    x1, x2 = X.diff(x), X.diff(y)
    n = unit_normal(X, x, y)
    g = metric_matrix(X, x, y)
    ginv = g.inv()
    L, M, N = second_fundamental_form(X, x, y)
    h = sp.Matrix([[L, M], [M, N]])
    gam = christoffel_from_metric(g, (x, y))

    # h_i^k = g^{kl} h_{li}
    h1_1 = sum(ginv[0, l] * h[l, 0] for l in range(2))
    h1_2 = sum(ginv[1, l] * h[l, 0] for l in range(2))
    h2_1 = sum(ginv[0, l] * h[l, 1] for l in range(2))
    h2_2 = sum(ginv[1, l] * h[l, 1] for l in range(2))

    x112_expanded = (
        (gam[0][0][0].diff(y) + gam[0][0][0] * gam[0][0][1] + gam[1][0][0] * gam[0][1][1] - L * h2_1) * x1
        + (gam[1][0][0].diff(y) + gam[0][0][0] * gam[1][0][1] + gam[1][0][0] * gam[1][1][1] - L * h2_2) * x2
        + (L.diff(y) + gam[0][0][0] * M + gam[1][0][0] * N) * n
    )
    x121_expanded = (
        (gam[0][0][1].diff(x) + gam[0][0][1] * gam[0][0][0] + gam[1][0][1] * gam[0][0][1] - M * h1_1) * x1
        + (gam[1][0][1].diff(x) + gam[0][0][1] * gam[1][0][0] + gam[1][0][1] * gam[1][0][1] - M * h1_2) * x2
        + (M.diff(x) + gam[0][0][1] * L + gam[1][0][1] * M) * n
    )

    x112_actual = X.diff(x, 2).diff(y)
    x121_actual = X.diff(x).diff(y).diff(x)
    for comp in range(3):
        assert numerically_zero(x112_actual[comp] - x112_expanded[comp], [x, y], [(-1, 1), (-1, 1)])
        assert numerically_zero(x121_actual[comp] - x121_expanded[comp], [x, y], [(-1, 1), (-1, 1)])


def test_gauss_proof_mixed_shape_operator_determinant_identity():
    """sections/07-theorema-egregium.tex:52 — h_1^2, h_2^2 formulas and L h_2^2 - M h_1^2 = E K."""
    E, F, G, L, M, N = sp.symbols("E F G L M N")
    g = sp.Matrix([[E, F], [F, G]])
    ginv = g.inv()
    h = sp.Matrix([[L, M], [M, N]])

    h1_2 = sum(ginv[1, l] * h[l, 0] for l in range(2))
    h2_2 = sum(ginv[1, l] * h[l, 1] for l in range(2))
    denom = E * G - F**2
    K = (L * N - M**2) / denom

    assert is_zero(h1_2 - (-F * L + E * M) / denom)
    assert is_zero(h2_2 - (-F * M + E * N) / denom)
    assert is_zero((L * h2_2 - M * h1_2) - E * K)


def test_unit_sphere_gauss_equation_hand_check():
    """sections/07-theorema-egregium.tex:58 — Unit sphere check of the classical Gauss equation gives K = 1."""
    E = sp.cos(v) ** 2
    G = sp.Integer(1)
    gam = christoffel_from_metric(sp.diag(E, G), (u, v))

    assert is_zero(gam[1][0][0] - sp.sin(v) * sp.cos(v))
    assert is_zero(gam[0][0][1] - (-sp.tan(v)))

    rhs = (
        gam[1][0][1].diff(u)
        - gam[1][0][0].diff(v)
        + gam[0][0][1] * gam[1][0][0]
        + gam[1][0][1] ** 2
        - gam[1][0][0] * gam[1][1][1]
        - gam[0][0][0] * gam[1][0][1]
    )
    assert is_zero(rhs - (-sp.cos(v) ** 2))
    assert is_zero(-rhs / E - 1)


def test_theorema_egregium_isometry_invariance():
    """sections/07-theorema-egregium.tex:66 — Theorem 7.2: locally isometric patches have identical K."""
    # Pair 1: catenoid and helicoid
    X_cat, X_hel = catenoid(), helicoid()
    assert metric_matrix(X_cat, u, v).applyfunc(sp.simplify) == metric_matrix(X_hel, u, v).applyfunc(sp.simplify)
    assert is_zero(gaussian_curvature_extrinsic(X_cat, u, v) - gaussian_curvature_extrinsic(X_hel, u, v))

    # Pair 2: flat plane (r u, v, 0) and cylinder (r cos u, r sin u, v) share E = r^2, F = 0, G = 1
    X_plane = sp.Matrix([r * u, v, 0])
    X_cyl = cylinder(r)
    assert metric_matrix(X_plane, u, v).applyfunc(sp.simplify) == metric_matrix(X_cyl, u, v).applyfunc(sp.simplify)
    assert is_zero(gaussian_curvature_extrinsic(X_plane, u, v))
    assert is_zero(gaussian_curvature_extrinsic(X_cyl, u, v))


def test_mean_curvature_trace_formula_and_plane_cylinder_contrast():
    """sections/07-theorema-egregium.tex:85 — 2H = (GL - 2FM + EN)/(EG - F^2), and plane vs cylinder H and K."""
    E, F, G, L, M, N = sp.symbols("E F G L M N")
    g = sp.Matrix([[E, F], [F, G]])
    h = sp.Matrix([[L, M], [M, N]])
    shape_matrix = g.inv() * h
    two_H = sp.trace(shape_matrix)
    assert is_zero(two_H - (G * L - 2 * F * M + E * N) / (E * G - F**2))

    # Plane (r u, v, 0): H = 0, K = 0
    X_plane = sp.Matrix([r * u, v, 0])
    Lp, Mp, Np = second_fundamental_form(X_plane, u, v)
    assert is_zero(Lp) and is_zero(Mp) and is_zero(Np)

    # Cylinder (r cos u, r sin u, v): outward normal gives H = -1/(2r) (so H = +/- 1/(2r) by orientation), K = 0
    X_cyl = cylinder(r)
    Ec, Fc, Gc = first_fundamental_form(X_cyl, u, v)
    Lc, Mc, Nc = second_fundamental_form(X_cyl, u, v)
    H_cyl = (Gc * Lc - 2 * Fc * Mc + Ec * Nc) / (2 * (Ec * Gc - Fc**2))
    assert is_zero(H_cyl - (-1 / (2 * r)))
    assert is_zero(gaussian_curvature_extrinsic(X_cyl, u, v))


def test_codazzi_mainardi_equations_classical():
    """sections/07-theorema-egregium.tex:92 — Remark 7.3 Codazzi-Mainardi equations (eq:s7-codazzi-explicit)."""
    for patch, a, b, ranges in [
        (wavy, x, y, [(-1, 1), (-1, 1)]),
        (torus(), u, v, [(-2, 2), (-2, 2)]),
    ]:
        subs = {r: sp.Integer(1), R: sp.Integer(3)}
        X_sub = patch.subs(subs)
        g = metric_matrix(X_sub, a, b)
        L, M, N = second_fundamental_form(X_sub, a, b)
        gam = christoffel_from_metric(g, (a, b))

        eq1 = (L.diff(b) - M.diff(a)) - (
            L * gam[0][0][1] + M * (gam[1][0][1] - gam[0][0][0]) - N * gam[1][0][0]
        )
        eq2 = (M.diff(b) - N.diff(a)) - (
            L * gam[0][1][1] + M * (gam[1][1][1] - gam[0][0][1]) - N * gam[1][0][1]
        )
        assert numerically_zero(eq1, [a, b], ranges)
        assert numerically_zero(eq2, [a, b], ranges)


def test_bonnet_rigid_motion_invariance_of_fundamental_forms():
    """sections/07-theorema-egregium.tex:97 — Proper rigid motions preserve E, F, G and L, M, N."""
    alpha = sp.Rational(1, 2)
    ca, sa = sp.cos(alpha), sp.sin(alpha)
    # Proper 3D rotation Q in SO(3) and translation b
    Rz = sp.Matrix([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
    Rx = sp.Matrix([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    Q = Rz * Rx
    b_vec = sp.Matrix([sp.Integer(2), sp.Integer(-3), sp.Integer(5)])

    X = saddle
    X_moved = Q * X + b_vec
    for f1, f2 in zip(first_fundamental_form(X, x, y), first_fundamental_form(X_moved, x, y)):
        assert is_zero(f1 - f2)
    for s1, s2 in zip(second_fundamental_form(X, x, y), second_fundamental_form(X_moved, x, y)):
        assert numerically_zero(s1 - s2, [x, y], [(-2, 2), (-2, 2)])


def test_orthogonal_coordinates_corollary_and_integrating_factor_proof():
    """sections/07-theorema-egregium.tex:107 — Corollary 7.4 formula and proof intermediate steps (eq:s7-orth-grouped)."""
    a = sp.Function("a")(u, v)
    b = sp.Function("b")(u, v)
    # Positive generic metric coefficients E = exp(2a), G = exp(2b) so sqrt(EG) = exp(a + b) simplifies cleanly
    E = sp.exp(2 * a)
    G = sp.exp(2 * b)

    K_classical = gaussian_curvature_classical_gauss_equation(sp.diag(E, G), u, v)
    K_orth = gaussian_curvature_orthogonal(E, G, u, v)
    assert is_zero(K_classical - K_orth)

    # Intermediate grouped identity (eq:s7-orth-grouped, lines 114-115)
    bracket_v = (E.diff(v) / (2 * G)).diff(v) + (G.diff(v) / (2 * G) - E.diff(v) / (2 * E)) * (E.diff(v) / (2 * G))
    bracket_u = (G.diff(u) / (2 * G)).diff(u) + (G.diff(u) / (2 * G) - E.diff(u) / (2 * E)) * (G.diff(u) / (2 * G))
    assert is_zero(-E * K_classical - (bracket_v + bracket_u))

    # Integrating factor phi = sqrt(G / E) = exp(b - a) (lines 117-118)
    phi = sp.exp(b - a)
    for w in (u, v):
        assert is_zero(phi.diff(w) - phi * (G.diff(w) / (2 * G) - E.diff(w) / (2 * E)))

    root_EG = sp.exp(a + b)
    assert is_zero(phi * bracket_v - (E.diff(v) / (2 * root_EG)).diff(v))
    assert is_zero(phi * bracket_u - (G.diff(u) / (2 * root_EG)).diff(u))


# ---------------------------------------------------------------------------
# Hints for Section 7: hints/07.tex (and section 7 exercises)
# ---------------------------------------------------------------------------


def test_ex_and_hint_s7_fk_formula():
    """sections/07-theorema-egregium.tex:136 — Exercise 7.1 and hints/07.tex:5 formula for FK."""
    # Symbolic algebraic step: L h_2^1 - M h_1^1 = -F K
    E, F, G, L, M, N = sp.symbols("E F G L M N")
    denom = E * G - F**2
    g = sp.Matrix([[E, F], [F, G]])
    ginv = g.inv()
    h = sp.Matrix([[L, M], [M, N]])
    h1_1 = sum(ginv[0, l] * h[l, 0] for l in range(2))
    h2_1 = sum(ginv[0, l] * h[l, 1] for l in range(2))
    assert is_zero(h1_1 - (G * L - F * M) / denom)
    assert is_zero(h2_1 - (G * M - F * N) / denom)
    assert is_zero((L * h2_1 - M * h1_1) - (-F * (L * N - M**2) / denom))

    # Differential identity on a generic graph (where F = f_x f_y != 0)
    X = graph(f_generic)
    gx = metric_matrix(X, x, y)
    gam = christoffel_from_metric(gx, (x, y))
    rhs_fk = gam[0][0][1].diff(x) - gam[0][0][0].diff(y) + gam[1][0][1] * gam[0][0][1] - gam[1][0][0] * gam[0][1][1]
    assert is_zero(gx[0, 1] * gaussian_curvature_extrinsic(X, x, y) - rhs_fk)

    # Collapses to 0 = 0 when F = 0
    E_fn = sp.Function("E", positive=True)(u, v)
    G_fn = sp.Function("G", positive=True)(u, v)
    gam_orth = christoffel_from_metric(sp.diag(E_fn, G_fn), (u, v))
    rhs_orth = (
        gam_orth[0][0][1].diff(u)
        - gam_orth[0][0][0].diff(v)
        + gam_orth[1][0][1] * gam_orth[0][0][1]
        - gam_orth[1][0][0] * gam_orth[0][1][1]
    )
    assert is_zero(rhs_orth)


def test_hint_s7_gk_companion_formula():
    """hints/07.tex:6 — Exercise 7.1 companion formula for -GK from x_221 = x_212."""
    X = graph(f_generic)
    gx = metric_matrix(X, x, y)
    gam = christoffel_from_metric(gx, (x, y))
    rhs_gk = (
        gam[0][0][1].diff(y)
        - gam[0][1][1].diff(x)
        + gam[1][0][1] * gam[0][1][1]
        + gam[0][0][1] * gam[0][0][1]
        - gam[0][1][1] * gam[0][0][0]
        - gam[1][1][1] * gam[0][0][1]
    )
    assert is_zero(-gx[1, 1] * gaussian_curvature_extrinsic(X, x, y) - rhs_gk)


def test_ex_and_hint_s7_orthonormal_frame_orthogonal_derivation():
    """sections/07-theorema-egregium.tex:145 — Exercise 7.2 and hints/07.tex:9-11 orthonormal-frame derivation."""
    # Invert a torus in the sphere of radius 1 centered at (2, 0, 0): conformal => F = 0,
    # while E != G, M != 0, and E_u, E_v, G_u, G_v are all nonzero!
    X_tor = torus().subs({R: sp.Integer(3), r: sp.Integer(1)})
    shifted = X_tor - sp.Matrix([sp.Integer(2), 0, 0])
    # Reparametrize u -> u + u^2/5, v -> v + v^2/7 so E != G even along special lines
    X = (shifted / shifted.dot(shifted)).subs({u: u + u**2 / 5, v: v + v**2 / 7})

    E, F, G = first_fundamental_form(X, u, v)
    pts_ranges = [(0.2, 1.2), (0.2, 1.2)]
    assert numerically_zero(F, [u, v], pts_ranges)

    e1 = X.diff(u) / sp.sqrt(E)
    e2 = X.diff(v) / sp.sqrt(G)
    n = unit_normal(X, u, v)
    L, M, N = second_fundamental_form(X, u, v)
    root_EG = sp.sqrt(E * G)
    K_ext = gaussian_curvature_extrinsic(X, u, v)

    # Part (a) and hints/07.tex:9
    assert numerically_zero(e1.diff(u).dot(e2) - (-E.diff(v) / (2 * root_EG)), [u, v], pts_ranges)
    assert numerically_zero(e1.diff(v).dot(e2) - (G.diff(u) / (2 * root_EG)), [u, v], pts_ranges)

    # Part (b) and hints/07.tex:10
    lhs_b = e1.diff(v).dot(e2).diff(u) - e1.diff(u).dot(e2).diff(v)
    rhs_b = e1.diff(v).dot(e2.diff(u)) - e1.diff(u).dot(e2.diff(v))
    assert numerically_zero(lhs_b - rhs_b, [u, v], pts_ranges)

    # Part (c) and hints/07.tex:11
    assert numerically_zero(e1.diff(u).dot(n) - L / sp.sqrt(E), [u, v], pts_ranges)
    assert numerically_zero(e1.diff(v).dot(n) - M / sp.sqrt(E), [u, v], pts_ranges)
    assert numerically_zero(e2.diff(u).dot(n) - M / sp.sqrt(G), [u, v], pts_ranges)
    assert numerically_zero(e2.diff(v).dot(n) - N / sp.sqrt(G), [u, v], pts_ranges)
    assert numerically_zero(rhs_b - (M**2 - L * N) / root_EG, [u, v], pts_ranges)
    assert numerically_zero(rhs_b - (-root_EG * K_ext), [u, v], pts_ranges)


def test_ex_and_hint_s7_geodesic_parallel_and_polar():
    """sections/07-theorema-egregium.tex:152 — Exercise 7.3 and hints/07.tex:14-15 K = -(sqrt G)_uu / sqrt G."""
    h = sp.Function("h", positive=True)(u, v)
    G = h**2
    assert is_zero(G.diff(u) / sp.sqrt(G) - 2 * sp.sqrt(G).diff(u))

    K_orth = gaussian_curvature_orthogonal(sp.Integer(1), G, u, v)
    assert is_zero(K_orth - (-sp.sqrt(G).diff(u, 2) / sp.sqrt(G)))

    # Polar coordinates x(u, v) = (u cos v, u sin v, 0) (u > 0)
    u_pos = sp.Symbol("u_pos", positive=True)
    X_polar = sp.Matrix([u_pos * sp.cos(v), u_pos * sp.sin(v), 0])
    Ep, Fp, Gp = first_fundamental_form(X_polar, u_pos, v)
    assert is_zero(Ep - 1) and is_zero(Fp) and is_zero(Gp - u_pos**2)
    assert is_zero(sp.sqrt(Gp) - u_pos)
    assert is_zero(sp.sqrt(Gp).diff(u_pos, 2))
    assert is_zero(gaussian_curvature_orthogonal(Ep, Gp, u_pos, v))


def test_ex_and_hint_s7_codazzi_index_notation():
    """sections/07-theorema-egregium.tex:156 — Exercise 7.4 and hints/07.tex:18 index-notation Codazzi-Mainardi equations."""
    X = wavy
    coords = (x, y)
    g = metric_matrix(X, x, y)
    L, M, N = second_fundamental_form(X, x, y)
    h = [[L, M], [M, N]]
    gam = christoffel_from_metric(g, coords)

    # All 8 index triples (i, j, p) in {0, 1}^3
    for i in range(2):
        for j in range(2):
            for p in range(2):
                lhs = h[i][j].diff(coords[p]) + sum(gam[m][i][j] * h[m][p] for m in range(2))
                rhs = h[i][p].diff(coords[j]) + sum(gam[m][i][p] * h[m][j] for m in range(2))
                assert numerically_zero(lhs - rhs, [x, y], [(-1, 1), (-1, 1)])

    # Check the two explicit n-component equations in hints/07.tex:18
    eq_112 = (L.diff(y) + gam[0][0][0] * M + gam[1][0][0] * N) - (
        M.diff(x) + gam[0][0][1] * L + gam[1][0][1] * M
    )
    eq_122 = (M.diff(y) + gam[0][0][1] * M + gam[1][0][1] * N) - (
        N.diff(x) + gam[0][1][1] * L + gam[1][1][1] * M
    )
    assert numerically_zero(eq_112, [x, y], [(-1, 1), (-1, 1)])
    assert numerically_zero(eq_122, [x, y], [(-1, 1), (-1, 1)])


def test_hint_s7_codazzi_sphere_evaluation():
    """hints/07.tex:19 — Sphere evaluation of L, M, N, Gamma and both forms of Codazzi-Mainardi equations."""
    v_lat = sp.Symbol("v_lat", real=True)
    # Assume cos(v_lat) > 0 for |v_lat| < pi/2 by substituting v_lat in (-1.2, 1.2) or using positive cos_v
    X = sphere(r)
    L, M, N = second_fundamental_form(X, u, v)
    # For |v| < pi/2, sqrt(cos(v)^2) = cos(v)
    assert numerically_zero((L - (-r * sp.cos(v) ** 2)).subs(r, 2), [u, v], [(-2, 2), (-1.2, 1.2)])
    assert is_zero(M)
    assert numerically_zero((N - (-r)).subs(r, 2), [u, v], [(-2, 2), (-1.2, 1.2)])

    L_sp = -r * sp.cos(v_lat) ** 2
    M_sp = sp.Integer(0)
    N_sp = -r
    gam = christoffel_from_metric(sp.diag(r**2 * sp.cos(v_lat) ** 2, r**2), (u, v_lat))

    # Classical rearranged form (eq:s7-codazzi-explicit): reduces to 2 r cos v sin v = 2 r cos v sin v and 0 = 0
    lhs1_classical = L_sp.diff(v_lat) - M_sp.diff(u)
    rhs1_classical = (
        L_sp * gam[0][0][1] + M_sp * (gam[1][0][1] - gam[0][0][0]) - N_sp * gam[1][0][0]
    )
    assert is_zero(lhs1_classical - 2 * r * sp.cos(v_lat) * sp.sin(v_lat))
    assert is_zero(rhs1_classical - 2 * r * sp.cos(v_lat) * sp.sin(v_lat))

    lhs2_classical = M_sp.diff(v_lat) - N_sp.diff(u)
    rhs2_classical = (
        L_sp * gam[0][1][1] + M_sp * (gam[1][1][1] - gam[0][0][1]) - N_sp * gam[1][0][1]
    )
    assert is_zero(lhs2_classical)
    assert is_zero(rhs2_classical)

    # Index / un-rearranged form (hints/07.tex:18): reduces to r cos v sin v = r cos v sin v and 0 = 0
    lhs1_index = L_sp.diff(v_lat) + gam[0][0][0] * M_sp + gam[1][0][0] * N_sp
    rhs1_index = M_sp.diff(u) + gam[0][0][1] * L_sp + gam[1][0][1] * M_sp
    assert is_zero(lhs1_index - r * sp.cos(v_lat) * sp.sin(v_lat))
    assert is_zero(rhs1_index - r * sp.cos(v_lat) * sp.sin(v_lat))
