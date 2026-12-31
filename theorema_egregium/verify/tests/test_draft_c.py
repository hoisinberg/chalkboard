"""Verification tests for pair c (§4 shape operator and §5 index notation, plus hints)."""

import sympy as sp

from geometry import (
    first_fundamental_form,
    gaussian_curvature_extrinsic,
    is_zero,
    metric_matrix,
    numerically_zero,
    second_fundamental_form,
    unit_normal,
)
from surfaces import (
    R,
    catenoid,
    cylinder,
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


def _weingarten_matrix(X, a, b):
    """Independent computation of the matrix of S = -dn in the basis (X_a, X_b)."""
    L, M, N = second_fundamental_form(X, a, b)
    return metric_matrix(X, a, b).inv() * sp.Matrix([[L, M], [M, N]])


# ---------------------------------------------------------------------------
# §4: sections/04-shape-operator.tex
# ---------------------------------------------------------------------------


def test_s4_opening_gauss_map_relation_and_cylinder_zero_area():
    """sections/04-shape-operator.tex:4-5 — n_u x n_v = K(x_u x x_v), cylinder Gauss map has zero area and K = 0."""
    # General check on wavy surface
    n_wavy = unit_normal(wavy, x, y)
    K_wavy = gaussian_curvature_extrinsic(wavy, x, y)
    residual = n_wavy.diff(x).cross(n_wavy.diff(y)) - K_wavy * wavy.diff(x).cross(wavy.diff(y))
    for comp in residual:
        assert numerically_zero(comp, [x, y], [(-1, 1), (-1, 1)], tol=1e-8)

    # Cylinder: Gauss map image lies on equator of S^2 (great circle) and has zero area
    cyl = cylinder()
    n_cyl = unit_normal(cyl, u, v)
    assert is_zero(n_cyl.dot(n_cyl) - 1)
    assert n_cyl[2] == 0
    assert sp.simplify(n_cyl.diff(u).cross(n_cyl.diff(v))) == sp.zeros(3, 1)
    assert is_zero(gaussian_curvature_extrinsic(cyl, u, v))


def test_s4_dn_chain_rule_curve_independence():
    """sections/04-shape-operator.tex:11-13 — d/dt|_{t=0} n(u(t), v(t)) = a n_u + b n_v depends only on w = a x_u + b x_v."""
    t, a, b, c2, d2 = sp.symbols("t a b c2 d2", real=True)
    x0, y0 = sp.symbols("x0 y0", real=True)
    # Curve with arbitrary second derivatives (c2, d2) at t = 0
    ut = x0 + a * t + sp.Rational(1, 2) * c2 * t**2
    vt = y0 + b * t + sp.Rational(1, 2) * d2 * t**2

    gamma_t = saddle.subs({x: ut, y: vt})
    w_curve = gamma_t.diff(t).subs(t, 0)
    w_expected = (a * saddle.diff(x) + b * saddle.diff(y)).subs({x: x0, y: y0})
    assert sp.simplify(w_curve - w_expected) == sp.zeros(3, 1)

    n_saddle = unit_normal(saddle, x, y)
    n_along_curve = n_saddle.subs({x: ut, y: vt})
    dn_curve = n_along_curve.diff(t).subs(t, 0)
    dn_expected = (a * n_saddle.diff(x) + b * n_saddle.diff(y)).subs({x: x0, y: y0})
    for comp in dn_curve - dn_expected:
        assert is_zero(comp)


def test_s4_dn_maps_tangent_plane_to_tangent_plane():
    """sections/04-shape-operator.tex:14 — n . n = 1 implies n_u . n = n_v . n = 0, so dn_p maps T_p into T_p."""
    n = unit_normal(wavy, x, y)
    a, b = sp.symbols("a b", real=True)
    assert numerically_zero(n.diff(x).dot(n), [x, y], [(-1, 1), (-1, 1)])
    assert numerically_zero(n.diff(y).dot(n), [x, y], [(-1, 1), (-1, 1)])
    dn_w = a * n.diff(x) + b * n.diff(y)
    assert numerically_zero(dn_w.dot(n), [x, y, a, b], [(-1, 1), (-1, 1), (-2, 2), (-2, 2)])


def test_s4_plane_curve_normal_turning_sign():
    """sections/04-shape-operator.tex:16 — For a unit-speed plane curve with nu = R_{pi/2} T, nu' = -kappa T."""
    s = sp.Symbol("s", real=True)
    theta = sp.Function("theta")(s)
    T = sp.Matrix([sp.cos(theta), sp.sin(theta)])
    # Rotate T by +90 degrees
    nu = sp.Matrix([-sp.sin(theta), sp.cos(theta)])
    kappa = T.diff(s).dot(nu)  # T' = kappa nu
    residual = nu.diff(s) + kappa * T
    assert sp.simplify(residual) == sp.zeros(2, 1)


def test_s4_shape_operator_linearity_on_basis():
    """sections/04-shape-operator.tex:20-25 — S_p = -dn_p satisfies S_p(a x_u + b x_v) = -a n_u - b n_v in T_p."""
    a, b = sp.symbols("a b", real=True)
    n = unit_normal(wavy, x, y)
    A = _weingarten_matrix(wavy, x, y)
    Xx, Xy = wavy.diff(x), wavy.diff(y)
    # Apply matrix A to coordinate vector [a, b]^T in basis (Xx, Xy)
    coords_Sw = A * sp.Matrix([a, b])
    Sw_from_basis = coords_Sw[0] * Xx + coords_Sw[1] * Xy
    Sw_from_def = -a * n.diff(x) - b * n.diff(y)
    for comp in Sw_from_basis - Sw_from_def:
        assert numerically_zero(comp, [x, y, a, b], [(-1, 1), (-1, 1), (-2, 2), (-2, 2)], tol=1e-8)


def test_s4_ninety_degree_rotation_no_real_eigenvalues():
    """sections/04-shape-operator.tex:28 — A 90-degree planar rotation has no real eigenvalues."""
    rot90 = sp.Matrix([[0, -1], [1, 0]])
    eigs = list(rot90.eigenvals().keys())
    assert all(not eig.is_real for eig in eigs)


def test_s4_self_adjoint_lemma_and_proof_chain():
    """sections/04-shape-operator.tex:32-42 — Full chain S(x_u).x_v = -n_u.x_v = n.x_uv = -x_u.n_v = x_u.S(x_v) and S(v).w = v.S(w)."""
    n = unit_normal(wavy, x, y)
    Xx, Xy = wavy.diff(x), wavy.diff(y)
    Xxy, Xyx = wavy.diff(x, y), wavy.diff(y, x)
    assert Xxy == Xyx

    # Differentiating x_v . n = 0 in u and x_u . n = 0 in v
    eq1 = Xyx.dot(n) + Xy.dot(n.diff(x))
    eq2 = Xxy.dot(n) + Xx.dot(n.diff(y))
    assert numerically_zero(eq1, [x, y], [(-1, 1), (-1, 1)])
    assert numerically_zero(eq2, [x, y], [(-1, 1), (-1, 1)])

    # Chain of 5 equal expressions in line 41
    SXx, SXy = -n.diff(x), -n.diff(y)
    terms = [
        SXx.dot(Xy),
        -n.diff(x).dot(Xy),
        n.dot(Xxy),
        -Xx.dot(n.diff(y)),
        Xx.dot(SXy),
    ]
    for prev, curr in zip(terms, terms[1:]):
        assert numerically_zero(prev - curr, [x, y], [(-1, 1), (-1, 1)])

    # General vectors v, w in T_p
    a1, b1, a2, b2 = sp.symbols("a1 b1 a2 b2", real=True)
    vec_v = a1 * Xx + b1 * Xy
    vec_w = a2 * Xx + b2 * Xy
    S_vec_v = a1 * SXx + b1 * SXy
    S_vec_w = a2 * SXx + b2 * SXy
    assert numerically_zero(
        S_vec_v.dot(vec_w) - vec_v.dot(S_vec_w),
        [x, y, a1, b1, a2, b2],
        [(-1, 1)] * 6,
    )


def test_s4_second_fundamental_form_coefficients_and_quadratic_form():
    """sections/04-shape-operator.tex:48-55 — L, M, N derivative forms and II(w, w) = L du^2 + 2M du dv + N dv^2."""
    n = unit_normal(wavy, x, y)
    Xx, Xy = wavy.diff(x), wavy.diff(y)
    L, M, N = second_fundamental_form(wavy, x, y)

    assert numerically_zero(L - (-Xx.dot(n.diff(x))), [x, y], [(-1, 1), (-1, 1)])
    assert numerically_zero(M - (-Xx.dot(n.diff(y))), [x, y], [(-1, 1), (-1, 1)])
    assert numerically_zero(M - (-Xy.dot(n.diff(x))), [x, y], [(-1, 1), (-1, 1)])
    assert numerically_zero(N - (-Xy.dot(n.diff(y))), [x, y], [(-1, 1), (-1, 1)])

    du_s, dv_s = sp.symbols("du dv", real=True)
    w = du_s * Xx + dv_s * Xy
    Sw = -du_s * n.diff(x) - dv_s * n.diff(y)
    quad_diff = Sw.dot(w) - (L * du_s**2 + 2 * M * du_s * dv_s + N * dv_s**2)
    assert numerically_zero(quad_diff, [x, y, du_s, dv_s], [(-1, 1)] * 4)


def test_s4_weingarten_matrix_formula_and_proof():
    """sections/04-shape-operator.tex:62-77 — Explicit 2x2 Weingarten matrix formula and linear system [L,M;M,N] = [E,F;F,G] A."""
    Es, Fs, Gs, Ls, Ms, Ns = sp.symbols("E F G L M N", real=True)
    I_mat = sp.Matrix([[Es, Fs], [Fs, Gs]])
    II_mat = sp.Matrix([[Ls, Ms], [Ms, Ns]])
    claimed_A = (1 / (Es * Gs - Fs**2)) * sp.Matrix(
        [
            [Gs * Ls - Fs * Ms, Gs * Ms - Fs * Ns],
            [Es * Ms - Fs * Ls, Es * Ns - Fs * Ms],
        ]
    )
    assert sp.simplify(I_mat.inv() * II_mat - claimed_A) == sp.zeros(2, 2)
    assert sp.simplify(I_mat * claimed_A - II_mat) == sp.zeros(2, 2)

    # Check EG - F^2 = |x_u x x_v|^2 and S(x_u), S(x_v) expansion on wavy surface
    E_w, F_w, G_w = first_fundamental_form(wavy, x, y)
    c_w = wavy.diff(x).cross(wavy.diff(y))
    assert is_zero((E_w * G_w - F_w**2) - c_w.dot(c_w))

    A_w = _weingarten_matrix(wavy, x, y)
    n_w = unit_normal(wavy, x, y)
    Xx, Xy = wavy.diff(x), wavy.diff(y)
    for comp in (A_w[0, 0] * Xx + A_w[1, 0] * Xy) - (-n_w.diff(x)):
        assert numerically_zero(comp, [x, y], [(-1, 1), (-1, 1)], tol=1e-8)
    for comp in (A_w[0, 1] * Xx + A_w[1, 1] * Xy) - (-n_w.diff(y)):
        assert numerically_zero(comp, [x, y], [(-1, 1), (-1, 1)], tol=1e-8)


def test_s4_matrix_asymmetric_in_coordinate_basis_symmetric_in_orthonormal_basis():
    """sections/04-shape-operator.tex:79 — Matrix of S need not be symmetric in (x_u, x_v), but is symmetric in an orthonormal basis."""
    A_coord = _weingarten_matrix(wavy, x, y)
    assert not numerically_zero(A_coord[0, 1] - A_coord[1, 0], [x, y], [(-1, 1), (-1, 1)])

    # Orthonormalize (x_u, x_v) by Gram-Schmidt and check matrix (u_i . S(u_j)) is symmetric
    Xx, Xy = wavy.diff(x), wavy.diff(y)
    n_w = unit_normal(wavy, x, y)
    n_x, n_y = n_w.diff(x), n_w.diff(y)

    u1 = Xx / sp.sqrt(Xx.dot(Xx))
    u2_raw = Xy - (Xy.dot(u1)) * u1
    u2 = u2_raw / sp.sqrt(u2_raw.dot(u2_raw))

    alpha = -Xy.dot(u1) / (sp.sqrt(Xx.dot(Xx)) * sp.sqrt(u2_raw.dot(u2_raw)))
    beta = 1 / sp.sqrt(u2_raw.dot(u2_raw))
    Su1 = -n_x / sp.sqrt(Xx.dot(Xx))
    Su2 = -alpha * n_x - beta * n_y
    assert numerically_zero(u1.dot(Su2) - u2.dot(Su1), [x, y], [(-1, 1), (-1, 1)])


def test_s4_K_equals_det_S_and_cross_product_proof():
    """sections/04-shape-operator.tex:83-97 — K = det S = (LN - M^2)/(EG - F^2) and n_u x n_v = (det S)(x_u x x_v)."""
    Es, Fs, Gs, Ls, Ms, Ns = sp.symbols("E F G L M N", real=True)
    A_sym = sp.Matrix([[Es, Fs], [Fs, Gs]]).inv() * sp.Matrix([[Ls, Ms], [Ms, Ns]])
    assert is_zero(A_sym.det() - (Ls * Ns - Ms**2) / (Es * Gs - Fs**2))

    # Cross product step in proof on wavy
    A_w = _weingarten_matrix(wavy, x, y)
    n_w = unit_normal(wavy, x, y)
    Xx, Xy = wavy.diff(x), wavy.diff(y)
    lhs = n_w.diff(x).cross(n_w.diff(y))
    rhs = A_w.det() * Xx.cross(Xy)
    for comp in lhs - rhs:
        assert numerically_zero(comp, [x, y], [(-1, 1), (-1, 1)], tol=1e-8)
    assert numerically_zero(A_w.det() - gaussian_curvature_extrinsic(wavy, x, y), [x, y], [(-1, 1), (-1, 1)])


def test_s4_normal_section_implicit_function_gradient_nonzero():
    """sections/04-shape-operator.tex:111 — Gradient of (x(u, v) - p) . (n(p) x w) at (u_0, v_0) is nonzero and tangent to w."""
    theta = sp.Symbol("theta", real=True)
    Xx, Xy = wavy.diff(x), wavy.diff(y)
    n_p = unit_normal(wavy, x, y)

    u1 = Xx / sp.sqrt(Xx.dot(Xx))
    u2_raw = Xy - (Xy.dot(u1)) * u1
    u2 = u2_raw / sp.sqrt(u2_raw.dot(u2_raw))
    w = sp.cos(theta) * u1 + sp.sin(theta) * u2

    m = n_p.cross(w)
    fx = Xx.dot(m)
    fy = Xy.dot(m)
    grad_sq_fn = sp.lambdify([x, y, theta], fx**2 + fy**2, "mpmath")
    for xv, yv, tv in [(0.5, 0.3, 0.0), (-0.4, 0.7, 1.1), (0.2, -0.6, 2.3)]:
        assert float(grad_sq_fn(xv, yv, tv)) > 1e-3

    # Level-curve tangent (-fy) Xx + (fx) Xy is parallel to w
    tangent_dir = (-fy) * Xx + fx * Xy
    for comp in tangent_dir.cross(w):
        assert numerically_zero(comp, [x, y, theta], [(-1, 1), (-1, 1), (-3, 3)])


def test_s4_meusnier_theorem():
    """sections/04-shape-operator.tex:117-134 — Unit-speed surface curves sharing gamma'(0) = w satisfy gamma''(0) . n = II(w, w) = kappa cos(phi)."""
    t, x0, y0, c2 = sp.symbols("t x0 y0 c2", real=True)
    E0, F0, G0 = (q.subs({x: x0, y: y0}) for q in first_fundamental_form(wavy, x, y))
    L0, M0, N0 = (q.subs({x: x0, y: y0}) for q in second_fundamental_form(wavy, x, y))
    n0 = unit_normal(wavy, x, y).subs({x: x0, y: y0})

    # Unit tangent direction (u1, v1) with E u1^2 + 2F u1 v1 + G v1^2 = 1
    raw_u1, raw_v1 = sp.Rational(3, 5), sp.Rational(-4, 5)
    norm1 = sp.sqrt(E0 * raw_u1**2 + 2 * F0 * raw_u1 * raw_v1 + G0 * raw_v1**2)
    u1, v1 = raw_u1 / norm1, raw_v1 / norm1

    xt = x0 + u1 * t + sp.Rational(1, 2) * c2 * t**2
    yt = y0 + v1 * t
    raw_gamma = wavy.subs({x: xt, y: yt})
    g1 = raw_gamma.diff(t).subs(t, 0)
    g2_raw = raw_gamma.diff(t, 2).subs(t, 0)
    # Unit-speed acceleration removes tangential part (g2_raw . g1) g1
    gamma_ss = g2_raw - (g2_raw.dot(g1)) * g1

    kn_w = L0 * u1**2 + 2 * M0 * u1 * v1 + N0 * v1**2
    # Independent of free curvature parameter c2!
    assert numerically_zero(gamma_ss.dot(n0) - kn_w, [x0, y0, c2], [(-1, 1), (-1, 1), (-3, 3)])

    kappa = sp.sqrt(gamma_ss.dot(gamma_ss))
    N_gamma = gamma_ss / kappa
    cos_phi = N_gamma.dot(n0)
    assert numerically_zero(kappa * cos_phi - kn_w, [x0, y0, c2], [(-1, 1), (-1, 1), (0.5, 3)])

    # Normal section: gamma_ss . (n0 x w) = 0 is linear in c2
    normal_to_plane = n0.cross(g1)
    lin_expr = gamma_ss.dot(normal_to_plane)
    b_term = lin_expr.subs(c2, 0)
    a_term = lin_expr.diff(c2)
    gamma_ss_normal = gamma_ss.subs(c2, -b_term / a_term)
    for comp in gamma_ss_normal - kn_w * n0:
        assert numerically_zero(comp, [x0, y0], [(-1, 1), (-1, 1)])


def test_s4_symmetric_2x2_discriminant_identity():
    """sections/04-shape-operator.tex:137 — Characteristic discriminant of [[a, b], [b, c]] is (a - c)^2 + 4b^2 >= 0."""
    a, b, c, lam = sp.symbols("a b c lam", real=True)
    M_sym = sp.Matrix([[a, b], [b, c]])
    charpoly = sp.Poly((lam * sp.eye(2) - M_sym).det(), lam)
    disc = sp.discriminant(charpoly)
    assert sp.expand(disc - ((a - c) ** 2 + 4 * b**2)) == 0


def test_s4_euler_formula_and_bounds():
    """sections/04-shape-operator.tex:145-156 — Euler's formula kappa_n(theta) = kappa_1 cos^2(theta) + kappa_2 sin^2(theta) and min/max bounds."""
    Xx, Xy = wavy.diff(x), wavy.diff(y)
    n_w = unit_normal(wavy, x, y)
    nx, ny = n_w.diff(x), n_w.diff(y)

    # Orthonormal basis (u1, u2) of T_p
    u1 = Xx / sp.sqrt(Xx.dot(Xx))
    u2_raw = Xy - (Xy.dot(u1)) * u1
    u2 = u2_raw / sp.sqrt(u2_raw.dot(u2_raw))

    alpha = -Xy.dot(u1) / (sp.sqrt(Xx.dot(Xx)) * sp.sqrt(u2_raw.dot(u2_raw)))
    beta = 1 / sp.sqrt(u2_raw.dot(u2_raw))
    Su1 = -nx / sp.sqrt(Xx.dot(Xx))
    Su2 = -alpha * nx - beta * ny

    s11, s12, s22 = u1.dot(Su1), u1.dot(Su2), u2.dot(Su2)
    # Exact orthonormal eigenbasis of 2x2 symmetric matrix [[s11, s12], [s12, s22]]
    phi = sp.Rational(1, 2) * sp.atan2(2 * s12, s11 - s22)
    e1 = sp.Matrix([sp.cos(phi), sp.sin(phi)])
    e2 = sp.Matrix([-sp.sin(phi), sp.cos(phi)])
    S_orth = sp.Matrix([[s11, s12], [s12, s22]])
    k1 = (e1.T * S_orth * e1)[0, 0]
    k2 = (e2.T * S_orth * e2)[0, 0]

    theta = sp.Symbol("theta", real=True)
    w_orth = sp.cos(theta) * e1 + sp.sin(theta) * e2
    kn_actual = (w_orth.T * S_orth * w_orth)[0, 0]
    kn_euler = k1 * sp.cos(theta) ** 2 + k2 * sp.sin(theta) ** 2
    assert numerically_zero(kn_actual - kn_euler, [x, y, theta], [(-1, 1), (-1, 1), (-3.14, 3.14)])

    f_kn = sp.lambdify([x, y, theta], kn_actual, "mpmath")
    f_k1 = sp.lambdify([x, y], k1, "mpmath")
    f_k2 = sp.lambdify([x, y], k2, "mpmath")
    val1, val2 = float(f_k1(0.4, -0.6)), float(f_k2(0.4, -0.6))
    lo, hi = min(val1, val2), max(val1, val2)
    for ang in [-2.5, -1.0, 0.0, 0.6, 1.57079632679, 2.9]:
        val = float(f_kn(0.4, -0.6, ang))
        assert lo - 1e-12 <= val <= hi + 1e-12


def test_s4_mean_curvature_trace_and_characteristic_roots():
    """sections/04-shape-operator.tex:160-168 — H = (1/2) Tr S = (EN - 2FM + GL)/(2(EG - F^2)), roots H +- sqrt(H^2 - K)."""
    Es, Fs, Gs, Ls, Ms, Ns, lam = sp.symbols("E F G L M N lam", real=True)
    A_sym = sp.Matrix([[Es, Fs], [Fs, Gs]]).inv() * sp.Matrix([[Ls, Ms], [Ms, Ns]])
    H_sym = sp.Rational(1, 2) * A_sym.trace()
    K_sym = A_sym.det()

    H_claimed = (Es * Ns - 2 * Fs * Ms + Gs * Ls) / (2 * (Es * Gs - Fs**2))
    assert is_zero(H_sym - H_claimed)

    # Characteristic polynomial of A_sym is lam^2 - 2 H lam + K
    char_poly = (lam * sp.eye(2) - A_sym).det()
    assert is_zero(char_poly - (lam**2 - 2 * H_sym * lam + K_sym))

    # Roots H +- sqrt(H^2 - K) satisfy lam^2 - 2 H lam + K = 0
    Hs, Ks = sp.symbols("H K", real=True)
    for root in [Hs + sp.sqrt(Hs**2 - Ks), Hs - sp.sqrt(Hs**2 - Ks)]:
        assert sp.simplify(root**2 - 2 * Hs * root + Ks) == 0


def test_s4_orientation_flip_effect():
    """sections/04-shape-operator.tex:177 — Swapping orientation flips n, II, S, kappa_i, H, while preserving K."""
    wavy_flipped = wavy.subs({x: u, y: v})
    # Swap parameter order (v, u) to reverse unit normal n -> -n
    n_orig = unit_normal(wavy_flipped, u, v)
    n_flip = unit_normal(wavy_flipped, v, u)
    for comp in n_orig + n_flip:
        assert numerically_zero(comp, [u, v], [(-1, 1), (-1, 1)])

    S_orig = _weingarten_matrix(wavy_flipped, u, v)
    S_flip = _weingarten_matrix(wavy_flipped, v, u)
    # Trace (2H) negates, determinant (K) is preserved
    assert numerically_zero(S_orig.trace() + S_flip.trace(), [u, v], [(-1, 1), (-1, 1)])
    assert numerically_zero(S_orig.det() - S_flip.det(), [u, v], [(-1, 1), (-1, 1)])


def test_s4_sphere_orientation_remark_computations():
    """sections/04-shape-operator.tex:178-179 — Sphere outward normal n = x/r, x_u x x_v = (r cos v) x, kappa_1 = kappa_2 = H = -1/r, K = 1/r^2."""
    X = sphere()
    cross_uv = X.diff(u).cross(X.diff(v))
    for comp in cross_uv - (r * sp.cos(v)) * X:
        assert is_zero(comp)

    n = unit_normal(X, u, v)
    for comp in (n - X / r).subs(r, 3):
        assert numerically_zero(comp, [u, v], [(-3, 3), (-1.4, 1.4)])

    # S(x_u) = -n_u = -(1/r) x_u, S(x_v) = -n_v = -(1/r) x_v
    n_exact = X / r
    assert sp.simplify(-n_exact.diff(u) - (-1 / r) * X.diff(u)) == sp.zeros(3, 1)
    assert sp.simplify(-n_exact.diff(v) - (-1 / r) * X.diff(v)) == sp.zeros(3, 1)

    A = _weingarten_matrix(X, u, v).subs(r, 3)
    for i in range(2):
        for j in range(2):
            expected = -sp.Rational(1, 3) if i == j else 0
            assert numerically_zero(A[i, j] - expected, [u, v], [(-3, 3), (-1.4, 1.4)])
    assert is_zero(gaussian_curvature_extrinsic(X, u, v) - 1 / r**2)


def test_s4_plane_vs_cylinder_mean_curvature_not_intrinsic():
    """sections/04-shape-operator.tex:182-187 — Plane (ru, v, 0) and cylinder (r cos u, r sin u, v) share (E, F, G) = (r^2, 0, 1) with H = 0 vs -1/(2r)."""
    plane = sp.Matrix([r * u, v, 0])
    cyl = cylinder()

    assert first_fundamental_form(plane, u, v) == (r**2, 0, 1)
    assert tuple(sp.simplify(q) for q in first_fundamental_form(cyl, u, v)) == (r**2, 0, 1)

    assert sp.simplify(unit_normal(plane, u, v)) == sp.Matrix([0, 0, 1])
    A_plane = _weingarten_matrix(plane, u, v)
    assert A_plane == sp.zeros(2, 2)

    n_cyl = sp.simplify(unit_normal(cyl, u, v))
    assert n_cyl == sp.Matrix([sp.cos(u), sp.sin(u), 0])
    assert sp.simplify(-n_cyl.diff(u) - (-1 / r) * cyl.diff(u)) == sp.zeros(3, 1)
    assert sp.simplify(-n_cyl.diff(v)) == sp.zeros(3, 1)

    A_cyl = _weingarten_matrix(cyl, u, v).applyfunc(sp.simplify)
    assert A_cyl == sp.diag(-1 / r, 0)
    assert sp.simplify(A_cyl.trace() / 2) == -1 / (2 * r)
    assert A_cyl.det() == 0


def test_s4_torus_worked_example():
    """sections/04-shape-operator.tex:191-208 — Every intermediate derivative, fundamental form, principal curvature, K, and sign region on the torus."""
    X = torus()
    Xu, Xv = X.diff(u), X.diff(v)
    assert sp.simplify(Xu - (R + r * sp.cos(v)) * sp.Matrix([-sp.sin(u), sp.cos(u), 0])) == sp.zeros(3, 1)
    assert sp.simplify(
        Xv - r * sp.Matrix([-sp.sin(v) * sp.cos(u), -sp.sin(v) * sp.sin(u), sp.cos(v)])
    ) == sp.zeros(3, 1)

    E_t, F_t, G_t = (sp.simplify(q) for q in first_fundamental_form(X, u, v))
    assert is_zero(E_t - (R + r * sp.cos(v)) ** 2)
    assert F_t == 0
    assert is_zero(G_t - r**2)

    n_claimed = sp.Matrix([sp.cos(v) * sp.cos(u), sp.cos(v) * sp.sin(u), sp.sin(v)])
    assert sp.simplify(Xu.cross(Xv) - r * (R + r * sp.cos(v)) * n_claimed) == sp.zeros(3, 1)
    n_actual = unit_normal(X, u, v).subs({R: 3, r: 1})
    for comp in n_actual - n_claimed:
        assert numerically_zero(comp, [u, v], [(-3, 3), (-3, 3)])

    Xuu, Xuv, Xvv = X.diff(u, 2), X.diff(u, v), X.diff(v, 2)
    assert sp.simplify(Xuu + (R + r * sp.cos(v)) * sp.Matrix([sp.cos(u), sp.sin(u), 0])) == sp.zeros(3, 1)
    assert sp.simplify(Xuv - r * sp.sin(v) * sp.Matrix([sp.sin(u), -sp.cos(u), 0])) == sp.zeros(3, 1)
    assert sp.simplify(Xvv + r * n_claimed) == sp.zeros(3, 1)

    L_t = sp.simplify(Xuu.dot(n_claimed))
    M_t = sp.simplify(Xuv.dot(n_claimed))
    N_t = sp.simplify(Xvv.dot(n_claimed))
    assert is_zero(L_t - (-(R + r * sp.cos(v)) * sp.cos(v)))
    assert M_t == 0
    assert is_zero(N_t - (-r))

    k1 = sp.simplify(L_t / E_t)
    k2 = sp.simplify(N_t / G_t)
    assert is_zero(k1 - (-sp.cos(v) / (R + r * sp.cos(v))))
    assert is_zero(k2 - (-1 / r))

    K_t = gaussian_curvature_extrinsic(X, u, v)
    K_claimed = sp.cos(v) / (r * (R + r * sp.cos(v)))
    assert is_zero(K_t - K_claimed)

    # Region signs for R = 3, r = 1
    subs_torus = {R: 3, r: 1}
    assert float(K_claimed.subs({**subs_torus, v: 0.5})) > 0
    assert float(k1.subs({**subs_torus, v: 0.5})) < 0 and float(k2.subs(subs_torus)) < 0
    assert K_claimed.subs({**subs_torus, v: sp.pi / 2}) == 0
    assert k1.subs({**subs_torus, v: sp.pi / 2}) == 0
    assert K_claimed.subs({**subs_torus, v: -sp.pi / 2}) == 0
    assert float(K_claimed.subs({**subs_torus, v: 2.5})) < 0
    assert float(k1.subs({**subs_torus, v: 2.5})) > 0 and float(k2.subs(subs_torus)) < 0


def test_s4_catenoid_and_helicoid_are_minimal_surfaces():
    """sections/04-shape-operator.tex:214 — Catenoid and helicoid both satisfy H = 0 everywhere."""
    H_cat = sp.Rational(1, 2) * _weingarten_matrix(catenoid(), u, v).trace()
    H_hel = sp.Rational(1, 2) * _weingarten_matrix(helicoid(), u, v).trace()
    assert is_zero(H_cat)
    assert is_zero(H_hel)


# ---------------------------------------------------------------------------
# §4 Hints: hints/04.tex (paired with exercises in sections/04-shape-operator.tex)
# ---------------------------------------------------------------------------


def test_h4_ex1a_sphere_second_fundamental_form_and_curvatures():
    """hints/04.tex:5-6 — Sphere E, F, G, second partials, L, M, N, Weingarten matrix, kappa_i, H, K."""
    X = sphere()
    E_s, F_s, G_s = (sp.simplify(q) for q in first_fundamental_form(X, u, v))
    assert (E_s, F_s, G_s) == (r**2 * sp.cos(v) ** 2, 0, r**2)

    Xuu, Xuv, Xvv = X.diff(u, 2), X.diff(u, v), X.diff(v, 2)
    assert sp.simplify(Xuu + r * sp.cos(v) * sp.Matrix([sp.cos(u), sp.sin(u), 0])) == sp.zeros(3, 1)
    assert sp.simplify(Xuv - r * sp.sin(v) * sp.Matrix([sp.sin(u), -sp.cos(u), 0])) == sp.zeros(3, 1)
    assert sp.simplify(Xvv + X) == sp.zeros(3, 1)

    L_s, M_s, N_s = second_fundamental_form(X, u, v)
    assert numerically_zero((L_s - (-r * sp.cos(v) ** 2)).subs(r, 2), [u, v], [(-3, 3), (-1.4, 1.4)])
    assert is_zero(M_s)
    assert numerically_zero((N_s - (-r)).subs(r, 2), [u, v], [(-3, 3), (-1.4, 1.4)])


def test_h4_ex1b_cylinder_second_fundamental_form_and_curvatures():
    """hints/04.tex:7 — Cylinder E, F, G, n, second partials, L, M, N, Weingarten matrix, kappa_i, H, K."""
    X = cylinder()
    assert tuple(sp.simplify(q) for q in first_fundamental_form(X, u, v)) == (r**2, 0, 1)
    n_c = sp.simplify(unit_normal(X, u, v))
    assert n_c == sp.Matrix([sp.cos(u), sp.sin(u), 0])
    assert sp.simplify(X.diff(u, 2) + r * n_c) == sp.zeros(3, 1)
    assert X.diff(u, v) == sp.zeros(3, 1)
    assert X.diff(v, 2) == sp.zeros(3, 1)

    L_c, M_c, N_c = (sp.simplify(q) for q in second_fundamental_form(X, u, v))
    assert (L_c, M_c, N_c) == (-r, 0, 0)
    W_c = _weingarten_matrix(X, u, v).applyfunc(sp.simplify)
    assert W_c == sp.diag(-1 / r, 0)


def test_h4_ex2_surface_of_revolution_general():
    """hints/04.tex:10-11 — Surface of revolution E, F, G, n, L, M, N, principal curvatures, H, and K."""
    rho = sp.Function("rho")(v)
    z = sp.Function("z")(v)
    X = sp.Matrix([rho * sp.cos(u), rho * sp.sin(u), z])
    sigma = sp.sqrt(rho.diff(v) ** 2 + z.diff(v) ** 2)

    Xu, Xv = X.diff(u), X.diff(v)
    assert Xu == sp.Matrix([-rho * sp.sin(u), rho * sp.cos(u), 0])
    assert Xv == sp.Matrix([rho.diff(v) * sp.cos(u), rho.diff(v) * sp.sin(u), z.diff(v)])

    E_r, F_r, G_r = (sp.simplify(q) for q in first_fundamental_form(X, u, v))
    assert is_zero(E_r - rho**2)
    assert F_r == 0
    assert is_zero(G_r - sigma**2)

    # Check x_u x x_v = rho * (z' cos u, z' sin u, -rho') so n = sigma^{-1} (z' cos u, z' sin u, -rho') for rho > 0
    n_claimed = sp.Matrix([z.diff(v) * sp.cos(u), z.diff(v) * sp.sin(u), -rho.diff(v)]) / sigma
    assert sp.simplify(Xu.cross(Xv) - rho * sigma * n_claimed) == sp.zeros(3, 1)

    L_r = sp.simplify(X.diff(u, 2).dot(n_claimed))
    M_r = sp.simplify(X.diff(u, v).dot(n_claimed))
    N_r = sp.simplify(X.diff(v, 2).dot(n_claimed))
    assert is_zero(L_r - (-rho * z.diff(v) / sigma))
    assert M_r == 0
    assert is_zero(N_r - (rho.diff(v, 2) * z.diff(v) - rho.diff(v) * z.diff(v, 2)) / sigma)

    W_r = sp.Matrix([[E_r, F_r], [F_r, G_r]]).inv() * sp.Matrix([[L_r, M_r], [M_r, N_r]])
    k1_claimed = -z.diff(v) / (rho * sigma)
    k2_claimed = (rho.diff(v, 2) * z.diff(v) - rho.diff(v) * z.diff(v, 2)) / sigma**3
    assert is_zero(W_r[0, 0] - k1_claimed)
    assert W_r[0, 1] == 0 and W_r[1, 0] == 0
    assert is_zero(W_r[1, 1] - k2_claimed)

    K_claimed = -z.diff(v) * (rho.diff(v, 2) * z.diff(v) - rho.diff(v) * z.diff(v, 2)) / (rho * sigma**4)
    assert is_zero(gaussian_curvature_extrinsic(X, u, v) - K_claimed)


def test_h4_ex2_surface_of_revolution_unit_speed_profile():
    """hints/04.tex:12 — When sigma = 1 (rho'^2 + z'^2 = 1), z'(rho'' z' - rho' z'') = rho'' and K = -rho'' / rho."""
    # General unit-speed profile: rho'(v) = cos(alpha(v)), z'(v) = sin(alpha(v))
    alpha = sp.Function("alpha")(v)
    rho_p = sp.cos(alpha)
    z_p = sp.sin(alpha)
    rho_pp = rho_p.diff(v)
    z_pp = z_p.diff(v)

    assert is_zero(rho_p**2 + z_p**2 - 1)
    assert is_zero(rho_p * rho_pp + z_p * z_pp)
    assert is_zero(z_p * (rho_pp * z_p - rho_p * z_pp) - rho_pp)

    # Also check on a concrete unit-speed surface of revolution (sphere of radius r parametrized by arc length s = r v -> v/r)
    s = sp.Symbol("s", real=True)
    rho_sph = r * sp.cos(s / r)
    z_sph = r * sp.sin(s / r)
    X_sph = sp.Matrix([rho_sph * sp.cos(u), rho_sph * sp.sin(u), z_sph])
    K_sph = gaussian_curvature_extrinsic(X_sph, u, s)
    assert is_zero(K_sph - (-rho_sph.diff(s, 2) / rho_sph))


def test_h4_ex3a_euler_formula_in_orthogonal_principal_coordinates():
    """hints/04.tex:15 — When F = M = 0, w = (cos(theta)/sqrt(E)) x_u + (sin(theta)/sqrt(G)) x_v gives II(w, w) = k1 cos^2 + k2 sin^2."""
    Es, Gs = sp.symbols("E G", positive=True)
    Ls, Ns, theta = sp.symbols("L N theta", real=True)
    W = sp.Matrix([[Es, 0], [0, Gs]]).inv() * sp.Matrix([[Ls, 0], [0, Ns]])
    assert W == sp.diag(Ls / Es, Ns / Gs)

    du_s = sp.cos(theta) / sp.sqrt(Es)
    dv_s = sp.sin(theta) / sp.sqrt(Gs)
    II_ww = Ls * du_s**2 + Ns * dv_s**2
    k1, k2 = Ls / Es, Ns / Gs
    assert is_zero(II_ww - (k1 * sp.cos(theta) ** 2 + k2 * sp.sin(theta) ** 2))


def test_h4_ex3b_orthogonal_sum_and_integral_average_equal_H():
    """hints/04.tex:16 — kappa_n(theta) + kappa_n(theta +- pi/2) = 2H and (1/(2pi)) int_0^{2pi} kappa_n(theta) dtheta = H."""
    k1, k2, theta = sp.symbols("k1 k2 theta", real=True)
    H_s = sp.Rational(1, 2) * (k1 + k2)
    kn = lambda ang: k1 * sp.cos(ang) ** 2 + k2 * sp.sin(ang) ** 2

    assert is_zero(kn(theta) + kn(theta + sp.pi / 2) - 2 * H_s)
    assert is_zero(kn(theta) + kn(theta - sp.pi / 2) - 2 * H_s)
    avg = sp.integrate(kn(theta), (theta, 0, 2 * sp.pi)) / (2 * sp.pi)
    assert is_zero(avg - H_s)


def test_h4_ex4a_meusnier_general_speed_curve():
    """hints/04.tex:19 — General-speed curve gamma_tilde''(t_0) . n(p) = II_p(v, v) and kappa cos(phi) = kappa_n(v / |v|)."""
    t, x0, y0 = sp.symbols("t x0 y0", real=True)
    xt = x0 + 2 * t + sp.Rational(3, 2) * t**2
    yt = y0 - 3 * t + sp.Rational(1, 2) * t**2
    gt = wavy.subs({x: xt, y: yt})

    vel = gt.diff(t).subs(t, 0)
    acc = gt.diff(t, 2).subs(t, 0)
    n0 = unit_normal(wavy, x, y).subs({x: x0, y: y0})
    L0, M0, N0 = (q.subs({x: x0, y: y0}) for q in second_fundamental_form(wavy, x, y))

    II_vv = L0 * 2**2 + 2 * M0 * 2 * (-3) + N0 * (-3) ** 2
    assert numerically_zero(acc.dot(n0) - II_vv, [x0, y0], [(-1, 1), (-1, 1)])

    speed_sq = vel.dot(vel)
    w = vel / sp.sqrt(speed_sq)
    acc_perp = acc - (acc.dot(w)) * w  # equals |v|^2 * gamma''(s_0)
    gamma_ss = acc_perp / speed_sq
    kappa = sp.sqrt(gamma_ss.dot(gamma_ss))
    N_gamma = gamma_ss / kappa
    cos_phi = N_gamma.dot(n0)
    kn_w = II_vv / speed_sq
    assert numerically_zero(kappa * cos_phi - kn_w, [x0, y0], [(-1, 1), (-1, 1)])


def test_h4_ex4b_oblique_section_radius_and_sphere_latitude_circle():
    """hints/04.tex:20-21 — Plane section at angle alpha has R_alpha = R_0 cos(alpha); sphere latitude v gives R_alpha = r cos(v)."""
    alpha, x0, y0 = sp.symbols("alpha x0 y0", real=True)
    p0 = wavy.subs({x: x0, y: y0})
    Xx = wavy.diff(x).subs({x: x0, y: y0})
    n0 = unit_normal(wavy, x, y).subs({x: x0, y: y0})

    w = Xx / sp.sqrt(Xx.dot(Xx))
    b_perp = n0.cross(w)
    m_alpha = -sp.sin(alpha) * n0 + sp.cos(alpha) * b_perp

    t, y2 = sp.symbols("t y2", real=True)
    xt = x0 + t / sp.sqrt(Xx.dot(Xx))
    yt = y0 + sp.Rational(1, 2) * y2 * t**2
    curve = wavy.subs({x: xt, y: yt})
    eq_second_order = (curve - p0).dot(m_alpha).diff(t, 2).subs(t, 0)
    y2_sol = -eq_second_order.subs(y2, 0) / eq_second_order.diff(y2)
    acc_raw = curve.diff(t, 2).subs({t: 0, y2: y2_sol})
    gamma_ss = acc_raw - (acc_raw.dot(w)) * w

    L0, _, _ = (q.subs({x: x0, y: y0}) for q in second_fundamental_form(wavy, x, y))
    kn_w = L0 / Xx.dot(Xx)
    R0 = 1 / sp.Abs(kn_w)
    kappa_alpha = sp.sqrt(gamma_ss.dot(gamma_ss))
    R_alpha = 1 / kappa_alpha
    # Keep x0 away from 0 so L0 = -sin(x0)cos(y0) + 2*x0*y0 != 0
    assert numerically_zero(R_alpha - R0 * sp.cos(alpha), [x0, y0, alpha], [(0.3, 1.0), (0.3, 1.0), (-1.2, 1.2)])

    # Sphere latitude circle at latitude v in (-pi/2, pi/2)
    X_sph = sphere()
    Xu_sph = X_sph.diff(u)
    w_east = sp.Matrix([-sp.sin(u), sp.cos(u), 0])
    for comp in (Xu_sph / (r * sp.cos(v)) - w_east):
        assert is_zero(comp)
    n_sph = X_sph / r
    horiz_perp = sp.Matrix([-sp.cos(u), -sp.sin(u), 0])
    assert is_zero(horiz_perp.dot(w_east))
    cos_alpha = sp.simplify(horiz_perp.dot(-n_sph))
    assert is_zero(cos_alpha - sp.cos(v))
    lat_acc = X_sph.diff(u, 2) / (r * sp.cos(v)) ** 2
    kappa_lat = sp.sqrt(sp.simplify(lat_acc.dot(lat_acc)))
    R_lat = (1 / kappa_lat).subs(r, 2)
    assert numerically_zero(R_lat - 2 * sp.cos(v), [v], [(-1.4, 1.4)])


def test_h4_ex5_rolling_cylinder_isometry_family():
    """hints/04.tex:24-25 — Rolling patch x_t has (E, F, G) = (r^2, 0, 1), kappa_1 = -t/r, kappa_2 = 0, H = -t/(2r), K = 0."""
    t = sp.Symbol("t", positive=True)
    Xt = sp.Matrix([(r / t) * sp.sin(t * u), (r / t) * (1 - sp.cos(t * u)), v])
    X0 = sp.Matrix([r * u, 0, v])

    # Limit t -> 0+ gives X0, and t = 1 gives a cylinder of radius r
    assert sp.Matrix([sp.limit(comp, t, 0, "+") for comp in Xt]) == X0
    X1 = Xt.subs(t, 1)
    assert is_zero(X1[0] ** 2 + (X1[1] - r) ** 2 - r**2)

    Xtu, Xtv = Xt.diff(u), Xt.diff(v)
    assert Xtu == sp.Matrix([r * sp.cos(t * u), r * sp.sin(t * u), 0])
    assert Xtv == sp.Matrix([0, 0, 1])

    assert tuple(sp.simplify(q) for q in first_fundamental_form(Xt, u, v)) == (r**2, 0, 1)
    assert first_fundamental_form(X0, u, v) == (r**2, 0, 1)

    nt = sp.simplify(unit_normal(Xt, u, v))
    assert nt == sp.Matrix([sp.sin(t * u), -sp.cos(t * u), 0])
    assert sp.simplify(Xt.diff(u, 2) + r * t * nt) == sp.zeros(3, 1)
    assert Xt.diff(u, v) == sp.zeros(3, 1)
    assert Xt.diff(v, 2) == sp.zeros(3, 1)

    Wt = _weingarten_matrix(Xt, u, v).applyfunc(sp.simplify)
    assert Wt == sp.diag(-t / r, 0)
    assert sp.simplify(Wt.trace() / 2) == -t / (2 * r)
    assert Wt.det() == 0


def test_h4_ex6_torus_gauss_map_cross_product():
    """hints/04.tex:28-29 — Torus n_u x n_v = (cos v) n, x_u x x_v = r(R + r cos v) n, K = cos v / (r(R + r cos v))."""
    X = torus()
    n_t = sp.Matrix([sp.cos(v) * sp.cos(u), sp.cos(v) * sp.sin(u), sp.sin(v)])
    nu, nv = n_t.diff(u), n_t.diff(v)
    assert nu == sp.Matrix([-sp.cos(v) * sp.sin(u), sp.cos(v) * sp.cos(u), 0])
    assert nv == sp.Matrix([-sp.sin(v) * sp.cos(u), -sp.sin(v) * sp.sin(u), sp.cos(v)])
    assert sp.simplify(nu.cross(nv) - sp.cos(v) * n_t) == sp.zeros(3, 1)
    assert sp.simplify(X.diff(u).cross(X.diff(v)) - r * (R + r * sp.cos(v)) * n_t) == sp.zeros(3, 1)

    ratio = sp.simplify(nu.cross(nv).dot(n_t) / X.diff(u).cross(X.diff(v)).dot(n_t))
    assert is_zero(ratio - sp.cos(v) / (r * (R + r * sp.cos(v))))
    # Orientation reversal on pi/2 < v < 3pi/2
    dot_orient = sp.simplify(nu.cross(nv).dot(X.diff(u).cross(X.diff(v)))).subs({R: 3, r: 1, v: sp.pi})
    assert dot_orient < 0


# ---------------------------------------------------------------------------
# §5: sections/05-index-notation.tex
# ---------------------------------------------------------------------------


def test_s5_metric_and_second_form_index_matrices_and_determinants():
    """sections/05-index-notation.tex:12-22 — g_ij = x_i . x_j, h_ij = x_ij . n = -x_i . n_j, det g = EG - F^2, det h = LN - M^2."""
    coords = [x, y]
    X_i = [wavy.diff(c) for c in coords]
    n_w = unit_normal(wavy, x, y)
    n_i = [n_w.diff(c) for c in coords]
    X_ij = [[wavy.diff(ci, cj) for cj in coords] for ci in coords]
    assert X_ij[0][1] == X_ij[1][0]

    g_mat = sp.Matrix([[X_i[i].dot(X_i[j]) for j in range(2)] for i in range(2)])
    h_mat = sp.Matrix([[X_ij[i][j].dot(n_w) for j in range(2)] for i in range(2)])
    h_alt = sp.Matrix([[-X_i[i].dot(n_i[j]) for j in range(2)] for i in range(2)])

    E_w, F_w, G_w = first_fundamental_form(wavy, x, y)
    L_w, M_w, N_w = second_fundamental_form(wavy, x, y)
    assert g_mat == sp.Matrix([[E_w, F_w], [F_w, G_w]])
    assert h_mat == sp.Matrix([[L_w, M_w], [M_w, N_w]])
    for i in range(2):
        for j in range(2):
            assert numerically_zero(h_mat[i, j] - h_alt[i, j], [x, y], [(-1, 1), (-1, 1)])

    assert is_zero((g_mat[0, 0] * g_mat[1, 1] - g_mat[0, 1] ** 2) - (E_w * G_w - F_w**2))
    assert is_zero((h_mat[0, 0] * h_mat[1, 1] - h_mat[0, 1] ** 2) - (L_w * N_w - M_w**2))


def test_s5_einstein_summation_fundamental_forms():
    """sections/05-index-notation.tex:26 — g_ij du^i du^j = E du^2 + 2F du dv + G dv^2 and h_ij du^i du^j = L du^2 + 2M du dv + N dv^2."""
    Es, Fs, Gs, Ls, Ms, Ns, du1, du2 = sp.symbols("E F G L M N du1 du2", real=True)
    g = sp.Matrix([[Es, Fs], [Fs, Gs]])
    h = sp.Matrix([[Ls, Ms], [Ms, Ns]])
    du_vec = [du1, du2]

    I_sum = sum(g[i, j] * du_vec[i] * du_vec[j] for i in range(2) for j in range(2))
    II_sum = sum(h[i, j] * du_vec[i] * du_vec[j] for i in range(2) for j in range(2))
    assert sp.expand(I_sum - (Es * du1**2 + 2 * Fs * du1 * du2 + Gs * du2**2)) == 0
    assert sp.expand(II_sum - (Ls * du1**2 + 2 * Ms * du1 * du2 + Ns * du2**2)) == 0


def test_s5_kronecker_delta_inverse_metric_and_coordinate_extraction():
    """sections/05-index-notation.tex:29-34 — Kronecker delta, g_il g^lk = delta^k_i, g^kl g_li = delta^k_i, and v^k = g^kl (v . x_l)."""
    Es, Fs, Gs, v1, v2 = sp.symbols("E F G v1 v2", real=True)
    g = sp.Matrix([[Es, Fs], [Fs, Gs]])
    ginv = g.inv()
    delta = sp.eye(2)

    assert ginv[0, 1] == ginv[1, 0]
    for i in range(2):
        for k in range(2):
            assert is_zero(sum(g[i, l] * ginv[l, k] for l in range(2)) - delta[k, i])
            assert is_zero(sum(ginv[k, l] * g[l, i] for l in range(2)) - delta[k, i])
            assert sum(g[i, j] * delta[k, j] for j in range(2)) == g[i, k]

    v_vec = [v1, v2]
    for k in range(2):
        assert sum(delta[k, i] * v_vec[i] for i in range(2)) == v_vec[k]

    # Coordinate extraction on wavy surface
    g_w = metric_matrix(wavy, x, y)
    ginv_w = g_w.inv()
    X_i = [wavy.diff(x), wavy.diff(y)]
    vec_v = v1 * X_i[0] + v2 * X_i[1]
    for k in range(2):
        extracted = sum(ginv_w[k, l] * vec_v.dot(X_i[l]) for l in range(2))
        assert is_zero(extracted - v_vec[k])


def test_s5_shape_operator_index_formula_and_dictionary_curvatures():
    """sections/05-index-notation.tex:49-65 — S(x_i) = -n_i = h_i^k x_k with h_i^k = g^kl h_li, H = (1/2) h_i^i = (1/2) g^ij h_ij, K = det h / det g."""
    Es, Fs, Gs, Ls, Ms, Ns = sp.symbols("E F G L M N", real=True)
    g = sp.Matrix([[Es, Fs], [Fs, Gs]])
    h = sp.Matrix([[Ls, Ms], [Ms, Ns]])
    ginv = g.inv()
    W = ginv * h  # Weingarten matrix from §4

    # h_i^k = g^kl h_li must equal (k, i)-entry W[k, i]
    h_mixed = [[sum(ginv[k, l] * h[l, i] for l in range(2)) for k in range(2)] for i in range(2)]
    for i in range(2):
        for k in range(2):
            assert is_zero(h_mixed[i][k] - W[k, i])

    # Line 61: (h_i^k x_k) . x_j = g^kl h_li g_kj = h_ij
    for i in range(2):
        for j in range(2):
            contracted = sum(ginv[k, l] * h[l, i] * g[k, j] for k in range(2) for l in range(2))
            assert is_zero(contracted - h[i, j])

    # H = (1/2) h_i^i = (1/2) g^ij h_ij = (EN - 2FM + GL)/(2(EG - F^2))
    H_trace = sp.Rational(1, 2) * sum(h_mixed[i][i] for i in range(2))
    H_double = sp.Rational(1, 2) * sum(ginv[i, j] * h[i, j] for i in range(2) for j in range(2))
    H_classical = (Es * Ns - 2 * Fs * Ms + Gs * Ls) / (2 * (Es * Gs - Fs**2))
    assert is_zero(H_trace - H_classical)
    assert is_zero(H_double - H_classical)

    # K = det S = det h / det g
    assert is_zero(W.det() - h.det() / g.det())

    # Also verify S(x_i) = -n_i = h_i^k x_k on wavy surface
    g_w = metric_matrix(wavy, x, y)
    ginv_w = g_w.inv()
    L_w, M_w, N_w = second_fundamental_form(wavy, x, y)
    h_w = sp.Matrix([[L_w, M_w], [M_w, N_w]])
    X_i = [wavy.diff(x), wavy.diff(y)]
    n_w = unit_normal(wavy, x, y)
    n_i = [n_w.diff(x), n_w.diff(y)]
    for i in range(2):
        rhs = sum(
            (sum(ginv_w[k, l] * h_w[l, i] for l in range(2)) * X_i[k] for k in range(2)),
            sp.zeros(3, 1),
        )
        for comp in (-n_i[i] - rhs):
            assert numerically_zero(comp, [x, y], [(-1, 1), (-1, 1)], tol=1e-8)


# ---------------------------------------------------------------------------
# §5 Hints: hints/05.tex (paired with exercises in sections/05-index-notation.tex)
# ---------------------------------------------------------------------------


def test_h5_ex1_explicit_inverse_metric_and_orthogonal_case():
    """hints/05.tex:5-6 — Explicit g^{11}, g^{12}, g^{21}, g^{22}, g_i1 g^1k + g_i2 g^2k = delta^k_i, and F = 0 diagonal form."""
    Es, Fs, Gs = sp.symbols("E F G", real=True)
    g = sp.Matrix([[Es, Fs], [Fs, Gs]])
    det_g = Es * Gs - Fs**2
    ginv_claimed = sp.Matrix([[Gs / det_g, -Fs / det_g], [-Fs / det_g, Es / det_g]])

    assert sp.simplify(g.inv() - ginv_claimed) == sp.zeros(2, 2)
    for i in range(2):
        for k in range(2):
            s = g[i, 0] * ginv_claimed[0, k] + g[i, 1] * ginv_claimed[1, k]
            assert is_zero(s - (1 if i == k else 0))

    assert sp.simplify(ginv_claimed.subs(Fs, 0) - sp.diag(1 / Es, 1 / Gs)) == sp.zeros(2, 2)


def test_h5_ex2_dot_product_angle_length_and_area_in_index_notation():
    """hints/05.tex:9-10 — Index formulas for v . w, angle cosine, curve speed |gamma'(t)|, and area element sqrt(det g)."""
    v1, v2, w1, w2, t = sp.symbols("v1 v2 w1 w2 t", real=True)
    g_w = metric_matrix(wavy, x, y)
    X_i = [wavy.diff(x), wavy.diff(y)]

    vec_v = v1 * X_i[0] + v2 * X_i[1]
    vec_w = w1 * X_i[0] + w2 * X_i[1]
    v_coords, w_coords = [v1, v2], [w1, w2]

    dot_index = sum(g_w[i, j] * v_coords[i] * w_coords[j] for i in range(2) for j in range(2))
    assert numerically_zero(vec_v.dot(vec_w) - dot_index, [x, y, v1, v2, w1, w2], [(-1, 1)] * 6)

    cos_geom = vec_v.dot(vec_w) / sp.sqrt(vec_v.dot(vec_v) * vec_w.dot(vec_w))
    vv_index = sum(g_w[k, l] * v_coords[k] * v_coords[l] for k in range(2) for l in range(2))
    ww_index = sum(g_w[p, q] * w_coords[p] * w_coords[q] for p in range(2) for q in range(2))
    cos_index = dot_index / sp.sqrt(vv_index * ww_index)
    assert numerically_zero(
        cos_geom - cos_index,
        [x, y, v1, v2, w1, w2],
        [(-1, 1), (-1, 1), (0.3, 1.5), (0.3, 1.5), (0.3, 1.5), (0.3, 1.5)],
    )

    # Curve speed |gamma'(t)| = sqrt(g_ij u_dot^i u_dot^j)
    u1_t = sp.sin(t)
    u2_t = t**2
    gamma_t = wavy.subs({x: u1_t, y: u2_t})
    speed_sq_geom = gamma_t.diff(t).dot(gamma_t.diff(t))
    udot = [u1_t.diff(t), u2_t.diff(t)]
    g_along = g_w.subs({x: u1_t, y: u2_t})
    speed_sq_index = sum(g_along[i, j] * udot[i] * udot[j] for i in range(2) for j in range(2))
    assert numerically_zero(speed_sq_geom - speed_sq_index, [t], [(-1.5, 1.5)])

    # Area element |x_1 x x_2| = sqrt(EG - F^2) = sqrt(det g)
    cross_12 = X_i[0].cross(X_i[1])
    assert numerically_zero(cross_12.dot(cross_12) - g_w.det(), [x, y], [(-1, 1), (-1, 1)])


def test_h5_ex3_mixed_second_form_expansion_det_and_trace():
    """hints/05.tex:13-14 — Explicit h_i^k entries, polynomial identity for det, and trace formula for H."""
    Es, Fs, Gs, Ls, Ms, Ns = sp.symbols("E F G L M N", real=True)
    g = sp.Matrix([[Es, Fs], [Fs, Gs]])
    h = sp.Matrix([[Ls, Ms], [Ms, Ns]])
    ginv = g.inv()
    det_g = Es * Gs - Fs**2

    # h_i^k = g^{k1} h_{1i} + g^{k2} h_{2i}
    h1_1 = ginv[0, 0] * h[0, 0] + ginv[0, 1] * h[1, 0]
    h2_1 = ginv[0, 0] * h[0, 1] + ginv[0, 1] * h[1, 1]
    h1_2 = ginv[1, 0] * h[0, 0] + ginv[1, 1] * h[1, 0]
    h2_2 = ginv[1, 0] * h[0, 1] + ginv[1, 1] * h[1, 1]

    assert is_zero(h1_1 - (Gs * Ls - Fs * Ms) / det_g)
    assert is_zero(h2_1 - (Gs * Ms - Fs * Ns) / det_g)
    assert is_zero(h1_2 - (Es * Ms - Fs * Ls) / det_g)
    assert is_zero(h2_2 - (Es * Ns - Fs * Ms) / det_g)

    poly_lhs = (Gs * Ls - Fs * Ms) * (Es * Ns - Fs * Ms) - (Gs * Ms - Fs * Ns) * (Es * Ms - Fs * Ls)
    poly_rhs = (Es * Gs - Fs**2) * (Ls * Ns - Ms**2)
    assert sp.expand(poly_lhs - poly_rhs) == 0

    assert is_zero((h1_1 * h2_2 - h1_2 * h2_1) - h.det() / g.det())
    assert is_zero(sp.Rational(1, 2) * (h1_1 + h2_2) - (Es * Ns - 2 * Fs * Ms + Gs * Ls) / (2 * det_g))
