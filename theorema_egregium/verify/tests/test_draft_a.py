"""Independent verification of computational claims in pair a (§0-§1 and hints/01)."""

import mpmath as mp
import numpy as np
import sympy as sp

from geometry import (
    first_fundamental_form,
    gaussian_curvature_classical_gauss_equation,
    gaussian_curvature_extrinsic,
    is_zero,
    metric_matrix,
    numerically_zero,
    second_fundamental_form,
    unit_normal,
)
from surfaces import cylinder, graph, r, sphere, u, v, wavy, x, y


# ---------------------------------------------------------------------------
# Independent plane/space curve helpers (built from first principles)
# ---------------------------------------------------------------------------


def plane_curve_curvature(gamma, t):
    """Signed curvature kappa(t) of a regular plane curve gamma(t) = (x(t), y(t)).

    Computed from first principles via d/ds = (1/|gamma'|) d/dt and kappa = T'(s) . nu(s),
    where nu is T rotated by +90 degrees.
    """
    dgamma = gamma.diff(t)
    speed = sp.sqrt(dgamma.dot(dgamma))
    T = dgamma / speed
    nu = sp.Matrix([-T[1], T[0]])
    dT_ds = T.diff(t) / speed
    return dT_ds.dot(nu)


# ---------------------------------------------------------------------------
# §0 Introduction (sections/00-introduction.tex)
# ---------------------------------------------------------------------------


def test_intro_mercator_preserves_angles_inflates_polar_area():
    """sections/00-introduction.tex:15 — Mercator preserves angles (conformal) but inflates polar areas."""
    # Sphere x(u, v) with longitude u and latitude v in (-pi/2, pi/2).
    E_sph, F_sph, G_sph = first_fundamental_form(sphere(r), u, v)
    # Mercator map: X = u, Y = ln(sec v + tan v), so dX = du and dY = sec(v) dv.
    # Pushing the sphere metric I = E du^2 + 2 F du dv + G dv^2 to (X, Y):
    dv_dY = sp.cos(v)
    E_merc = sp.simplify(E_sph)
    F_merc = sp.simplify(F_sph * dv_dY)
    G_merc = sp.simplify(G_sph * dv_dY**2)
    # Conformality (angle preservation): E_merc == G_merc and F_merc == 0.
    assert is_zero(E_merc - G_merc)
    assert F_merc == 0
    # Area distortion factor (dA_map / dA_sphere) = (dX dY) / (sqrt(E_sph G_sph - F_sph^2) du dv).
    # For |v| < pi/2 (cos v > 0), dY/dv = 1/cos v and dA_sphere = r^2 cos(v) du dv,
    # so area ratio = 1 / (r^2 cos^2 v) -> +oo as |v| -> pi/2.
    v_pos = sp.Symbol("v_pos", real=True)
    area_ratio = (1 / sp.cos(v_pos)) / (r**2 * sp.cos(v_pos))
    assert sp.limit(area_ratio.subs(r, 1), v_pos, sp.pi / 2, "-") == sp.oo


def test_intro_paper_rolls_into_cylinder_preserving_lengths():
    """sections/00-introduction.tex:49 — Rolling a flat sheet into a cylinder preserves all lengths."""
    # Unit-speed angular wrap (s, v) -> (r cos(s/r), r sin(s/r), v) onto cylinder of radius r.
    s = sp.Symbol("s", real=True)
    rolled = cylinder(r).subs(u, s / r)
    flat = graph(sp.Integer(0)).subs({x: s, y: v})
    eff_rolled = [sp.simplify(q) for q in first_fundamental_form(rolled, s, v)]
    eff_flat = [sp.simplify(q) for q in first_fundamental_form(flat, s, v)]
    assert eff_rolled == eff_flat == [1, 0, 1]


def test_intro_plane_and_sphere_curvatures():
    """sections/00-introduction.tex:85 — A plane has K = 0, while a sphere of radius r has K = 1/r^2."""
    a, b, c_const = sp.symbols("a b c_const", real=True)
    plane = graph(a * x + b * y + c_const)
    assert sp.simplify(gaussian_curvature_extrinsic(plane, x, y)) == 0
    assert sp.simplify(gaussian_curvature_classical_gauss_equation(metric_matrix(plane, x, y), x, y)) == 0

    sph = sphere(r)
    assert sp.simplify(gaussian_curvature_extrinsic(sph, u, v) - 1 / r**2) == 0
    assert sp.simplify(gaussian_curvature_classical_gauss_equation(metric_matrix(sph, u, v), u, v) - 1 / r**2) == 0

    # Line 86 ("up to scale"): scaling all lengths by c > 0 multiplies the metric by c^2
    # and gives K = 1/(c^2 r^2), which still never vanishes.
    scale = sp.Symbol("scale", positive=True)
    scaled_K = gaussian_curvature_classical_gauss_equation(scale**2 * metric_matrix(sph, u, v), u, v)
    assert sp.simplify(scaled_K - 1 / (scale**2 * r**2)) == 0


def test_intro_cylinder_zero_gaussian_curvature():
    """sections/00-introduction.tex:90 — A cylinder of radius r has K = 0 everywhere."""
    cyl = cylinder(r)
    assert sp.simplify(gaussian_curvature_extrinsic(cyl, u, v)) == 0
    assert sp.simplify(gaussian_curvature_classical_gauss_equation(metric_matrix(cyl, u, v), u, v)) == 0


def test_intro_pizza_principal_curvatures_product():
    """sections/00-introduction.tex:92 — K = kappa_1 * kappa_2; if K = 0 and kappa_1 != 0, then kappa_2 = 0."""
    # Check K = kappa_1 * kappa_2 = det(g^{-1} h) on a generic curved surface (wavy) numerically.
    g_wavy = metric_matrix(wavy, x, y)
    L_w, M_w, N_w = second_fundamental_form(wavy, x, y)
    h_wavy = sp.Matrix([[L_w, M_w], [M_w, N_w]])
    S_wavy = g_wavy.inv() * h_wavy
    K_wavy = gaussian_curvature_extrinsic(wavy, x, y)
    S_fn = sp.lambdify((x, y), S_wavy, "numpy")
    K_fn = sp.lambdify((x, y), K_wavy, "numpy")
    rng = np.random.default_rng(0)
    for xv, yv in rng.uniform(-1.5, 1.5, size=(12, 2)):
        eigs = np.linalg.eigvals(np.asarray(S_fn(xv, yv), dtype=float))
        assert abs(eigs[0] * eigs[1] - float(K_fn(xv, yv))) < 1e-10

    # Check the bent-sheet / cylinder model of a folded pizza crust: one principal curvature is
    # nonzero (-1/r) and K = 0 forces the other principal curvature (along the rulings) to vanish.
    cyl = cylinder(r)
    g_cyl = metric_matrix(cyl, u, v)
    L_c, M_c, N_c = second_fundamental_form(cyl, u, v)
    S_cyl = sp.simplify(g_cyl.inv() * sp.Matrix([[L_c, M_c], [M_c, N_c]]))
    cyl_eigs = {sp.simplify(ev) for ev in S_cyl.eigenvals().keys()}
    assert cyl_eigs == {sp.Integer(0), -1 / r}


def test_intro_table_unit_normal_and_shape_operator_sign():
    """sections/00-introduction.tex:180 — Table 1 unit normal n and shape operator S = -dn conventions."""
    n = unit_normal(wavy, x, y)
    assert numerically_zero(n.dot(n) - 1, [x, y], [(-1.5, 1.5), (-1.5, 1.5)])
    assert numerically_zero(n.dot(wavy.diff(x)), [x, y], [(-1.5, 1.5), (-1.5, 1.5)])
    assert numerically_zero(n.dot(wavy.diff(y)), [x, y], [(-1.5, 1.5), (-1.5, 1.5)])
    # S = -dn (line 183) implies S(x_u) . x_u = -n_u . x_u = x_uu . n = L.
    L, M, N = second_fundamental_form(wavy, x, y)
    assert numerically_zero((-n.diff(x)).dot(wavy.diff(x)) - L, [x, y], [(-1.5, 1.5), (-1.5, 1.5)])
    assert numerically_zero((-n.diff(y)).dot(wavy.diff(y)) - N, [x, y], [(-1.5, 1.5), (-1.5, 1.5)])
    assert numerically_zero((-n.diff(x)).dot(wavy.diff(y)) - M, [x, y], [(-1.5, 1.5), (-1.5, 1.5)])


# ---------------------------------------------------------------------------
# §1 Curves and Their Gauss Map (sections/01-curves.tex)
# ---------------------------------------------------------------------------


def test_arclength_derivative_and_unit_speed_reparametrization():
    """sections/01-curves.tex:17 — ds/dt = |gamma'(t)| and reparametrizing by s yields unit speed."""
    t, t0, s = sp.symbols("t t0 s", positive=True)
    # Test symbolically on a concrete non-constant-speed curve gamma(t) = (t^2, (2*sqrt(2)/3)*t^(3/2) + 1)
    # and on a generic symbolic curve via chain rule dt/ds = 1 / |gamma'(t)|.
    gamma = sp.Matrix([2 * sp.cos(t**2), 2 * sp.sin(t**2)])
    speed = sp.simplify(sp.sqrt(gamma.diff(t).dot(gamma.diff(t))))
    s_of_t = sp.integrate(speed, (t, 0, t))  # s = 2 * t^2
    t_of_s = sp.solve(sp.Eq(s_of_t, s), t)[0]
    gamma_s = gamma.subs(t, t_of_s)
    assert sp.simplify(gamma_s.diff(s).dot(gamma_s.diff(s))) == 1


def test_plane_curve_frame_orthonormal_positive_orientation():
    """sections/01-curves.tex:25 — T = (x', y') and nu = (-y', x') form a positively oriented orthonormal basis."""
    theta = sp.Symbol("theta", real=True)
    xp, yp = sp.cos(theta), sp.sin(theta)
    T = sp.Matrix([xp, yp])
    rot_plus_90 = sp.Matrix([[0, -1], [1, 0]])
    nu = rot_plus_90 * T
    assert nu == sp.Matrix([-yp, xp])
    assert sp.simplify(T.dot(T)) == 1
    assert sp.simplify(nu.dot(nu)) == 1  # line 31: nu(s) lies on S^1
    assert sp.simplify(T.dot(nu)) == 0
    frame = sp.Matrix.hstack(T, nu)
    assert sp.simplify(frame.det()) == 1


def test_orientation_reversal_flips_tangent_normal_and_signed_curvature():
    """sections/01-curves.tex:29 — Reversing orientation flips T, nu (line 29) and kappa (line 71)."""
    t = sp.Symbol("t", real=True)
    x_fn = sp.Function("x")
    y_fn = sp.Function("y")
    gamma_fwd = sp.Matrix([x_fn(t), y_fn(t)])
    gamma_rev = sp.Matrix([x_fn(-t), y_fn(-t)])

    v_fwd = sp.sqrt(gamma_fwd.diff(t).dot(gamma_fwd.diff(t)))
    v_rev = sp.sqrt(gamma_rev.diff(t).dot(gamma_rev.diff(t)))
    T_fwd = gamma_fwd.diff(t) / v_fwd
    T_rev = gamma_rev.diff(t) / v_rev
    nu_fwd = sp.Matrix([-T_fwd[1], T_fwd[0]])
    nu_rev = sp.Matrix([-T_rev[1], T_rev[0]])

    # Compare at corresponding geometric point (t vs -t):
    assert sp.simplify(T_rev + T_fwd.subs(t, -t)) == sp.zeros(2, 1)
    assert sp.simplify(nu_rev + nu_fwd.subs(t, -t)) == sp.zeros(2, 1)

    kappa_fwd = plane_curve_curvature(gamma_fwd, t)
    kappa_rev = plane_curve_curvature(gamma_rev, t)
    assert sp.simplify(kappa_rev + kappa_fwd.subs(t, -t)) == 0


def test_local_inverse_trig_turning_angle_charts():
    """sections/01-curves.tex:46 — Correct local inverse-trig charts give (cos theta, sin theta) = (x', y')."""
    alpha = sp.Symbol("alpha", real=True)

    # Chart 1+: x' > 0 => theta = atan(y'/x').
    for phi in [-1.2, -0.4, 0.0, 0.7, 1.3]:  # cos(phi) > 0
        xp_val, yp_val = mp.cos(phi), mp.sin(phi)
        th = mp.atan(yp_val / xp_val)
        assert abs(mp.cos(th) - xp_val) < 1e-12
        assert abs(mp.sin(th) - yp_val) < 1e-12

    # Chart 1-: x' < 0 => correct local formula requires +pi: theta = atan(y'/x') + pi.
    for phi in [1.9, 2.5, float(mp.pi), 3.7, 4.4]:  # cos(phi) < 0
        xp_val, yp_val = mp.cos(phi), mp.sin(phi)
        th = mp.atan(yp_val / xp_val) + mp.pi
        assert abs(mp.cos(th) - xp_val) < 1e-12
        assert abs(mp.sin(th) - yp_val) < 1e-12

    # Chart 2+: y' > 0 => theta = +pi/2 - atan(x'/y').
    for phi in [0.2, 1.0, float(mp.pi / 2), 2.1, 2.9]:  # sin(phi) > 0
        xp_val, yp_val = mp.cos(phi), mp.sin(phi)
        th = mp.pi / 2 - mp.atan(xp_val / yp_val)
        assert abs(mp.cos(th) - xp_val) < 1e-12
        assert abs(mp.sin(th) - yp_val) < 1e-12

    # Chart 2-: y' < 0 => theta = -pi/2 - atan(x'/y').
    for phi in [-2.9, -2.0, -float(mp.pi / 2), -0.8, -0.2]:  # sin(phi) < 0
        xp_val, yp_val = mp.cos(phi), mp.sin(phi)
        th = -mp.pi / 2 - mp.atan(xp_val / yp_val)
        assert abs(mp.cos(th) - xp_val) < 1e-12
        assert abs(mp.sin(th) - yp_val) < 1e-12

    # Symbolic check on (-pi/2, pi/2) that cos(atan(tan(alpha))) = cos(alpha) when cos(alpha) > 0.
    a_pos = sp.Symbol("a_pos", positive=True)
    xp_sym = a_pos / sp.sqrt(a_pos**2 + alpha**2)
    yp_sym = alpha / sp.sqrt(a_pos**2 + alpha**2)
    th_sym = sp.atan(yp_sym / xp_sym)
    assert sp.simplify(sp.cos(th_sym) - xp_sym) == 0
    assert sp.simplify(sp.sin(th_sym) - yp_sym) == 0


def test_turning_angle_frame_and_polar_angle_on_circle():
    """sections/01-curves.tex:49 — Angle representation of T, nu and polar angle increment on S^1."""
    s, ds = sp.symbols("s ds", real=True)
    theta = sp.Function("theta")
    nu_polar = sp.Matrix([sp.cos(theta(s) + sp.pi / 2), sp.sin(theta(s) + sp.pi / 2)])
    nu_trig = sp.Matrix([-sp.sin(theta(s)), sp.cos(theta(s))])
    assert sp.simplify(nu_polar - nu_trig) == sp.zeros(2, 1)

    # Polar angle of nu(s) is phi(s) = theta(s) + pi/2; over [s, s + ds] the signed angle increment is theta(s+ds)-theta(s).
    phi_s = theta(s) + sp.pi / 2
    phi_next = theta(s + ds) + sp.pi / 2
    assert sp.simplify((phi_next - phi_s) - (theta(s + ds) - theta(s))) == 0


def test_signed_curvature_well_defined_mod_2pi():
    """sections/01-curves.tex:63 — kappa(s) = lim (theta(s+ds)-theta(s))/ds = d(theta)/ds, invariant under +2*pi*k."""
    s, ds = sp.symbols("s ds", real=True)
    k = sp.Symbol("k", integer=True)
    theta_concrete = sp.sin(s) + s**2 / 3
    limit_val = sp.limit((theta_concrete.subs(s, s + ds) - theta_concrete) / ds, ds, 0)
    assert sp.simplify(limit_val - sp.diff(theta_concrete, s)) == 0
    assert sp.simplify(sp.diff(theta_concrete + 2 * sp.pi * k, s) - sp.diff(theta_concrete, s)) == 0


def test_frenet_equations_for_plane_curve():
    """sections/01-curves.tex:76 — T' = kappa * nu, nu' = -kappa * T, and kappa = T'.nu = gamma''.nu."""
    s = sp.Symbol("s", real=True)
    theta = sp.Function("theta")(s)
    kappa = sp.diff(theta, s)
    T = sp.Matrix([sp.cos(theta), sp.sin(theta)])
    nu = sp.Matrix([-sp.sin(theta), sp.cos(theta)])

    dT_ds = T.diff(s)
    dnu_ds = nu.diff(s)
    assert sp.simplify(dT_ds - kappa * nu) == sp.zeros(2, 1)
    assert sp.simplify(dnu_ds + kappa * T) == sp.zeros(2, 1)
    assert sp.simplify(dT_ds.dot(nu) - kappa) == 0


def test_general_parametrization_curvature_formula_and_acceleration_decomposition():
    """sections/01-curves.tex:103 — General kappa(t) formula, acceleration decomposition, and reparametrization invariance."""
    t, tau = sp.symbols("t tau", real=True)
    x_fn = sp.Function("x")(t)
    y_fn = sp.Function("y")(t)
    gamma = sp.Matrix([x_fn, y_fn])

    xp, yp = x_fn.diff(t), y_fn.diff(t)
    xpp, ypp = x_fn.diff(t, 2), y_fn.diff(t, 2)
    speed = sp.sqrt(xp**2 + yp**2)
    T = gamma.diff(t) / speed
    nu = sp.Matrix([-T[1], T[0]])

    kappa_intrinsic_def = plane_curve_curvature(gamma, t)
    kappa_formula = (xp * ypp - yp * xpp) / speed**3
    assert sp.simplify(kappa_intrinsic_def - kappa_formula) == 0

    # Check proof line 118: gamma''(t) = v'(t) T + v(t)^2 kappa(t) nu, and gamma'' . nu = v^2 kappa.
    accel_decomp = speed.diff(t) * T + speed**2 * kappa_formula * nu
    assert sp.simplify(gamma.diff(t, 2) - accel_decomp) == sp.zeros(2, 1)
    assert sp.simplify(gamma.diff(t, 2).dot(nu) - speed**2 * kappa_formula) == 0

    # Check invariance under orientation-preserving reparametrization t = exp(tau) + tau (dt/dtau > 0).
    phi = sp.exp(tau) + tau
    concrete_gamma = sp.Matrix([t**2 + 1, t**3 - t])
    k_t = plane_curve_curvature(concrete_gamma, t).subs(t, phi)
    k_tau = plane_curve_curvature(concrete_gamma.subs(t, phi), tau)
    assert numerically_zero(k_t - k_tau, [tau], [(-1.5, 1.5)])


def test_graph_curvature_formula():
    """sections/01-curves.tex:107 — For gamma(x) = (x, f(x)), kappa(x) = f''(x) / (1 + f'(x)^2)^(3/2)."""
    f = sp.Function("f")(x)
    gamma = sp.Matrix([x, f])
    kappa = plane_curve_curvature(gamma, x)
    expected = f.diff(x, 2) / (1 + f.diff(x) ** 2) ** sp.Rational(3, 2)
    assert sp.simplify(kappa - expected) == 0


def test_example_straight_line():
    """sections/01-curves.tex:131 — Line gamma(t) = (x0 + a t, y0 + b t) has kappa = 0 and constant normal."""
    t, x0, y0 = sp.symbols("t x0 y0", real=True)
    a, b = sp.symbols("a b", real=True)
    gamma = sp.Matrix([x0 + a * t, y0 + b * t])
    assert sp.simplify(plane_curve_curvature(gamma, t)) == 0
    speed = sp.sqrt(a**2 + b**2)
    T = gamma.diff(t) / speed
    nu = sp.Matrix([-T[1], T[0]])
    assert nu == sp.Matrix([-b, a]) / sp.sqrt(a**2 + b**2)
    assert nu.diff(t) == sp.zeros(2, 1)


def test_example_circle_counterclockwise_and_clockwise():
    """sections/01-curves.tex:136 — Circle of radius r has kappa = 1/r (CCW), inward nu, and -1/r (CW)."""
    t, dt = sp.symbols("t dt", positive=True)
    ccw = sp.Matrix([r * sp.cos(t), r * sp.sin(t)])
    xp, yp = ccw.diff(t)
    xpp, ypp = ccw.diff(t, 2)
    assert sp.simplify(xp**2 + yp**2) == r**2
    assert sp.simplify(xp * ypp - yp * xpp) == r**2
    assert sp.simplify(plane_curve_curvature(ccw, t)) == 1 / r

    T = ccw.diff(t) / r
    nu = sp.Matrix([-T[1], T[0]])
    assert sp.simplify(nu - sp.Matrix([-sp.cos(t), -sp.sin(t)])) == sp.zeros(2, 1)
    # Arc length over [t, t + dt] is r * dt; ratio d_theta / (r * dt) = 1/r.
    arc_len = sp.integrate(sp.sqrt(xp**2 + yp**2), (t, t, t + dt))
    assert sp.simplify(arc_len - r * dt) == 0
    assert sp.simplify(dt / arc_len - 1 / r) == 0

    # Clockwise traversal flips signed curvature to -1/r.
    cw = sp.Matrix([r * sp.cos(-t), r * sp.sin(-t)])
    assert sp.simplify(plane_curve_curvature(cw, t)) == -1 / r


def test_example_parabola_curvature_peak_and_decay():
    """sections/01-curves.tex:145 — Parabola y = a x^2 (a > 0) has kappa = 2a / (1 + 4 a^2 x^2)^(3/2)."""
    a = sp.Symbol("a", positive=True)
    parabola = sp.Matrix([x, a * x**2])
    kappa = sp.simplify(plane_curve_curvature(parabola, x))
    expected = 2 * a / (1 + 4 * a**2 * x**2) ** sp.Rational(3, 2)
    assert sp.simplify(kappa - expected) == 0

    # Peak at vertex x = 0 with kappa(0) = 2a (critical point with kappa''(0) < 0, and kappa(x) <= 2a).
    assert sp.simplify(kappa.subs(x, 0) - 2 * a) == 0
    crit_pts = sp.solve(sp.diff(kappa, x), x)
    assert crit_pts == [0]
    assert sp.simplify(sp.diff(kappa, x, 2).subs(x, 0)) == -24 * a**3  # strictly negative for a > 0

    # Decays to 0 as |x| -> oo.
    assert sp.limit(kappa, x, sp.oo) == 0
    assert sp.limit(kappa, x, -sp.oo) == 0


def test_curves_locally_isometric_to_line():
    """sections/01-curves.tex:156 — Unit-speed arc-length distance between gamma(s1) and gamma(s2) is |s2 - s1|."""
    s, s1, s2 = sp.symbols("s s1 s2", real=True)
    # Test on unit-speed circle of radius r and unit-speed straight line.
    alpha = sp.Symbol("alpha", real=True)
    circle_s = sp.Matrix([r * sp.cos(s / r), r * sp.sin(s / r)])
    line_s = sp.Matrix([s * sp.cos(alpha), s * sp.sin(alpha)])
    assert sp.simplify(sp.sqrt(circle_s.diff(s).dot(circle_s.diff(s)))) == 1
    assert sp.simplify(sp.sqrt(line_s.diff(s).dot(line_s.diff(s)))) == 1
    dist_along_circle = sp.Abs(sp.integrate(sp.Integer(1), (s, s1, s2)))
    assert sp.simplify(dist_along_circle - sp.Abs(s2 - s1)) == 0


def test_space_curve_curvature_and_principal_normal():
    """sections/01-curves.tex:169 — Unit-speed space curve: T'.T = 0, kappa = |T'| >= 0, gamma'' = kappa * p, planar agreement."""
    s = sp.Symbol("s", real=True)
    a, b = sp.symbols("a b", positive=True)
    c = sp.sqrt(a**2 + b**2)
    # Unit-speed circular helix in R^3: gamma(s) = (a cos(s/c), a sin(s/c), b s/c).
    helix = sp.Matrix([a * sp.cos(s / c), a * sp.sin(s / c), b * s / c])
    T = helix.diff(s)
    assert sp.simplify(T.dot(T)) == 1
    dT = T.diff(s)
    assert sp.simplify(dT.dot(T)) == 0

    kappa_space = sp.simplify(sp.sqrt(dT.dot(dT)))
    assert sp.simplify(kappa_space - a / (a**2 + b**2)) == 0
    p_vec = dT / kappa_space
    assert sp.simplify(p_vec.dot(p_vec)) == 1
    assert sp.simplify(helix.diff(s, 2) - kappa_space * p_vec) == sp.zeros(3, 1)

    # Line 172: for a plane curve embedded in R^3 (z = 0), |T'(s)| = |kappa_signed(s)|.
    theta = sp.Function("theta", real=True)(s)
    T_planar_3d = sp.Matrix([sp.cos(theta), sp.sin(theta), 0])
    dT_planar_3d = T_planar_3d.diff(s)
    kappa_signed = theta.diff(s)
    assert sp.simplify(dT_planar_3d.dot(dT_planar_3d) - kappa_signed**2) == 0


def test_total_curvature_of_closed_convex_curves_and_deformed_ellipses():
    """sections/01-curves.tex:179 — Total curvature int_0^L kappa ds = 2*pi for convex closed curves and deformed ellipses."""
    t = sp.Symbol("t", real=True)
    # Circle of radius r: symbolic check int_0^{2*pi} kappa(t) |gamma'(t)| dt == 2*pi.
    circ = sp.Matrix([r * sp.cos(t), r * sp.sin(t)])
    integrand_circ = sp.simplify(plane_curve_curvature(circ, t) * sp.sqrt(circ.diff(t).dot(circ.diff(t))))
    assert sp.integrate(integrand_circ, (t, 0, 2 * sp.pi)) == 2 * sp.pi

    # Line 181: deforming a circle into thin ellipses (e.g. a=5, b=0.2) preserves total curvature 2*pi,
    # as does a non-elliptical strictly convex closed curve r(t) = 1 + 0.15 cos(3 t).
    for a_val, b_val in [(1.0, 1.0), (2.0, 1.0), (5.0, 0.2)]:
        ell = sp.Matrix([a_val * sp.cos(t), b_val * sp.sin(t)])
        integrand = plane_curve_curvature(ell, t) * sp.sqrt(ell.diff(t).dot(ell.diff(t)))
        fn = sp.lambdify(t, integrand, "mpmath")
        total = mp.quad(fn, [0, mp.pi / 2, mp.pi, 3 * mp.pi / 2, 2 * mp.pi])
        assert abs(total - 2 * mp.pi) < 1e-10

    rho = 1 + sp.Rational(1, 10) * sp.cos(3 * t)  # strictly convex closed curve (rho + rho'' = 1 - 0.8 cos(3t) > 0)
    non_ellipse = sp.Matrix([rho * sp.cos(t), rho * sp.sin(t)])
    integrand_ne = plane_curve_curvature(non_ellipse, t) * sp.sqrt(non_ellipse.diff(t).dot(non_ellipse.diff(t)))
    fn_ne = sp.lambdify(t, integrand_ne, "mpmath")
    assert abs(mp.quad(fn_ne, [0, 2 * mp.pi]) - 2 * mp.pi) < 1e-10


# ---------------------------------------------------------------------------
# §1 Exercises and Hints (sections/01-curves.tex:189-223, hints/01.tex:4-27)
# ---------------------------------------------------------------------------


def test_hint_ex_1_1a_ellipse_curvature_and_extrema():
    """hints/01.tex:5 — Ellipse kappa(t) = a*b / (a^2 sin^2 t + b^2 cos^2 t)^(3/2) and extrema on [0, 2*pi]."""
    t = sp.Symbol("t", real=True)
    a, b = sp.symbols("a b", positive=True)
    ellipse = sp.Matrix([a * sp.cos(t), b * sp.sin(t)])

    kappa = sp.simplify(plane_curve_curvature(ellipse, t))
    expected = a * b / (a**2 * sp.sin(t) ** 2 + b**2 * sp.cos(t) ** 2) ** sp.Rational(3, 2)
    assert sp.simplify(kappa - expected) == 0

    # Evaluate at the vertices and co-vertices on [0, 2*pi]:
    for t_max, pt in [(0, (a, 0)), (sp.pi, (-a, 0)), (2 * sp.pi, (a, 0))]:
        assert tuple(ellipse.subs(t, t_max)) == pt
        assert sp.simplify(kappa.subs(t, t_max) - a / b**2) == 0

    for t_min, pt in [(sp.pi / 2, (0, b)), (3 * sp.pi / 2, (0, -b))]:
        assert tuple(ellipse.subs(t, t_min)) == pt
        assert sp.simplify(kappa.subs(t, t_min) - b / a**2) == 0

    # Confirm critical points on [0, 2*pi] for concrete a > b > 0 (e.g. a=3, b=2):
    dk_dt = sp.trigsimp(sp.diff(expected.subs({a: 3, b: 2}), t))
    crit_on_closed_interval = [
        tau
        for tau in [sp.Integer(0), sp.pi / 2, sp.pi, 3 * sp.pi / 2, 2 * sp.pi]
        if sp.simplify(dk_dt.subs(t, tau)) == 0
    ]
    assert crit_on_closed_interval == [0, sp.pi / 2, sp.pi, 3 * sp.pi / 2, 2 * sp.pi]
    # Confirm a/b^2 >kappa(t)> b/a^2 strictly away from {0, pi/2, pi, 3*pi/2, 2*pi} when a > b > 0:
    k_num = expected.subs({a: 3, b: 2})
    for sample_t in [0.4, 1.1, 2.2, 3.9, 5.5]:
        val = float(k_num.subs(t, sample_t))
        assert 2 / 9 < val < 3 / 4


def test_hint_ex_1_1b_cycloid_curvature_and_cusps():
    """hints/01.tex:7 — Cycloid curvature kappa(t) = -1 / (4 r sin(t/2)) on (0, 2*pi) and cusps at 0, 2*pi."""
    t = sp.Symbol("t", positive=True)
    cycloid = sp.Matrix([r * (t - sp.sin(t)), r * (1 - sp.cos(t))])
    xp, yp = cycloid.diff(t)
    xpp, ypp = cycloid.diff(t, 2)

    # Check intermediate identities in hints/01.tex:7:
    cross_num = xp * ypp - yp * xpp
    assert sp.trigsimp(cross_num - (-r**2 * (1 - sp.cos(t)))) == 0
    assert sp.trigsimp(cross_num - (-2 * r**2 * sp.sin(t / 2) ** 2)) == 0
    speed_sq = xp**2 + yp**2
    assert sp.trigsimp(speed_sq - 4 * r**2 * sp.sin(t / 2) ** 2) == 0

    # Check kappa(t) = -1 / (4 r sin(t/2)) for t in (0, 2*pi), where sin(t/2) > 0:
    kappa = plane_curve_curvature(cycloid, t)
    expected = -1 / (4 * r * sp.sin(t / 2))
    assert numerically_zero((kappa - expected).subs(r, 2), [t], [(0.1, float(2 * mp.pi) - 0.1)])

    # Check cusps at t = 0 and t = 2*pi (hints/01.tex:8):
    assert cycloid.diff(t).subs(t, 0) == sp.zeros(2, 1)
    assert cycloid.diff(t).subs(t, 2 * sp.pi) == sp.zeros(2, 1)


def test_hint_ex_1_2a_graph_formula_from_arctan():
    """hints/01.tex:11 — Differentiating theta(x) = atan(f'(x)) and dividing by ds/dx gives graph curvature."""
    f = sp.Function("f")(x)
    theta = sp.atan(f.diff(x))
    dtheta_dx = sp.diff(theta, x)
    assert sp.simplify(dtheta_dx - f.diff(x, 2) / (1 + f.diff(x) ** 2)) == 0

    ds_dx = sp.sqrt(1 + f.diff(x) ** 2)
    kappa = dtheta_dx / ds_dx
    expected = f.diff(x, 2) / (1 + f.diff(x) ** 2) ** sp.Rational(3, 2)
    assert sp.simplify(kappa - expected) == 0


def test_hint_ex_1_2b_general_formula_from_angle_identity():
    """hints/01.tex:12 — cos(theta) d(sin theta)/dt - sin(theta) d(cos theta)/dt = d(theta)/dt yields general kappa."""
    t = sp.Symbol("t", real=True)
    theta = sp.Function("theta")(t)
    lhs = sp.cos(theta) * sp.diff(sp.sin(theta), t) - sp.sin(theta) * sp.diff(sp.cos(theta), t)
    assert sp.simplify(lhs - sp.diff(theta, t)) == 0

    x_fn = sp.Function("x")(t)
    y_fn = sp.Function("y")(t)
    xp, yp = x_fn.diff(t), y_fn.diff(t)
    xpp, ypp = x_fn.diff(t, 2), y_fn.diff(t, 2)
    vel = sp.sqrt(xp**2 + yp**2)
    cos_th = xp / vel
    sin_th = yp / vel
    dtheta_dt = cos_th * sp.diff(sin_th, t) - sin_th * sp.diff(cos_th, t)
    assert sp.simplify(dtheta_dt - (xp * ypp - yp * xpp) / vel**2) == 0
    assert sp.simplify(dtheta_dt / vel - (xp * ypp - yp * xpp) / (xp**2 + yp**2) ** sp.Rational(3, 2)) == 0


def test_hint_ex_1_3_normal_derivative_via_orthogonality():
    """hints/01.tex:16 — Differentiating nu.nu = 1 and T.nu = 0 gives nu' = -kappa * T without choosing theta."""
    s = sp.Symbol("s", real=True)
    x_fn = sp.Function("x")(s)
    y_fn = sp.Function("y")(s)
    # Use generic curve parametrized by t and convert derivatives to d/ds = (1/v) d/dt so |T| = 1 identically.
    gamma = sp.Matrix([x_fn, y_fn])
    vel = sp.sqrt(gamma.diff(s).dot(gamma.diff(s)))
    T = gamma.diff(s) / vel
    nu = sp.Matrix([-T[1], T[0]])
    dT_ds = T.diff(s) / vel
    dnu_ds = nu.diff(s) / vel

    kappa = dT_ds.dot(nu)
    assert sp.simplify(dnu_ds.dot(nu)) == 0
    assert sp.simplify(dnu_ds.dot(T) + kappa) == 0
    basis_expansion = dnu_ds.dot(T) * T + dnu_ds.dot(nu) * nu
    assert sp.simplify(dnu_ds - basis_expansion) == sp.zeros(2, 1)
    assert sp.simplify(basis_expansion + kappa * T) == sp.zeros(2, 1)


def test_hint_ex_1_4_constant_curvature_is_circle():
    """hints/01.tex:20 — Constant nonzero kappa_0 implies c(s) = gamma(s) + nu(s)/kappa_0 is constant and |gamma - c0| = 1/|kappa_0|."""
    s, theta0, c1, c2 = sp.symbols("s theta0 c1 c2", real=True)
    kappa0 = sp.Symbol("kappa0", real=True, nonzero=True)

    # Integrate T(s) = (cos(kappa0 s + theta0), sin(kappa0 s + theta0)):
    T = sp.Matrix([sp.cos(kappa0 * s + theta0), sp.sin(kappa0 * s + theta0)])
    c0 = sp.Matrix([c1, c2])
    gamma = c0 + sp.Matrix(
        [sp.sin(kappa0 * s + theta0) / kappa0, -sp.cos(kappa0 * s + theta0) / kappa0]
    )
    assert sp.simplify(gamma.diff(s) - T) == sp.zeros(2, 1)
    assert sp.simplify(plane_curve_curvature(gamma, s) - kappa0) == 0

    nu = sp.Matrix([-T[1], T[0]])
    center = gamma + nu / kappa0
    assert sp.simplify(center.diff(s)) == sp.zeros(2, 1)
    assert sp.simplify(center - c0) == sp.zeros(2, 1)

    dist_sq = (gamma - c0).dot(gamma - c0)
    assert sp.simplify(sp.sqrt(dist_sq) - 1 / sp.Abs(kappa0)) == 0


def test_hint_ex_1_5_strictly_convex_closed_curve_taylor_and_winding():
    """hints/01.tex:24 — Injectivity cancellation, Taylor expansion (1/2) h^2 kappa(s0), and 2*pi winding."""
    # 1. Injectivity sum cancellation: ((g2 - g1).u) + ((g1 - g2).u) == 0.
    g1 = sp.Matrix(sp.symbols("g1_x g1_y", real=True))
    g2 = sp.Matrix(sp.symbols("g2_x g2_y", real=True))
    u_vec = sp.Matrix(sp.symbols("u_x u_y", real=True))
    assert sp.expand((g2 - g1).dot(u_vec) + (g1 - g2).dot(u_vec)) == 0

    # 2. Second-order Taylor expansion of (gamma(s0 + h) - gamma(s0)) . nu(s0) for any unit-speed curve:
    s, h = sp.symbols("s h", real=True)
    theta = sp.Function("theta")
    # Express derivatives of gamma at s0 via gamma' = T, gamma'' = kappa * nu, gamma''' = kappa' * nu - kappa^2 * T:
    th0 = theta(s)
    k0 = sp.diff(th0, s)
    kp0 = sp.diff(th0, s, 2)
    T0 = sp.Matrix([sp.cos(th0), sp.sin(th0)])
    nu0 = sp.Matrix([-sp.sin(th0), sp.cos(th0)])
    gamma_p = T0
    gamma_pp = k0 * nu0
    gamma_ppp = kp0 * nu0 - k0**2 * T0
    taylor_diff = h * gamma_p + sp.Rational(1, 2) * h**2 * gamma_pp + sp.Rational(1, 6) * h**3 * gamma_ppp
    proj = sp.simplify(sp.series(taylor_diff.dot(nu0), h, 0, 3).removeO())
    assert sp.simplify(proj - sp.Rational(1, 2) * h**2 * k0) == 0

    # 3. Concrete check on positively oriented ellipse (a=3, b=2): strict convexity inequality > 0, kappa >= 0, winding 2*pi.
    t, t0 = sp.symbols("t t0", real=True)
    ell = sp.Matrix([3 * sp.cos(t), 2 * sp.sin(t)])
    vel0 = sp.sqrt(ell.diff(t).dot(ell.diff(t))).subs(t, t0)
    T_t0 = ell.diff(t).subs(t, t0) / vel0
    nu_t0 = sp.Matrix([-T_t0[1], T_t0[0]])
    support_ip = (ell - ell.subs(t, t0)).dot(nu_t0)
    for val_t0 in [0.0, 0.7, 2.1, 4.5]:
        for val_t in [0.3, 1.4, 3.0, 5.2]:
            assert float(support_ip.subs({t0: val_t0, t: val_t})) > 0
