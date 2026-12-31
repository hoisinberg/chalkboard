"""Independent verification of computational claims in pair b (§2–§3 and hints/02–03)."""

import mpmath as mp
import sympy as sp

from geometry import (
    first_fundamental_form,
    gaussian_curvature_classical_gauss_equation,
    gaussian_curvature_extrinsic,
    is_zero,
    metric_matrix,
    numerically_zero,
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


def gauss_map_curvature(X, a, b):
    """Gaussian curvature from §3 Proposition (prop:gauss-map-area):
    K = ((n_a x n_b) . n) / |x_a x x_b|.
    """
    n = unit_normal(X, a, b)
    c = X.diff(a).cross(X.diff(b))
    return n.diff(a).cross(n.diff(b)).dot(n) / sp.sqrt(c.dot(c))


# ---------------------------------------------------------------------------
# §2 Surfaces and Intrinsic Geometry (sections/02-surfaces.tex)
# ---------------------------------------------------------------------------


def test_s2_coordinate_curve_velocities_and_figure_mapping():
    """sections/02-surfaces.tex:11 — Fixing v=v0 (constant-v) gives velocity x_u; fixing u=u0 (constant-u) gives x_v.

    Also checks the coordinate-line mapping relevant to sections/02-surfaces.tex:50 (fig:s2-patch-tangent):
    a constant-v line maps to a u-coordinate curve with tangent x_u, whereas a constant-u line maps to a
    v-coordinate curve with tangent x_v.
    """
    u0, v0 = sp.symbols("u0 v0", real=True)
    X_gen = sp.Matrix(
        [
            sp.Function("x1")(u, v),
            sp.Function("x2")(u, v),
            sp.Function("x3")(u, v),
        ]
    )
    const_v_curve = X_gen.subs(v, v0)  # u varies, v = v0 fixed
    const_u_curve = X_gen.subs(u, u0)  # v varies, u = u0 fixed

    assert const_v_curve.diff(u).subs(u, u0) == X_gen.diff(u).subs({u: u0, v: v0})
    assert const_u_curve.diff(v).subs(v, v0) == X_gen.diff(v).subs({u: u0, v: v0})


def test_s2_regular_patch_cross_product_and_jacobian_minors():
    """sections/02-surfaces.tex:16 — x_u x x_v != 0 iff x_u, x_v are linearly independent (2x2 minors of Dx)."""
    X_gen = sp.Matrix(
        [
            sp.Function("x1")(u, v),
            sp.Function("x2")(u, v),
            sp.Function("x3")(u, v),
        ]
    )
    J32 = X_gen.jacobian([u, v])
    cross = X_gen.diff(u).cross(X_gen.diff(v))
    minors = sp.Matrix(
        [
            J32[[1, 2], :].det(),
            -J32[[0, 2], :].det(),
            J32[[0, 1], :].det(),
        ]
    )
    assert sp.simplify(cross - minors) == sp.zeros(3, 1)


def test_s2_example_graph_cross_product():
    """sections/02-surfaces.tex:25 — Graph x(x,y) = (x, y, f(x,y)) has x_x x x_y = (-f_x, -f_y, 1) != 0."""
    X = graph(f_generic)
    cross = X.diff(x).cross(X.diff(y))
    expected = sp.Matrix([-f_generic.diff(x), -f_generic.diff(y), 1])
    assert sp.simplify(cross - expected) == sp.zeros(3, 1)
    assert sp.simplify(cross[2]) == 1

    # Line 26 special cases: f = 0 (xy-plane) and f = x*y (saddle).
    assert graph(sp.Integer(0)) == sp.Matrix([x, y, 0])
    assert saddle == sp.Matrix([x, y, x * y])


def test_s2_example_sphere_cross_product_and_length():
    """sections/02-surfaces.tex:30 — Sphere patch satisfies x_u x x_v = r cos(v) x(u,v) with length r^2 cos(v) > 0."""
    X = sphere(r)
    assert sp.simplify(X.dot(X) - r**2) == 0

    cross = X.diff(u).cross(X.diff(v))
    assert sp.simplify(cross - r * sp.cos(v) * X) == sp.zeros(3, 1)

    length_sq = sp.simplify(cross.dot(cross))
    assert sp.simplify(length_sq - r**4 * sp.cos(v) ** 2) == 0
    # On (-pi/2, pi/2), cos(v) > 0 so |x_u x x_v| = r^2 cos(v).
    assert numerically_zero(
        (sp.sqrt(cross.dot(cross)) - r**2 * sp.cos(v)).subs(r, 3),
        [u, v],
        [(-3.0, 3.0), (-1.5, 1.5)],
    )


def test_s2_example_cylinder_cross_product():
    """sections/02-surfaces.tex:33 — Cylinder x(u,v) = (r cos u, r sin u, v) has x_u x x_v = (r cos u, r sin u, 0)."""
    X = cylinder(r)
    assert sp.simplify(X[0] ** 2 + X[1] ** 2 - r**2) == 0
    cross = X.diff(u).cross(X.diff(v))
    expected = sp.Matrix([r * sp.cos(u), r * sp.sin(u), 0])
    assert sp.simplify(cross - expected) == sp.zeros(3, 1)
    assert sp.simplify(sp.sqrt(cross.dot(cross)) - r) == 0


def test_s2_example_surface_of_revolution_cross_product():
    """sections/02-surfaces.tex:35 — Surface of revolution has x_u x x_v = rho (z' cos u, z' sin u, -rho')."""
    rho = sp.Function("rho")(v)
    z_fn = sp.Function("z")(v)
    X = sp.Matrix([rho * sp.cos(u), rho * sp.sin(u), z_fn])
    cross = X.diff(u).cross(X.diff(v))
    expected = rho * sp.Matrix([z_fn.diff(v) * sp.cos(u), z_fn.diff(v) * sp.sin(u), -rho.diff(v)])
    assert sp.simplify(cross - expected) == sp.zeros(3, 1)
    assert sp.simplify(cross.dot(cross) - rho**2 * (rho.diff(v) ** 2 + z_fn.diff(v) ** 2)) == 0


def test_s2_example_torus_cone_catenoid_as_surfaces_of_revolution():
    """sections/02-surfaces.tex:36 — Torus, cone (v > 0), and catenoid are regular surfaces of revolution."""
    rho = sp.Function("rho")(v)
    z_fn = sp.Function("z")(v)
    X_rev = sp.Matrix([rho * sp.cos(u), rho * sp.sin(u), z_fn])

    # Torus: rho(v) = R + r cos v, z(v) = r sin v, R > r > 0.
    X_tor = X_rev.subs({rho: R + r * sp.cos(v), z_fn: r * sp.sin(v)})
    assert sp.simplify(X_tor - torus()) == sp.zeros(3, 1)
    c_tor = torus().diff(u).cross(torus().diff(v))
    assert sp.simplify(c_tor.dot(c_tor) - r**2 * (R + r * sp.cos(v)) ** 2) == 0

    # Cone: rho(v) = v, z(v) = v for v > 0.
    X_cone = X_rev.subs({rho: v, z_fn: v})
    assert sp.simplify(X_cone - cone()) == sp.zeros(3, 1)
    c_cone = cone().diff(u).cross(cone().diff(v))
    assert sp.simplify(c_cone.dot(c_cone) - 2 * v**2) == 0

    # Catenoid: rho(v) = cosh v, z(v) = v.
    X_cat = X_rev.subs({rho: sp.cosh(v), z_fn: v})
    assert sp.simplify(X_cat - catenoid()) == sp.zeros(3, 1)
    c_cat = catenoid().diff(u).cross(catenoid().diff(v))
    assert sp.simplify(c_cat.dot(c_cat) - sp.cosh(v) ** 4) == 0


def test_s2_example_helicoid_cross_product_norm():
    """sections/02-surfaces.tex:37 — Helicoid x(u,v) = (sinh v cos u, sinh v sin u, u) has |x_u x x_v| = cosh^2(v) >= 1."""
    X = helicoid()
    cross = X.diff(u).cross(X.diff(v))
    assert sp.simplify(cross.dot(cross) - sp.cosh(v) ** 4) == 0
    assert sp.simplify(sp.sqrt(cross.dot(cross)) - sp.cosh(v) ** 2) == 0


def test_s2_surface_curve_chain_rule_and_tangent_span():
    """sections/02-surfaces.tex:41 — gamma(t) = x(u(t), v(t)) has gamma' = u' x_u + v' x_v; linear curve hits a x_u + b x_v."""
    t, u0, v0, a, b = sp.symbols("t u0 v0 a b", real=True)
    ut = sp.Function("u_c")(t)
    vt = sp.Function("v_c")(t)
    X_gen = sp.Matrix([sp.Function("x1")(u, v), sp.Function("x2")(u, v), sp.Function("x3")(u, v)])

    gamma = X_gen.subs({u: ut, v: vt})
    expected = ut.diff(t) * X_gen.diff(u).subs({u: ut, v: vt}) + vt.diff(t) * X_gen.diff(v).subs({u: ut, v: vt})
    assert sp.simplify(gamma.diff(t) - expected) == sp.zeros(3, 1)

    lin_curve = X_gen.subs({u: u0 + a * t, v: v0 + b * t})
    vel0 = lin_curve.diff(t).subs(t, 0)
    expected0 = a * X_gen.diff(u).subs({u: u0, v: v0}) + b * X_gen.diff(v).subs({u: u0, v: v0})
    assert sp.simplify(vel0 - expected0) == sp.zeros(3, 1)


def test_s2_unit_normal_orthogonality_and_sphere_outward():
    """sections/02-surfaces.tex:45 — Unit normal n has |n|=1, n.x_u=0, n.x_v=0; on sphere (line 48) n = x/r."""
    n_wavy = unit_normal(wavy, x, y)
    assert sp.simplify(n_wavy.dot(n_wavy) - 1) == 0
    assert sp.simplify(n_wavy.dot(wavy.diff(x))) == 0
    assert sp.simplify(n_wavy.dot(wavy.diff(y))) == 0

    X_sph = sphere(r)
    diff = unit_normal(X_sph, u, v) - X_sph / r
    for comp in diff:
        assert numerically_zero(comp.subs(r, 2), [u, v], [(-3.0, 3.0), (-1.5, 1.5)])


def test_s2_reparametrization_jacobian_and_normal_orientation():
    """sections/02-surfaces.tex:52 — Under reparametrization with Jacobian J, x_tu x x_tv = (det J)(x_u x x_v) and n_tilde = sgn(det J) n."""
    tu, tv = sp.symbols("tu tv", real=True)
    u_map = sp.Function("u_map")(tu, tv)
    v_map = sp.Function("v_map")(tu, tv)
    J = sp.Matrix([[u_map.diff(tu), u_map.diff(tv)], [v_map.diff(tu), v_map.diff(tv)]])

    Xu = sp.Matrix(sp.symbols("Xu1:4", real=True))
    Xv = sp.Matrix(sp.symbols("Xv1:4", real=True))
    X_tu = u_map.diff(tu) * Xu + v_map.diff(tu) * Xv
    X_tv = u_map.diff(tv) * Xu + v_map.diff(tv) * Xv

    assert sp.expand(X_tu.cross(X_tv) - J.det() * Xu.cross(Xv)) == sp.zeros(3, 1)

    # Concrete orientation-preserving (det J > 0) and orientation-reversing (det J < 0) reparametrizations on wavy:
    X_pres = wavy.subs({x: 2 * tu + tv, y: tu + tv})  # det J = 1 > 0
    n_orig_at_pres = unit_normal(wavy, x, y).subs({x: 2 * tu + tv, y: tu + tv})
    for comp in unit_normal(X_pres, tu, tv) - n_orig_at_pres:
        assert numerically_zero(comp, [tu, tv], [(-0.8, 0.8), (-0.8, 0.8)])

    X_rev = wavy.subs({x: tv, y: tu})  # det J = -1 < 0
    n_orig_at_rev = unit_normal(wavy, x, y).subs({x: tv, y: tu})
    for comp in unit_normal(X_rev, tu, tv) + n_orig_at_rev:
        assert numerically_zero(comp, [tu, tv], [(-0.8, 0.8), (-0.8, 0.8)])


def test_s2_first_fundamental_form_bilinear_and_quadratic():
    """sections/02-surfaces.tex:63 — I(w1, w2) = w1.w2 = E a1 a2 + F(a1 b2 + b1 a2) + G b1 b2 and I(w,w) = E a^2 + 2 F a b + G b^2."""
    a1, b1, a2, b2, a, b = sp.symbols("a1 b1 a2 b2 a b", real=True)
    E, F, G = first_fundamental_form(wavy, x, y)
    Wx, Wy = wavy.diff(x), wavy.diff(y)
    w1 = a1 * Wx + b1 * Wy
    w2 = a2 * Wx + b2 * Wy
    w = a * Wx + b * Wy

    assert is_zero(w1.dot(w2) - (E * a1 * a2 + F * (a1 * b2 + b1 * a2) + G * b1 * b2))
    assert is_zero(w.dot(w) - (E * a**2 + 2 * F * a * b + G * b**2))


def test_s2_curve_arc_length_from_first_fundamental_form():
    """sections/02-surfaces.tex:75 — |gamma'(t)|^2 = E u'^2 + 2 F u' v' + G v'^2 matches Euclidean curve length."""
    t = sp.Symbol("t", real=True)
    xt = sp.sin(t)
    yt = t**2 / 2
    gamma = wavy.subs({x: xt, y: yt})
    dgamma = gamma.diff(t)

    E, F, G = [q.subs({x: xt, y: yt}) for q in first_fundamental_form(wavy, x, y)]
    xp, yp = xt.diff(t), yt.diff(t)
    metric_speed_sq = E * xp**2 + 2 * F * xp * yp + G * yp**2
    assert numerically_zero(dgamma.dot(dgamma) - metric_speed_sq, [t], [(-1.0, 1.0)])


def test_s2_angles_and_coordinate_grid_orthogonality():
    """sections/02-surfaces.tex:80 — cos(theta) from I agrees with Euclidean dot product; coordinate angle has cos(theta) = F/sqrt(EG)."""
    a1, b1, a2, b2 = sp.symbols("a1 b1 a2 b2", real=True)
    E, F, G = first_fundamental_form(wavy, x, y)
    Wx, Wy = wavy.diff(x), wavy.diff(y)
    w1 = a1 * Wx + b1 * Wy
    w2 = a2 * Wx + b2 * Wy

    cos_metric = (E * a1 * a2 + F * (a1 * b2 + b1 * a2) + G * b1 * b2) / (
        sp.sqrt(E * a1**2 + 2 * F * a1 * b1 + G * b1**2)
        * sp.sqrt(E * a2**2 + 2 * F * a2 * b2 + G * b2**2)
    )
    cos_euclid = w1.dot(w2) / (sp.sqrt(w1.dot(w1)) * sp.sqrt(w2.dot(w2)))
    assert numerically_zero(
        cos_metric - cos_euclid,
        [x, y, a1, b1, a2, b2],
        [(-1.0, 1.0), (-1.0, 1.0), (0.5, 2.0), (-1.5, 1.5), (-1.5, -0.5), (0.5, 2.0)],
    )

    # Coordinate curves: (a1, b1) = (1, 0), (a2, b2) = (0, 1) -> cos(theta) = F / sqrt(E G).
    cos_coord = cos_metric.subs({a1: 1, b1: 0, a2: 0, b2: 1})
    assert sp.simplify(cos_coord - F / (sp.sqrt(E) * sp.sqrt(G))) == 0
    assert numerically_zero(cos_coord - F / sp.sqrt(E * G), [x, y], [(-1.0, 1.0), (-1.0, 1.0)])


def test_s2_area_element_via_lagrange_identity():
    """sections/02-surfaces.tex:84 — |x_u x x_v|^2 = E G - F^2 > 0 so area element is sqrt(EG - F^2)."""
    for X, a, b in [(wavy, x, y), (torus(), u, v), (helicoid(), u, v)]:
        E, F, G = first_fundamental_form(X, a, b)
        c = X.diff(a).cross(X.diff(b))
        assert is_zero(c.dot(c) - (E * G - F**2))


def test_s2_proposition_isometry_efg_proof_recovery():
    """sections/02-surfaces.tex:102 — Equal quadratic forms Ea^2 + 2Fab + Gb^2 = E~a^2 + 2F~ab + G~b^2 at (1,0),(0,1),(1,1) force E=E~,F=F~,G=G~."""
    E, F, G, Et, Ft, Gt, a, b = sp.symbols("E F G Et Ft Gt a b", real=True)
    diff_q = (E * a**2 + 2 * F * a * b + G * b**2) - (Et * a**2 + 2 * Ft * a * b + Gt * b**2)
    eqs = [
        diff_q.subs({a: 1, b: 0}),
        diff_q.subs({a: 0, b: 1}),
        diff_q.subs({a: 1, b: 1}),
    ]
    sol = sp.solve(eqs, [Et, Ft, Gt])
    assert sol == {Et: E, Ft: F, Gt: G}


def test_s2_unit_cylinder_and_plane_strip_isometry():
    """sections/02-surfaces.tex:130 — Unit cylinder (cos u, sin u, v) and flat strip (u, v, 0) both have E = G = 1, F = 0."""
    unit_cyl = cylinder(sp.Integer(1))
    flat_strip = sp.Matrix([u, v, 0])
    assert [sp.simplify(q) for q in first_fundamental_form(unit_cyl, u, v)] == [1, 0, 1]
    assert [sp.simplify(q) for q in first_fundamental_form(flat_strip, u, v)] == [1, 0, 1]

    # Figure 2.2 (line 133): a helix on the cylinder maps to a straight diagonal of identical arc length.
    t, u0, v0, alpha, beta = sp.symbols("t u0 v0 alpha beta", real=True)
    helix_cyl = unit_cyl.subs({u: u0 + alpha * t, v: v0 + beta * t})
    diag_flat = flat_strip.subs({u: u0 + alpha * t, v: v0 + beta * t})
    assert sp.simplify(helix_cyl.diff(t).dot(helix_cyl.diff(t)) - (alpha**2 + beta**2)) == 0
    assert sp.simplify(diag_flat.diff(t).dot(diag_flat.diff(t)) - (alpha**2 + beta**2)) == 0


def test_s2_cone_metric():
    """sections/02-surfaces.tex:131 — Cone x(u,v) = (v cos u, v sin u, v) has E = v^2, F = 0, G = 2."""
    E, F, G = [sp.simplify(q) for q in first_fundamental_form(cone(), u, v)]
    assert (E, F, G) == (v**2, 0, 2)


def test_s2_catenoid_no_lines_helicoid_ruled_and_shared_metric():
    """sections/02-surfaces.tex:137 — Helicoid has straight horizontal rulings, catenoid has none, and (line 140) both have I = cosh^2(v)(du^2 + dv^2)."""
    # Helicoid u = u0 curve is a straight line (zero curvature / parallel velocity and acceleration when reparametrized by s = sinh v).
    s = sp.Symbol("s", real=True)
    ruling = sp.Matrix([s * sp.cos(u), s * sp.sin(u), u])
    assert ruling.diff(s, 2) == sp.zeros(3, 1)
    assert sp.simplify(helicoid() - ruling.subs(s, sp.sinh(v))) == sp.zeros(3, 1)

    # Catenoid satisfies x^2 + y^2 - cosh^2(z) = 0; along any line p + t*d, 4th and 2nd t-derivatives force d = 0.
    X_cat = catenoid()
    assert sp.simplify(X_cat[0] ** 2 + X_cat[1] ** 2 - sp.cosh(X_cat[2]) ** 2) == 0
    t, p1, p2, p3, d1, d2, d3 = sp.symbols("t p1 p2 p3 d1 d2 d3", real=True)
    cat_on_line = (p1 + t * d1) ** 2 + (p2 + t * d2) ** 2 - sp.cosh(p3 + t * d3) ** 2
    d4_at_0 = sp.trigsimp(cat_on_line.diff(t, 4).subs(t, 0))
    assert sp.simplify(d4_at_0 + 8 * d3**4 * sp.cosh(2 * p3)) == 0  # cosh(2*p3) >= 1 => d3 == 0
    d2_d3_zero = sp.simplify(cat_on_line.subs(d3, 0).diff(t, 2))
    assert sp.simplify(d2_d3_zero - 2 * (d1**2 + d2**2)) == 0  # => d1 == d2 == 0

    # Line 140 (eq:catenoid-helicoid-metric): both share E = cosh^2(v), F = 0, G = cosh^2(v).
    cat_efg = [sp.simplify(q) for q in first_fundamental_form(catenoid(), u, v)]
    hel_efg = [sp.simplify(q) for q in first_fundamental_form(helicoid(), u, v)]
    assert cat_efg == hel_efg == [sp.cosh(v) ** 2, 0, sp.cosh(v) ** 2]


# ---------------------------------------------------------------------------
# Hints & Exercises for §2 (hints/02.tex and sections/02-surfaces.tex:157-178)
# ---------------------------------------------------------------------------


def test_hint_02_ex_2_1_efg_sphere_torus_revolution():
    """hints/02.tex:5 — E, F, G for (a) sphere, (b) torus (line 6), and (c) surface of revolution (line 7)."""
    # (a) Sphere
    E_s, F_s, G_s = [sp.simplify(q) for q in first_fundamental_form(sphere(r), u, v)]
    assert (E_s, F_s, G_s) == (r**2 * sp.cos(v) ** 2, 0, r**2)

    # (b) Torus
    E_t, F_t, G_t = [sp.simplify(q) for q in first_fundamental_form(torus(), u, v)]
    assert (sp.expand(E_t - (R + r * sp.cos(v)) ** 2), F_t, G_t) == (0, 0, r**2)

    # (c) Surface of revolution
    rho = sp.Function("rho")(v)
    z_fn = sp.Function("z")(v)
    X_rev = sp.Matrix([rho * sp.cos(u), rho * sp.sin(u), z_fn])
    assert sp.simplify(X_rev.diff(u) - sp.Matrix([-rho * sp.sin(u), rho * sp.cos(u), 0])) == sp.zeros(3, 1)
    assert sp.simplify(
        X_rev.diff(v) - sp.Matrix([rho.diff(v) * sp.cos(u), rho.diff(v) * sp.sin(u), z_fn.diff(v)])
    ) == sp.zeros(3, 1)
    E_r, F_r, G_r = [sp.simplify(q) for q in first_fundamental_form(X_rev, u, v)]
    assert (E_r, F_r, G_r) == (rho**2, 0, rho.diff(v) ** 2 + z_fn.diff(v) ** 2)

    # G = 1 iff profile curve (rho(v), z(v)) has unit speed |profile'|^2 == 1.
    profile = sp.Matrix([rho, z_fn])
    assert sp.simplify(G_r - profile.diff(v).dot(profile.diff(v))) == 0


def test_hint_02_ex_2_2_lagrange_identity_components():
    """hints/02.tex:10 — Component proof of Lagrange's identity by adding and subtracting sum(a_i^2 b_i^2)."""
    a1, a2, a3, b1, b2, b3 = sp.symbols("a1 a2 a3 b1 b2 b3", real=True)
    a_vec = sp.Matrix([a1, a2, a3])
    b_vec = sp.Matrix([b1, b2, b3])
    cross_sq = (a2 * b3 - a3 * b2) ** 2 + (a3 * b1 - a1 * b3) ** 2 + (a1 * b2 - a2 * b1) ** 2
    diag_sum = a1**2 * b1**2 + a2**2 * b2**2 + a3**2 * b3**2

    assert sp.expand(cross_sq - a_vec.cross(b_vec).dot(a_vec.cross(b_vec))) == 0
    rhs = (a1**2 + a2**2 + a3**2) * (b1**2 + b2**2 + b3**2) - (a1 * b1 + a2 * b2 + a3 * b3) ** 2
    assert sp.expand((cross_sq + diag_sum - diag_sum) - rhs) == 0
    assert sp.expand(rhs - (a_vec.dot(a_vec) * b_vec.dot(b_vec) - a_vec.dot(b_vec) ** 2)) == 0


def test_hint_02_ex_2_3_polarization_identity():
    """hints/02.tex:14 — Polarization B(w1, w2) = (1/2)(B(w1+w2, w1+w2) - B(w1, w1) - B(w2, w2))."""
    b11, b12, b22 = sp.symbols("b11 b12 b22", real=True)
    x1, y1, x2, y2 = sp.symbols("x1 y1 x2 y2", real=True)
    B_mat = sp.Matrix([[b11, b12], [b12, b22]])
    w1 = sp.Matrix([x1, y1])
    w2 = sp.Matrix([x2, y2])

    def B(p, q):
        return (p.T * B_mat * q)[0, 0]

    polarized = sp.Rational(1, 2) * (B(w1 + w2, w1 + w2) - B(w1, w1) - B(w2, w2))
    assert sp.expand(polarized - B(w1, w2)) == 0


def test_hint_02_ex_2_4_cone_planar_sector_isometry_and_angle():
    """hints/02.tex:18 — Cone partials, planar polar patch x~(u,v) = (sqrt(2) v cos(u/sqrt(2)), sqrt(2) v sin(u/sqrt(2)), 0), and opening angle sqrt(2)*pi."""
    X_cone = cone()
    assert sp.simplify(X_cone.diff(u) - sp.Matrix([-v * sp.sin(u), v * sp.cos(u), 0])) == sp.zeros(3, 1)
    assert sp.simplify(X_cone.diff(v) - sp.Matrix([sp.cos(u), sp.sin(u), 1])) == sp.zeros(3, 1)
    assert [sp.simplify(q) for q in first_fundamental_form(X_cone, u, v)] == [v**2, 0, 2]

    # General polar planar patch (rho(v) cos theta(u), rho(v) sin theta(u), 0):
    rho_fn = sp.Function("rho")(v)
    th_fn = sp.Function("theta")(u)
    X_pol = sp.Matrix([rho_fn * sp.cos(th_fn), rho_fn * sp.sin(th_fn), 0])
    E_p, F_p, G_p = [sp.simplify(q) for q in first_fundamental_form(X_pol, u, v)]
    assert (E_p, F_p, G_p) == (rho_fn**2 * th_fn.diff(u) ** 2, 0, rho_fn.diff(v) ** 2)

    # Explicit isometric planar sector from hint line 19:
    X_tilde = sp.Matrix(
        [
            sp.sqrt(2) * v * sp.cos(u / sp.sqrt(2)),
            sp.sqrt(2) * v * sp.sin(u / sp.sqrt(2)),
            0,
        ]
    )
    assert [sp.simplify(q) for q in first_fundamental_form(X_tilde, u, v)] == [v**2, 0, 2]

    # Opening angle as u ranges over (0, 2*pi): theta(2*pi) - theta(0) = 2*pi / sqrt(2) = sqrt(2)*pi.
    theta_expr = u / sp.sqrt(2)
    opening_angle = sp.simplify(theta_expr.subs(u, 2 * sp.pi) - theta_expr.subs(u, 0))
    assert sp.simplify(opening_angle - sp.sqrt(2) * sp.pi) == 0


def test_hint_02_ex_2_5_catenoid_and_helicoid_partials_and_efg():
    """hints/02.tex:22 — Partials and E, F, G for catenoid and helicoid (line 23)."""
    X_cat = catenoid()
    assert sp.simplify(
        X_cat.diff(u) - sp.Matrix([-sp.cosh(v) * sp.sin(u), sp.cosh(v) * sp.cos(u), 0])
    ) == sp.zeros(3, 1)
    assert sp.simplify(
        X_cat.diff(v) - sp.Matrix([sp.sinh(v) * sp.cos(u), sp.sinh(v) * sp.sin(u), 1])
    ) == sp.zeros(3, 1)
    assert [sp.simplify(q) for q in first_fundamental_form(X_cat, u, v)] == [
        sp.cosh(v) ** 2,
        0,
        sp.cosh(v) ** 2,
    ]

    X_hel = helicoid()
    assert sp.simplify(
        X_hel.diff(u) - sp.Matrix([-sp.sinh(v) * sp.sin(u), sp.sinh(v) * sp.cos(u), 1])
    ) == sp.zeros(3, 1)
    assert sp.simplify(
        X_hel.diff(v) - sp.Matrix([sp.cosh(v) * sp.cos(u), sp.cosh(v) * sp.sin(u), 0])
    ) == sp.zeros(3, 1)
    assert [sp.simplify(q) for q in first_fundamental_form(X_hel, u, v)] == [
        sp.cosh(v) ** 2,
        0,
        sp.cosh(v) ** 2,
    ]


# ---------------------------------------------------------------------------
# §3 The Gauss Map and Gaussian Curvature (sections/03-gauss-map.tex)
# ---------------------------------------------------------------------------


def test_s3_gauss_map_lands_on_unit_sphere():
    """sections/03-gauss-map.tex:11 — Gauss map n(u,v) lands in S^2 (|n| = 1)."""
    for X, a, b, ranges in [
        (sphere().subs(r, 2), u, v, [(-3.0, 3.0), (-1.4, 1.4)]),
        (torus().subs({r: 1, R: 3}), u, v, [(-3.0, 3.0), (-3.0, 3.0)]),
        (saddle, x, y, [(-2.0, 2.0), (-2.0, 2.0)]),
        (wavy, x, y, [(-1.0, 1.0), (-1.0, 1.0)]),
    ]:
        n = unit_normal(X, a, b)
        assert numerically_zero(n.dot(n) - 1, [a, b], ranges)


def test_s3_loop_orientation_on_sphere_vs_saddle():
    """sections/03-gauss-map.tex:33 — Counterclockwise loop traces n(R) counterclockwise on sphere (+) and clockwise on saddle (line 34, -)."""
    t = sp.Symbol("t", real=True)
    eps = sp.Rational(1, 20)

    # Sphere r=2 around (u0, v0) = (0, 0): n0 = (1, 0, 0), tangent basis e_u = (0, 1, 0), e_v = (0, 0, 1).
    X_sph = sphere(sp.Integer(2))
    n_sph = sp.simplify(unit_normal(X_sph, u, v))
    n_loop_sph = n_sph.subs({u: eps * sp.cos(t), v: eps * sp.sin(t)})
    n0_sph = sp.Matrix([1, 0, 0])
    # Signed angular momentum (n(t) x n'(t)) . n0 > 0 means counterclockwise around n0 on S^2.
    ang_sph = sp.simplify(n_loop_sph.cross(n_loop_sph.diff(t)).dot(n0_sph))
    assert float(ang_sph.subs(t, 0.7)) > 0

    # Saddle z = xy around (0, 0): n0 = (0, 0, 1); loop (eps cos t, eps sin t) is counterclockwise in (x, y).
    n_sad = unit_normal(saddle, x, y)
    n_loop_sad = n_sad.subs({x: eps * sp.cos(t), y: eps * sp.sin(t)})
    n0_sad = sp.Matrix([0, 0, 1])
    ang_sad = sp.simplify(n_loop_sad.cross(n_loop_sad.diff(t)).dot(n0_sad))
    assert float(ang_sad.subs(t, 0.7)) < 0  # negative => clockwise on S^2


def test_s3_lemma_normal_partials_tangent_and_cross_parallel():
    """sections/03-gauss-map.tex:50 — n_u and n_v are orthogonal to n (lie in T_p) and n_u x n_v is parallel to x_u x x_v and n."""
    for X, a, b, ranges in [
        (wavy, x, y, [(-1.0, 1.0), (-1.0, 1.0)]),
        (torus().subs({r: 1, R: 3}), u, v, [(-3.0, 3.0), (-3.0, 3.0)]),
        (helicoid(), u, v, [(-2.0, 2.0), (-1.0, 1.0)]),
    ]:
        n = unit_normal(X, a, b)
        assert numerically_zero(n.diff(a).dot(n), [a, b], ranges)
        assert numerically_zero(n.diff(b).dot(n), [a, b], ranges)
        # Parallelism to n: (n_a x n_b) x n == 0.
        for comp in n.diff(a).cross(n.diff(b)).cross(n):
            assert numerically_zero(comp, [a, b], ranges)

    # Also check algebraic determinant identity in proof (line 56):
    a11, a21, a12, a22 = sp.symbols("a11 a21 a12 a22", real=True)
    Xu = sp.Matrix(sp.symbols("Xu1:4", real=True))
    Xv = sp.Matrix(sp.symbols("Xv1:4", real=True))
    nu_vec = a11 * Xu + a21 * Xv
    nv_vec = a12 * Xu + a22 * Xv
    assert sp.expand(nu_vec.cross(nv_vec) - (a11 * a22 - a21 * a12) * Xu.cross(Xv)) == sp.zeros(3, 1)


def test_s3_proposition_gauss_map_area_formula_and_shrinking_region_limit():
    """sections/03-gauss-map.tex:64 — n_u x n_v = K (x_u x x_v), K = ((n_u x n_v).n)/|x_u x x_v|, and shrinking-region limit (line 42)."""
    cases = [
        (sphere().subs(r, 2), u, v, [(-3.0, 3.0), (-1.4, 1.4)]),
        (torus().subs({r: 1, R: 3}), u, v, [(-3.0, 3.0), (-3.0, 3.0)]),
        (saddle, x, y, [(-2.0, 2.0), (-2.0, 2.0)]),
        (wavy, x, y, [(-1.0, 1.0), (-1.0, 1.0)]),
        (catenoid(), u, v, [(-3.0, 3.0), (-1.0, 1.0)]),
        (helicoid(), u, v, [(-3.0, 3.0), (-1.0, 1.0)]),
    ]
    for X, a, b, ranges in cases:
        n = unit_normal(X, a, b)
        K_gauss = gauss_map_curvature(X, a, b)
        K_ext = gaussian_curvature_extrinsic(X, a, b)
        K_int = gaussian_curvature_classical_gauss_equation(metric_matrix(X, a, b), a, b)

        assert numerically_zero(K_gauss - K_ext, [a, b], ranges, tol=1e-8)
        assert numerically_zero(K_gauss - K_int, [a, b], ranges, tol=1e-8)
        for comp in n.diff(a).cross(n.diff(b)) - K_ext * X.diff(a).cross(X.diff(b)):
            assert numerically_zero(comp, [a, b], ranges, tol=1e-8)

    # Direct numerical check of Definition 3.2 (line 42): ratio (signed area of n(R)) / Area(R) on a tiny square [a0-h, a0+h] x [b0-h, b0+h].
    n_w = unit_normal(wavy, x, y)
    c_w = wavy.diff(x).cross(wavy.diff(y))
    num_fn = sp.lambdify((x, y), n_w.diff(x).cross(n_w.diff(y)).dot(n_w), "mpmath")
    den_fn = sp.lambdify((x, y), sp.sqrt(c_w.dot(c_w)), "mpmath")
    K_fn = sp.lambdify((x, y), gaussian_curvature_extrinsic(wavy, x, y), "mpmath")

    x0, y0, h = 0.3, -0.4, 1e-3
    signed_sph_area = mp.quad(num_fn, [x0 - h, x0 + h], [y0 - h, y0 + h])
    patch_area = mp.quad(den_fn, [x0 - h, x0 + h], [y0 - h, y0 + h])
    assert abs(float(signed_sph_area / patch_area - K_fn(x0, y0))) < 1e-5


def test_s3_reparametrization_invariance_of_K_both_orientations():
    """sections/03-gauss-map.tex:88 — K is invariant under reparametrizations with det J > 0 and det J < 0."""
    tu, tv = sp.symbols("tu tv", real=True)
    # Non-linear orientation-reversing diffeomorphism: x = tv + tu^2/5, y = tu - tv^2/7 (det J = -1 - 4*tu*tv/35 < 0 near origin).
    x_sub = tv + tu**2 / 5
    y_sub = tu - tv**2 / 7
    X_rev = wavy.subs({x: x_sub, y: y_sub})

    K_orig = gauss_map_curvature(wavy, x, y).subs({x: x_sub, y: y_sub})
    K_rev = gauss_map_curvature(X_rev, tu, tv)
    assert numerically_zero(K_rev - K_orig, [tu, tv], [(-0.7, 0.7), (-0.7, 0.7)], tol=1e-8)

    # Non-linear orientation-preserving diffeomorphism: x = tu + tv^2/5, y = tv + tu^2/7 (det J > 0 near origin).
    x_pos = tu + tv**2 / 5
    y_pos = tv + tu**2 / 7
    X_pos = wavy.subs({x: x_pos, y: y_pos})
    K_orig_pos = gauss_map_curvature(wavy, x, y).subs({x: x_pos, y: y_pos})
    K_pos = gauss_map_curvature(X_pos, tu, tv)
    assert numerically_zero(K_pos - K_orig_pos, [tu, tv], [(-0.7, 0.7), (-0.7, 0.7)], tol=1e-8)


def test_s3_unnormalized_normal_formula():
    """sections/03-gauss-map.tex:91 — For n = m/|m| with |m| > 0, (n_u x n_v).n = ((m_u x m_v).m)/|m|^3 and K = ((m_u x m_v).m)/(|m|^3 |x_u x x_v|)."""
    # Test with a nonconstant positive rescaling m(x, y) = exp(x + 2*y) * (wavy_x x wavy_y) so |m| != |x_x x x_y|.
    c = wavy.diff(x).cross(wavy.diff(y))
    m = sp.exp(x + 2 * y) * c
    m_norm = sp.sqrt(m.dot(m))
    c_norm = sp.sqrt(c.dot(c))

    n = unit_normal(wavy, x, y)
    lhs_triple = n.diff(x).cross(n.diff(y)).dot(n)
    rhs_triple = m.diff(x).cross(m.diff(y)).dot(m) / m_norm**3
    assert numerically_zero(lhs_triple - rhs_triple, [x, y], [(-1.0, 1.0), (-1.0, 1.0)], tol=1e-8)

    K_from_m = m.diff(x).cross(m.diff(y)).dot(m) / (m_norm**3 * c_norm)
    K_ext = gaussian_curvature_extrinsic(wavy, x, y)
    assert numerically_zero(K_from_m - K_ext, [x, y], [(-1.0, 1.0), (-1.0, 1.0)], tol=1e-8)


def test_s3_example_plane_sphere_cylinder_saddle():
    """sections/03-gauss-map.tex:102 — Four basic surfaces: plane K=0, sphere K=1/r^2 (line 105), cylinder K=0 (line 107), saddle K=-1/(1+x^2+y^2)^2 (line 110)."""
    # (a) Plane (line 102)
    a, b, c0 = sp.symbols("a b c0", real=True)
    X_plane = graph(a * x + b * y + c0)
    n_plane = unit_normal(X_plane, x, y)
    assert sp.simplify(n_plane.diff(x)) == sp.zeros(3, 1)
    assert sp.simplify(n_plane.diff(y)) == sp.zeros(3, 1)
    assert sp.simplify(gauss_map_curvature(X_plane, x, y)) == 0

    # (b) Sphere of radius r > 0 (lines 103-105)
    X_sph = sphere(r)
    n_sph_expected = X_sph / r
    assert sp.simplify(
        n_sph_expected.diff(u).cross(n_sph_expected.diff(v))
        - (1 / r**2) * X_sph.diff(u).cross(X_sph.diff(v))
    ) == sp.zeros(3, 1)
    assert numerically_zero(
        (gauss_map_curvature(X_sph, u, v) - 1 / r**2).subs(r, 3),
        [u, v],
        [(-3.0, 3.0), (-1.4, 1.4)],
    )

    # (c) Cylinder of radius r > 0 (lines 106-108)
    X_cyl = cylinder(r)
    n_cyl = sp.simplify(unit_normal(X_cyl, u, v))
    assert sp.simplify(n_cyl - sp.Matrix([sp.cos(u), sp.sin(u), 0])) == sp.zeros(3, 1)
    assert sp.simplify(n_cyl.dot(n_cyl) - 1) == 0 and n_cyl[2] == 0  # equator of S^2
    assert sp.simplify(n_cyl.diff(v)) == sp.zeros(3, 1)
    assert sp.simplify(n_cyl.diff(u).cross(n_cyl.diff(v))) == sp.zeros(3, 1)
    assert sp.simplify(gauss_map_curvature(X_cyl, u, v)) == 0

    # (d) Saddle z = xy (lines 109-111): verify every intermediate vector and scalar!
    m_sad = saddle.diff(x).cross(saddle.diff(y))
    assert m_sad == sp.Matrix([-y, -x, 1])
    assert sp.simplify(m_sad.dot(m_sad) - (1 + x**2 + y**2)) == 0
    assert m_sad.diff(x) == sp.Matrix([0, -1, 0])
    assert m_sad.diff(y) == sp.Matrix([-1, 0, 0])
    assert m_sad.diff(x).cross(m_sad.diff(y)) == sp.Matrix([0, 0, -1])
    assert m_sad.diff(x).cross(m_sad.diff(y)).dot(m_sad) == -1

    n_sad = unit_normal(saddle, x, y)
    triple_sad = sp.simplify(n_sad.diff(x).cross(n_sad.diff(y)).dot(n_sad))
    assert sp.simplify(triple_sad + (1 + x**2 + y**2) ** sp.Rational(-3, 2)) == 0
    K_sad = sp.simplify(gauss_map_curvature(saddle, x, y))
    assert sp.simplify(K_sad + 1 / (1 + x**2 + y**2) ** 2) == 0


# ---------------------------------------------------------------------------
# Hints & Exercises for §3 (hints/03.tex and sections/03-gauss-map.tex:131-153)
# ---------------------------------------------------------------------------


def test_hint_03_ex_3_1_graph_curvature():
    """hints/03.tex:5 — Graph curvature derivation and formula K = (f_xx f_yy - f_xy^2) / (1 + f_x^2 + f_y^2)^2 (sections/03-gauss-map.tex:134)."""
    f = f_generic
    X = graph(f)
    m = X.diff(x).cross(X.diff(y))
    assert sp.simplify(m - sp.Matrix([-f.diff(x), -f.diff(y), 1])) == sp.zeros(3, 1)

    hess_det = f.diff(x, 2) * f.diff(y, 2) - f.diff(x, y) ** 2
    assert sp.simplify(m.diff(x).cross(m.diff(y)) - sp.Matrix([0, 0, hess_det])) == sp.zeros(3, 1)
    assert sp.simplify(m.diff(x).cross(m.diff(y)).dot(m) - hess_det) == 0

    expected_K = hess_det / (1 + f.diff(x) ** 2 + f.diff(y) ** 2) ** 2
    assert sp.simplify(gauss_map_curvature(X, x, y) - expected_K) == 0
    assert sp.simplify(gaussian_curvature_extrinsic(X, x, y) - expected_K) == 0


def test_hint_03_ex_3_2_ellipsoid_curvature():
    """hints/03.tex:9 — Ellipsoid x_u x x_v = abc cos(v) m, m_u x m_v = (cos(v)/abc) x, and K = (abc (x^2/a^4 + y^2/b^4 + z^2/c^4))^(-2) (sections/03-gauss-map.tex:140)."""
    a, b, c = sp.symbols("a b c", positive=True)
    X_ell = sp.Matrix([a * sp.cos(v) * sp.cos(u), b * sp.cos(v) * sp.sin(u), c * sp.sin(v)])
    xe, ye, ze = X_ell[0], X_ell[1], X_ell[2]

    # Implicit equation x^2/a^2 + y^2/b^2 + z^2/c^2 == 1.
    assert sp.simplify(xe**2 / a**2 + ye**2 / b**2 + ze**2 / c**2 - 1) == 0

    m = sp.Matrix([xe / a**2, ye / b**2, ze / c**2])
    cross = X_ell.diff(u).cross(X_ell.diff(v))
    assert sp.simplify(cross - a * b * c * sp.cos(v) * m) == sp.zeros(3, 1)

    assert sp.simplify(m.diff(u).cross(m.diff(v)) - (sp.cos(v) / (a * b * c)) * X_ell) == sp.zeros(3, 1)
    assert sp.simplify(X_ell.dot(m) - 1) == 0

    K_formula = (a * b * c * (xe**2 / a**4 + ye**2 / b**4 + ze**2 / c**4)) ** (-2)
    K_hint = 1 / (a**2 * b**2 * c**2 * m.dot(m) ** 2)
    assert is_zero(K_formula - K_hint)

    K_ext = gaussian_curvature_extrinsic(X_ell, u, v)
    assert is_zero(K_ext - K_formula)
    assert numerically_zero(
        (gauss_map_curvature(X_ell, u, v) - K_formula).subs({a: 2, b: 3, c: 5}),
        [u, v],
        [(-3.0, 3.0), (-1.4, 1.4)],
    )

    # Check reduction to 1/r^2 when a = b = c = r.
    assert sp.simplify(K_formula.subs({a: r, b: r, c: r}) - 1 / r**2) == 0


def test_hint_03_ex_3_3_sphere_total_curvature():
    """hints/03.tex:13 — Total curvature integral over S_r^2 equals 4*pi for every r > 0, matching area of S^2 (sections/03-gauss-map.tex:144)."""
    X_sph = sphere(r)
    E_s, F_s, G_s = first_fundamental_form(X_sph, u, v)
    # On (-pi/2, pi/2), cos(v) > 0 so dA = sqrt(EG - F^2) du dv = r^2 cos(v) du dv.
    dA = r**2 * sp.cos(v)
    assert numerically_zero((sp.sqrt(E_s * G_s - F_s**2) - dA).subs(r, 3), [u, v], [(-3.0, 3.0), (-1.4, 1.4)])

    area_sphere = sp.integrate(sp.integrate(dA, (v, -sp.pi / 2, sp.pi / 2)), (u, -sp.pi, sp.pi))
    assert sp.simplify(area_sphere - 4 * sp.pi * r**2) == 0

    K_sph = sp.simplify(gaussian_curvature_extrinsic(X_sph, u, v))
    total_K = sp.integrate(sp.integrate(K_sph * dA, (v, -sp.pi / 2, sp.pi / 2)), (u, -sp.pi, sp.pi))
    assert sp.simplify(total_K - 4 * sp.pi) == 0

    # Via the Gauss map n = x/r onto unit sphere S^2:
    X_unit = X_sph / r
    E_1, F_1, G_1 = first_fundamental_form(X_unit, u, v)
    dA_unit = sp.cos(v)
    assert numerically_zero(sp.sqrt(E_1 * G_1 - F_1**2) - dA_unit, [u, v], [(-3.0, 3.0), (-1.4, 1.4)])
    area_gauss_image = sp.integrate(sp.integrate(dA_unit, (v, -sp.pi / 2, sp.pi / 2)), (u, -sp.pi, sp.pi))
    assert sp.simplify(area_gauss_image - 4 * sp.pi) == 0


def test_hint_03_ex_3_4_monkey_saddle():
    """hints/03.tex:17 — Monkey saddle z = x^3 - 3 x y^2 has K = -36(x^2+y^2)/(1 + 9(x^2+y^2)^2)^2 and n(-x,-y) = n(x,y) (sections/03-gauss-map.tex:148)."""
    f_ms = x**3 - 3 * x * y**2
    X_ms = graph(f_ms)

    assert sp.expand(f_ms.diff(x) ** 2 + f_ms.diff(y) ** 2 - 9 * (x**2 + y**2) ** 2) == 0
    assert sp.expand((f_ms.diff(x, 2) * f_ms.diff(y, 2) - f_ms.diff(x, y) ** 2) + 36 * (x**2 + y**2)) == 0

    expected_K = -36 * (x**2 + y**2) / (1 + 9 * (x**2 + y**2) ** 2) ** 2
    K_ms = gauss_map_curvature(X_ms, x, y)
    assert is_zero(K_ms - expected_K)
    assert is_zero(gaussian_curvature_extrinsic(X_ms, x, y) - expected_K)

    # Sign of K: 0 at (0, 0), strictly negative elsewhere.
    assert expected_K.subs({x: 0, y: 0}) == 0
    for px, py in [(1, 0), (0, -1), (2, -3), (-0.5, 0.25)]:
        assert float(expected_K.subs({x: px, y: py})) < 0

    # Even symmetry of Gauss map: n(-x, -y) == n(x, y), and 2-to-1 wrapping around (0, 0, 1) (hint line 18).
    n_ms = unit_normal(X_ms, x, y)
    assert sp.simplify(n_ms.subs({x: -x, y: -y}) - n_ms) == sp.zeros(3, 1)

    rho_s, th_s = sp.symbols("rho_s th_s", positive=True)
    n_polar = sp.trigsimp(n_ms.subs({x: rho_s * sp.cos(th_s), y: rho_s * sp.sin(th_s)}))
    expected_polar = sp.Matrix(
        [-3 * rho_s**2 * sp.cos(2 * th_s), 3 * rho_s**2 * sp.sin(2 * th_s), 1]
    ) / sp.sqrt(1 + 9 * rho_s**4)
    assert sp.simplify(n_polar - expected_polar) == sp.zeros(3, 1)


def test_hint_03_ex_3_5_surface_of_revolution_curvature():
    """hints/03.tex:21 — Surface of revolution K(v) = z'(rho' z'' - rho'' z') / (rho (rho'^2 + z'^2)^2), and -rho''/rho when rho'^2 + z'^2 = 1 (sections/03-gauss-map.tex:152)."""
    rho = sp.Function("rho")(v)
    z_fn = sp.Function("z")(v)
    X_rev = sp.Matrix([rho * sp.cos(u), rho * sp.sin(u), z_fn])

    rp, rpp = rho.diff(v), rho.diff(v, 2)
    zp, zpp = z_fn.diff(v), z_fn.diff(v, 2)

    m = sp.Matrix([zp * sp.cos(u), zp * sp.sin(u), -rp])
    assert sp.simplify(X_rev.diff(u).cross(X_rev.diff(v)) - rho * m) == sp.zeros(3, 1)
    assert sp.simplify(m.dot(m) - (rp**2 + zp**2)) == 0
    assert sp.simplify(
        m.diff(u).cross(m.diff(v)) - sp.Matrix([-zp * rpp * sp.cos(u), -zp * rpp * sp.sin(u), -zp * zpp])
    ) == sp.zeros(3, 1)
    assert sp.simplify(m.diff(u).cross(m.diff(v)).dot(m) - zp * (rp * zpp - rpp * zp)) == 0

    expected_K = zp * (rp * zpp - rpp * zp) / (rho * (rp**2 + zp**2) ** 2)
    assert is_zero(gaussian_curvature_extrinsic(X_rev, u, v) - expected_K)
    assert is_zero(gaussian_curvature_classical_gauss_equation(metric_matrix(X_rev, u, v), u, v) - expected_K)

    # Also check directly against §3 Gauss-map formula on concrete non-arc-length profile (catenoid) and arc-length profile:
    X_cat_profile = X_rev.subs({rho: sp.cosh(v), z_fn: v})
    assert numerically_zero(
        gauss_map_curvature(X_cat_profile, u, v) - expected_K.subs({rho: sp.cosh(v), z_fn: v}).doit(),
        [u, v],
        [(-3.0, 3.0), (-1.2, 1.2)],
    )

    # Unit-speed case (hint line 22): parameterize rho'(v) = cos(alpha(v)), z'(v) = sin(alpha(v)) so rho'^2 + z'^2 == 1.
    alpha = sp.Function("alpha")(v)
    rp_u = sp.cos(alpha)
    zp_u = sp.sin(alpha)
    rpp_u = rp_u.diff(v)
    zpp_u = zp_u.diff(v)
    assert sp.simplify(rp_u**2 + zp_u**2 - 1) == 0
    assert sp.simplify(rp_u * rpp_u + zp_u * zpp_u) == 0
    num_unit = sp.simplify(zp_u * (rp_u * zpp_u - rpp_u * zp_u))
    assert sp.simplify(num_unit + rpp_u) == 0
    K_unit = sp.simplify((zp_u * (rp_u * zpp_u - rpp_u * zp_u)) / (rho * (rp_u**2 + zp_u**2) ** 2))
    assert sp.simplify(K_unit + rpp_u / rho) == 0
