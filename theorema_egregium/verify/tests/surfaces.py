"""Example surfaces from the outline, in the parametrizations the notes will use."""

import sympy as sp

u, v = sp.symbols("u v", real=True)
x, y = sp.symbols("x y", real=True)
r, R = sp.symbols("r R", positive=True)


def sphere(radius=r):
    """(u, v) = (longitude, latitude); x_u x x_v points outward for |v| < pi/2."""
    return sp.Matrix(
        [radius * sp.cos(v) * sp.cos(u), radius * sp.cos(v) * sp.sin(u), radius * sp.sin(v)]
    )


def cylinder(radius=r):
    return sp.Matrix([radius * sp.cos(u), radius * sp.sin(u), v])


def cone():
    return sp.Matrix([v * sp.cos(u), v * sp.sin(u), v])


def torus():
    return sp.Matrix([(R + r * sp.cos(v)) * sp.cos(u), (R + r * sp.cos(v)) * sp.sin(u), r * sp.sin(v)])


def catenoid():
    return sp.Matrix([sp.cosh(v) * sp.cos(u), sp.cosh(v) * sp.sin(u), v])


def helicoid():
    return sp.Matrix([sp.sinh(v) * sp.cos(u), sp.sinh(v) * sp.sin(u), u])


def graph(f):
    """Graph z = f(x, y), parametrized by (x, y)."""
    return sp.Matrix([x, y, f])


f_generic = sp.Function("f")(x, y)
saddle = graph(x * y)
# A concrete non-orthogonal test surface (F != 0) for numerical checks.
wavy = graph(sp.sin(x) * sp.cos(y) + x**3 * y / 3)
