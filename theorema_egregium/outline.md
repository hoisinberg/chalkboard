# Gaussian Curvature and the Theorema Egregium — Outline

Lecture notes, 20+ pages, written as connected prose for readers who know vector calculus and basic linear algebra.
The notes start from the Gauss map to motivate Gaussian curvature, then prove the Theorema Egregium with Christoffel symbols.

## Design Decisions

| Topic | Decision |
| :-- | :-- |
| Audience | Vector calculus plus basic linear algebra (2×2 symmetric matrices, eigenvalues). Curvature of curves is built from scratch. |
| Setting | Smooth regular local patches $\mathbf{x}\colon U \to \mathbb{R}^3$. No manifolds; every result is local. |
| Isometry | A map that preserves the lengths of curves. This is shown to be equivalent to matching $E, F, G$. |
| Motivation | Gauss map first: $K$ is the signed area ratio on the unit sphere. Principal curvatures come afterwards. |
| Proof | Christoffel symbols: expand $\mathbf{x}_{ij}$ in the frame $(\mathbf{x}_1, \mathbf{x}_2, \mathbf{n})$ and set $\mathbf{x}_{112} = \mathbf{x}_{121}$. |
| Notation | Classical ($E, F, G$; $L, M, N$; $\mathbf{x}_u, \mathbf{x}_v$), then a bridge section to index notation ($g_{ij}$, $h_{ij}$, $\Gamma^k_{ij}$, summation convention). |
| Hooks | Map-making (with Gauss's survey of Hanover), a 2D inhabitant who can only measure on the surface, paper and pizza. |
| Exercises | At the end of each section; hints and answers in an appendix. |
| History | Short remarks where they fit. |
| Figures | Placeholders during initial drafting; the real figures (pgfplots 3D plots, TikZ / tikz-3dplot diagrams) are generated later. The **Figures** lists in each section below describe what each placeholder should become. |
| References | biblatex + biber with a `.bib` file. |

### Notation Conventions

- Surface patch $\mathbf{x}(u,v)$; partial derivatives $\mathbf{x}_u, \mathbf{x}_v, \mathbf{x}_{uv}, \dots$
- Unit normal $\mathbf{n} = \dfrac{\mathbf{x}_u \times \mathbf{x}_v}{\lvert \mathbf{x}_u \times \mathbf{x}_v \rvert}$.
  It is written as bold lowercase $\mathbf{n}$ so it doesn't clash with the second fundamental form coefficient $N$.
- First fundamental form: $E = \mathbf{x}_u\cdot\mathbf{x}_u$, $F = \mathbf{x}_u\cdot\mathbf{x}_v$, $G = \mathbf{x}_v\cdot\mathbf{x}_v$.
- Second fundamental form: $L = \mathbf{x}_{uu}\cdot\mathbf{n}$, $M = \mathbf{x}_{uv}\cdot\mathbf{n}$, $N = \mathbf{x}_{vv}\cdot\mathbf{n}$.
- Shape operator $S = -d\mathbf{n}$, so $S(\mathbf{x}_u) = -\mathbf{n}_u$ and $S(\mathbf{x}_v) = -\mathbf{n}_v$.
  Equivalently $L = -\mathbf{x}_u\cdot\mathbf{n}_u$, $M = -\mathbf{x}_u\cdot\mathbf{n}_v = -\mathbf{x}_v\cdot\mathbf{n}_u$, $N = -\mathbf{x}_v\cdot\mathbf{n}_v$.
  In index notation, $h_{ij} = \mathbf{x}_{ij}\cdot\mathbf{n} = -\mathbf{x}_i\cdot\mathbf{n}_j$.
  These match do Carmo, Pressley and O'Neill.
- Normal curvature $\kappa_n(w) = II(w,w) = \gamma''\cdot\mathbf{n}$, so it is positive when the surface bends toward $\mathbf{n}$.
- **Sphere orientation:** parametrize the sphere by (longitude, latitude) $= (u, v)$, so that $\mathbf{x}_u \times \mathbf{x}_v$ points outward and $\mathbf{n} = \mathbf{x}/r$.
  Then the §3 Gauss map of the unit sphere is the identity.
  Under these conventions $\kappa_1 = \kappa_2 = -1/r$ and $H = -1/r$, while $K = 1/r^2$.
- **Orientation remark (state in §4):** flipping $\mathbf{n}$ flips $II$, $S$, $\kappa_1$, $\kappa_2$ and $H$, but never $K$, because $K$ is a product of two curvatures, or equivalently $\det(-S) = \det S$.
- **Gauss equation:** stated only in the classical form $-EK = \dots$ (§7). No Riemann tensor is named.
  The classical form was cross-checked against the index-notation derivation from $\mathbf{x}_{ijk} = \mathbf{x}_{ikj}$, and by hand on the unit sphere and the torus.

---

## §0 Introduction

**Goal:** pose the central question: *can a creature living on a surface detect its curvature?*

- **Map-making hook.** Every flat map of the Earth distorts something. Is that a failure of cartographers, or a theorem?
- **2D inhabitant hook.** An inhabitant can measure lengths, angles and areas, but cannot step off the surface. What can they learn about its shape?
- **Paper and pizza hook.** A sheet of paper rolls into a cylinder without stretching, but it can't be wrapped around a sphere. A floppy pizza slice stops drooping once you fold its crust.
- State the Theorema Egregium informally. Explain why it's surprising: for curves, curvature is never intrinsic (foreshadow §1).
- Roadmap, prerequisites, notation summary.
- *History:* Gauss, *Disquisitiones generales circa superficies curvas*, presented to the Royal Society of Göttingen on 8 October 1827 and published in 1828 (*Commentationes Societatis Regiae Scientiarum Gottingensis Recentiores*, vol. 6). *Egregium* means "remarkable".

**Figures:** a world map in Mercator projection next to a globe (optional, could be schematic); paper rolled into a cylinder.

**Exercises:** none (or one reflective warm-up question).

---

## §1 Curves and Their Gauss Map

**Goal:** define curvature as the rate at which the unit normal turns, so it generalizes directly to surfaces.

1. Plane curves parametrized by arc length $\gamma(s)$; unit tangent $T$; unit normal $\nu$ (obtained by rotating $T$ by $90^\circ$).
2. **Gauss map of a curve:** $s \mapsto \nu(s) \in S^1$.
3. **Signed curvature** $\kappa$: the signed ratio (length on $S^1$) / (length on the curve), in the limit. Equivalently $\kappa = d\theta/ds$ and $\nu' = -\kappa T$.
4. Formulas for general parametrizations: $\kappa = \dfrac{x'y'' - y'x''}{(x'^2+y'^2)^{3/2}}$; for graphs, $\kappa = \dfrac{f''}{(1+f'^2)^{3/2}}$.
5. Examples: a line ($\kappa = 0$), a circle of radius $r$ ($\kappa = 1/r$), a parabola.
6. **Key observation:** curvature of curves is *extrinsic*. Every curve parametrized by arc length looks the same from inside: it is locally isometric to a line. A 1D inhabitant can't detect bending.
7. Space curves in brief: $\kappa = \lvert T' \rvert$ (needed for Meusnier's theorem in §4).
8. Remark: total curvature $\int \kappa\, ds = 2\pi$ for a simple closed convex curve (the Gauss map covers the circle once). This foreshadows Gauss–Bonnet in §9.

**Figures:** a plane curve with unit normals drawn along it, and their images on the unit circle (TikZ).

**Exercises:**
- Curvature of an ellipse and of a cycloid.
- Derive the graph formula and the formula for a general parametrization.
- Show $\nu' = -\kappa T$.
- Show that the only plane curves with constant nonzero curvature are circles.
- Show total curvature is $2\pi$ for a convex closed curve.

---

## §2 Surfaces and Intrinsic Geometry

**Goal:** make precise what the 2D inhabitant can measure, so "intrinsic" has an exact meaning.

1. **Regular patches** $\mathbf{x}\colon U \to \mathbb{R}^3$ with $\mathbf{x}_u \times \mathbf{x}_v \neq 0$.
   Examples: graphs $z = f(x,y)$; the sphere in latitude/longitude; the cylinder; surfaces of revolution; the torus; the helicoid; the catenoid.
2. Tangent plane, unit normal $\mathbf{n}$. Reparametrization flips $\mathbf{n}$ exactly when the Jacobian is negative (orientation).
3. **First fundamental form** $I = E\,du^2 + 2F\,du\,dv + G\,dv^2$:
   - curve length $\int \sqrt{E u'^2 + 2F u'v' + G v'^2}\,dt$;
   - angles between curves;
   - area $\iint \sqrt{EG - F^2}\,du\,dv$, using Lagrange's identity $\lvert \mathbf{x}_u \times \mathbf{x}_v \rvert^2 = EG - F^2$.
4. **Definition (local isometry):** two patches on the same domain $U$ are isometric if corresponding curves always have equal length.
5. **Proposition:** two patches are isometric if and only if $E = \tilde E$, $F = \tilde F$, $G = \tilde G$.
   Proof: differentiate the length at $t = 0$ to get $I(w,w) = \tilde I(w,w)$ for every $w$, then polarize.
6. **Definition (intrinsic):** a quantity is intrinsic if it can be computed from $E, F, G$ and their derivatives. This is what the 2D inhabitant can measure.
7. Examples of isometric pairs:
   - plane and cylinder: both have $E = G = 1$, $F = 0$ (unroll the paper);
   - the cone and the plane;
   - **catenoid and helicoid**: both have metric $\cosh^2 v\,(du^2 + dv^2)$. Introduce the pair here; it pays off in §8.
8. *History:* Gauss was commissioned in 1818 to survey the Kingdom of Hanover. He did most of his own fieldwork in 1821–1825, and invented the heliotrope in 1821 to make long sightlines possible.
   The largest triangle joined the peaks Brocken, Hoher Hagen (also spelled Hohehagen) and Inselsberg.
   **Caveat:** the story that Gauss measured this triangle to test whether physical space is flat comes from Sartorius von Waltershausen's 1856 memoir. Historians regard it as a myth (A. I. Miller, *Isis*, 1972). Present it as a legend, not as fact.

**Figures:**
- A patch $U \to$ surface with coordinate curves, $\mathbf{x}_u$, $\mathbf{x}_v$, the tangent plane and $\mathbf{n}$ (tikz-3dplot).
- A cylinder unrolling onto a plane (TikZ).
- The catenoid and helicoid side by side (pgfplots).

**Exercises:**
- $E, F, G$ for the sphere, the torus, and a general surface of revolution.
- Prove Lagrange's identity.
- Fill in the polarization step of the isometry criterion.
- Show the cone is locally isometric to the plane.
- Verify that the catenoid and helicoid have the same first fundamental form.

---

## §3 The Gauss Map and Gaussian Curvature

**Goal:** Gauss's own definition of $K$, with every step computable using only vector calculus.

1. The **Gauss map** $\mathbf{n}\colon$ surface $\to S^2$. A table compares it with the curve case (length ratio → area ratio).
2. **Definition (Gauss):** $K(p) = \displaystyle\lim_{R \to p} \frac{\text{signed area of } \mathbf{n}(R)}{\text{area of } R}$.
   The sign is $+$ if $\mathbf{n}$ preserves orientation and $-$ if it reverses it.
3. **Lemma:** $\mathbf{n}_u$ and $\mathbf{n}_v$ are tangent (differentiate $\mathbf{n}\cdot\mathbf{n} = 1$). So $\mathbf{n}_u \times \mathbf{n}_v$ is parallel to $\mathbf{n}$.
4. **Proposition:** $\mathbf{n}_u \times \mathbf{n}_v = K\,(\mathbf{x}_u \times \mathbf{x}_v)$, i.e. $K = \dfrac{(\mathbf{n}_u \times \mathbf{n}_v)\cdot\mathbf{n}}{\lvert \mathbf{x}_u \times \mathbf{x}_v \rvert}$.
   Proof: change of variables in the surface area integrals.
5. Examples:
   - **plane:** $\mathbf{n}$ is constant, so $K = 0$;
   - **sphere** of radius $r$: $\mathbf{n} = \mathbf{x}/r$, so $K = 1/r^2$;
   - **cylinder:** the Gauss map's image is a great circle, which has zero area, so $K = 0$ even though the cylinder is visibly curved;
   - **saddle** $z = xy$: the Gauss map reverses orientation, and $K = -1/(1+x^2+y^2)^2$.
6. **Puzzle:** the plane and the cylinder are isometric (§2), and both have $K = 0$. Coincidence? This sets up the rest of the notes.
7. *History:* Article 1 of the *Disquisitiones* opens with the auxiliary unit sphere, whose points represent directions. Quote from the Morehead–Hiltebeitel translation: "Investigations, in which the directions of various straight lines in space are to be considered, attain a high degree of clearness and simplicity if we employ, as an auxiliary, a sphere of unit radius…".
   Gauss called $K$ the *mensura curvaturae* (measure of curvature) and the area of the spherical image of a region its *curvatura integra* (total curvature).
   The device comes from the astronomer's celestial sphere.

**Figures:**
- A region $R$ and its image $\mathbf{n}(R)$ on the unit sphere, for the sphere and for the saddle, showing orientation reversal (tikz-3dplot).
- The Gauss map of the cylinder collapsing onto a great circle.

**Exercises:**
- Derive $K = \dfrac{f_{xx}f_{yy} - f_{xy}^2}{(1+f_x^2+f_y^2)^2}$ for a graph.
- $K$ for an ellipsoid.
- Total curvature of a sphere is $4\pi$ for every radius.
- $K$ for the monkey saddle.
- $K$ for a surface of revolution.

---

## §4 The Shape Operator and Principal Curvatures

**Goal:** connect Gauss's area ratio to how the surface bends in each direction, and set up the puzzle of whether $K$ is intrinsic.

1. The differential $d\mathbf{n}_p$ maps $T_p$ to $T_p$. **Shape operator** $S = -d\mathbf{n}$, with $S(\mathbf{x}_u) = -\mathbf{n}_u$.
2. $S$ is **self-adjoint**: $S(\mathbf{x}_u)\cdot\mathbf{x}_v = \mathbf{n}\cdot\mathbf{x}_{uv} = \mathbf{x}_u\cdot S(\mathbf{x}_v)$.
3. **Second fundamental form** $II(w,w) = S(w)\cdot w$, with coefficients $L, M, N$.
   In the basis $(\mathbf{x}_u, \mathbf{x}_v)$, the matrix of $S$ is $\begin{pmatrix}E&F\\F&G\end{pmatrix}^{-1}\begin{pmatrix}L&M\\M&N\end{pmatrix}$ (Weingarten).
4. $K = \det S = \dfrac{LN - M^2}{EG - F^2}$. This agrees with §3, because $\det(-S) = \det S$ for a $2\times2$ matrix.
5. **Normal curvature:** for a unit tangent $w$, $\kappa_n(w) = \gamma''\cdot\mathbf{n} = II(w,w)$ for any surface curve with $\gamma' = w$. Normal sections.
6. **Meusnier's theorem:** $\kappa\cos\varphi = \kappa_n$. All surface curves with the same tangent have the same normal component of curvature.
7. **Principal curvatures** $\kappa_1, \kappa_2$: the eigenvalues of $S$ (spectral theorem for $2\times2$ symmetric matrices, using an orthonormal basis of $T_p$). They are the maximum and minimum normal curvatures.
8. **Euler's formula:** $\kappa_n(\theta) = \kappa_1\cos^2\theta + \kappa_2\sin^2\theta$.
9. $K = \kappa_1\kappa_2$ and $H = \tfrac12(\kappa_1 + \kappa_2)$. Elliptic, hyperbolic and parabolic points by the sign of $K$.
10. **Orientation remark:** flipping $\mathbf{n}$ flips $\kappa_1$, $\kappa_2$ and $H$ but not $K$. For example, the sphere with outward normal has $\kappa_1 = \kappa_2 = -1/r$.
11. **Mean curvature as a contrast:** the plane and a cylinder of radius $r$ are isometric, yet $H = 0$ versus $H = \pm 1/(2r)$ (the sign depends on orientation), while $K = 0$ for both. So $H$ is not intrinsic. Is $K$?
12. **Torus, computed extrinsically:** $K = \dfrac{\cos v}{r(R + r\cos v)}$. Positive on the outside, negative on the inside, zero on the top and bottom circles.
13. *History:*
    - Euler, *Recherches sur la courbure des surfaces* (E333): read to the Berlin Academy on 8 September 1763 and published in 1767 (*Mémoires de l'académie des sciences de Berlin* 16, 119–143). Some secondary sources date it to 1760, so cite the 1767 publication.
    - Meusnier, *Mémoire sur la courbure des surfaces*: presented to the Paris Academy in February 1776 and published in 1785 (*Mémoires … par divers savans* 10, 477–510). The same memoir shows that the catenoid and helicoid are minimal surfaces, which ties forward to §8.

**Figures:**
- Normal sections through a point on a saddle (pgfplots + TikZ).
- The torus colored by the sign of $K$ (pgfplots colormap).

**Exercises:**
- Principal curvatures of the sphere and the cylinder.
- Principal curvatures of a surface of revolution.
- Prove Euler's formula.
- Prove Meusnier's theorem.
- Show that $H$ changes under the isometry from plane to cylinder.
- Recompute the torus curvature with the formula from §3.

---

## §5 Bridge to Index Notation

**Goal:** make the Christoffel computation readable.

- Write $u^1 = u$ and $u^2 = v$; $\mathbf{x}_i = \partial\mathbf{x}/\partial u^i$; $\mathbf{x}_{ij} = \mathbf{x}_{ji}$.
- $g_{ij} = \mathbf{x}_i\cdot\mathbf{x}_j$ and $h_{ij} = \mathbf{x}_{ij}\cdot\mathbf{n}$.
- Inverse metric $g^{ij}$, $\det g = EG - F^2$, Kronecker delta, the Einstein summation convention.
- A dictionary table between classical and index notation. $K = \det h / \det g$; $h_i{}^k = g^{kl}h_{li}$.

**Exercises:**
- Write out $g^{ij}$ explicitly.
- Translate the length and area formulas into index notation.
- Verify $K = \det h / \det g$.

---

## §6 Gauss Formulas and Christoffel Symbols

**Goal:** show that the tangential parts of the second derivatives depend only on the metric.

1. The **moving frame** $(\mathbf{x}_1, \mathbf{x}_2, \mathbf{n})$ is a basis of $\mathbb{R}^3$ at each point.
2. **Gauss formulas:** $\mathbf{x}_{ij} = \Gamma^k_{ij}\mathbf{x}_k + h_{ij}\mathbf{n}$. The tangential parts define $\Gamma^k_{ij}$; the normal part is $h_{ij}$.
3. **Weingarten equations:** $\mathbf{n}_i = -h_i{}^k\,\mathbf{x}_k$.
4. **Key Lemma:** $\Gamma^k_{ij} = \tfrac12 g^{kl}\left(\partial_i g_{jl} + \partial_j g_{il} - \partial_l g_{ij}\right)$.
   Proof: the cyclic-permutation trick applied to $\partial_i g_{jl} = \mathbf{x}_{ij}\cdot\mathbf{x}_l + \mathbf{x}_j\cdot\mathbf{x}_{il}$.
   **Consequence: the Christoffel symbols are intrinsic.**
5. All six $\Gamma^k_{ij}$ written out in terms of $E, F, G$, each with denominator $2(EG - F^2)$.
6. The orthogonal case $F = 0$:
   - $\Gamma^1_{11} = E_u/2E$, $\Gamma^2_{11} = -E_v/2G$;
   - $\Gamma^1_{12} = E_v/2E$, $\Gamma^2_{12} = G_u/2G$;
   - $\Gamma^1_{22} = -G_u/2E$, $\Gamma^2_{22} = G_v/2G$.
7. Remark: $\Gamma$ measures the tangential acceleration of the coordinate curves, which is what the inhabitant sees. In polar coordinates on the flat plane, $\Gamma \neq 0$, so $\Gamma$ alone is not curvature.

**Figure:** the moving frame drawn along a coordinate curve (can reuse the §2 diagram).

**Exercises:**
- Derive the general $E, F, G$ formulas.
- $\Gamma$ for polar coordinates in the plane.
- $\Gamma$ for the sphere and for surfaces of revolution.
- Check that the catenoid and helicoid have identical $\Gamma$.

---

## §7 The Theorema Egregium

**Goal:** the main proof.

1. **Compatibility condition:** $\mathbf{x}_{112} = \mathbf{x}_{121}$ (mixed third partials agree).
2. Differentiate the Gauss formulas, substitute the Gauss and Weingarten formulas again, and compare the coefficients of $\mathbf{x}_1$, $\mathbf{x}_2$ and $\mathbf{n}$.
3. The **$\mathbf{x}_2$-component gives the Gauss equation.** In classical form:
   $$-EK = (\Gamma^2_{12})_u - (\Gamma^2_{11})_v + \Gamma^1_{12}\Gamma^2_{11} + \Gamma^2_{12}\Gamma^2_{12} - \Gamma^2_{11}\Gamma^2_{22} - \Gamma^1_{11}\Gamma^2_{12}.$$
   This has been hand-checked on the unit sphere ($K = 1$) and the torus.
4. **Theorem (Theorema Egregium):** $K$ is intrinsic, so it is unchanged by local isometries.
   The right-hand side involves only $\Gamma$, which depends only on $E, F, G$ by §6.
5. Why $H$ is different: the Gauss equation only sees $\det h$, never its trace.
6. **Remark (Codazzi–Mainardi):** the $\mathbf{n}$-components give the Codazzi–Mainardi equations. Mention Bonnet's theorem: $I$ and $II$ satisfying Gauss–Codazzi determine the surface up to a rigid motion.
7. **Corollary (orthogonal coordinates):**
   $$K = -\frac{1}{2\sqrt{EG}}\left[\left(\frac{E_v}{\sqrt{EG}}\right)_v + \left(\frac{G_u}{\sqrt{EG}}\right)_u\right].$$
8. *History:* Gauss's statement in Article 12 of the *Disquisitiones*: "Si superficies curva in quamcumque aliam superficiem explicatur, mensura curvaturae in singulis punctis invariata manet."
   Translation: "If a curved surface is developed upon any other surface whatever, the measure of curvature in each point remains unchanged."
   He labeled it *theorema egregium*, the remarkable theorem.

**Exercises:**
- Carry out the full $\mathbf{x}_{112} = \mathbf{x}_{121}$ computation, including the $\mathbf{x}_1$-component.
- Derive the orthogonal-coordinates corollary.
- When $E = 1$ and $F = 0$, show $K = -(\sqrt G)_{uu}/\sqrt G$.
- Derive the Codazzi–Mainardi equations.

---

## §8 Examples Revisited Intrinsically

**Goal:** compute $K$ from the metric alone and check it against the extrinsic answers.

1. **Sphere** in latitude/longitude ($E = r^2\cos^2\varphi$, $F = 0$, $G = r^2$): $K = 1/r^2$, matching §3.
2. **Torus** ($E = (R + r\cos v)^2$, $F = 0$, $G = r^2$): $K = \dfrac{\cos v}{r(R + r\cos v)}$, matching §4.
3. **Plane, cylinder and cone:** all have $K = 0$, as the theorem requires.
4. **Catenoid and helicoid:** they share the metric $\cosh^2 v\,(du^2 + dv^2)$, so $K = -1/\cosh^4 v$ for both, even though one is a surface of revolution and the other is ruled. Their Gauss maps differ, but the signed area ratios agree. Show the continuous isometric deformation between them.
5. **Pizza payoff:** the slice starts flat, so $K = 0$. Bending the crust makes one principal curvature nonzero, so the other must be zero, and the slice can't droop.

**Figures:**
- Catenoid → helicoid deformation in 3–5 frames (pgfplots).
- A pizza slice with the crust bent (TikZ, schematic).

**Exercises:**
- Intrinsic $K$ for the saddle $z = xy$.
- $K$ for a general surface of revolution from its metric.
- A metric with no surface behind it: show that $(dx^2 + dy^2)/y^2$ on the upper half-plane has $K = -1$ (optional challenge).

---

## §9 Epilogue

1. **Map-making payoff:**
   - **Corollary:** no region of a sphere is isometric to a region of the plane ($1/r^2 \neq 0$).
   - What maps give up instead: Mercator is conformal (metric $\operatorname{sech}^2 y\,(dx^2 + dy^2)$); Lambert's cylindrical projection preserves area; the gnomonic projection sends great circles to straight lines. No map does all of these.
2. **Gauss–Bonnet teaser:** for a geodesic triangle, the angle sum is $\pi + \iint K\,dA$.
   Example: the octant triangle on the unit sphere has three right angles, and $3\pi/2 = \pi + \tfrac{4\pi}{8}$.
   The 2D inhabitant can detect curvature by measuring triangles. This ties back to Gauss's Hanover triangle; repeat the caveat that the "test of space" story is a legend.
3. **Further reading:**
   - geodesics;
   - Riemann's Habilitation lecture *Über die Hypothesen, welche der Geometrie zu Grunde liegen*, delivered in Göttingen on 10 June 1854 (Gauss chose the topic) and published in 1868;
   - Riemannian geometry;
   - general relativity, where curvature is intrinsic and no ambient space is needed.

**Figures:**
- Mercator and equal-area grids side by side (pgfplots, 2D).
- A geodesic octant triangle on a sphere (tikz-3dplot).

**Exercises:**
- Derive the Mercator metric.
- Show that no map of a spherical region is both conformal and area-preserving.
- Check the angle-excess formula for a spherical lune.

---

## Appendix A: Hints and Answers

Hints or answers for the exercises in §1–§9, grouped by section.

## Bibliography (biblatex, `references.bib`)

Textbooks:
- M. P. do Carmo, *Differential Geometry of Curves and Surfaces*, 2nd ed., Dover, 2016.
- A. Pressley, *Elementary Differential Geometry*, 2nd ed., Springer, 2010.
- B. O'Neill, *Elementary Differential Geometry*, rev. 2nd ed., Academic Press, 2006.
- T. Needham, *Visual Differential Geometry and Forms*, Princeton University Press, 2021.
- D. J. Struik, *Lectures on Classical Differential Geometry*, 2nd ed., Addison-Wesley, 1961 (Dover reprint, 1988).
- M. Spivak, *A Comprehensive Introduction to Differential Geometry*, Vol. 2, 3rd ed., Publish or Perish, 1999 (includes a translation of Gauss's paper and commentary).

Primary sources and history:
- C. F. Gauss, *Disquisitiones generales circa superficies curvas*, *Comment. Soc. Reg. Sci. Gotting. Recent.* 6 (1828). English: *General Investigations of Curved Surfaces*, trans. J. C. Morehead and A. M. Hiltebeitel, Princeton, 1902 (public domain; on Project Gutenberg).
- L. Euler, "Recherches sur la courbure des surfaces" (E333), *Mém. Acad. Sci. Berlin* 16 (1767), 119–143.
- J. B. M. Meusnier, "Mémoire sur la courbure des surfaces", *Mém. math. phys. prés. Acad. Roy. Sci. div. savans* 10 (1785), 477–510.
- B. Riemann, "Über die Hypothesen, welche der Geometrie zu Grunde liegen", *Abh. Königl. Ges. Wiss. Göttingen* 13 (1868).
- A. I. Miller, "The Myth of Gauss' Experiment on the Euclidean Nature of Physical Space", *Isis* 63 (1972).

---

## Planned File Layout

```text
theorema_egregium/
├── outline.md                 # this file
├── theorema_egregium.tex      # article class; \usepackage{chalkboard}; \input's sections
├── references.bib
├── sections/
│   ├── 00-introduction.tex
│   ├── 01-curves.tex
│   ├── 02-surfaces.tex
│   ├── 03-gauss-map.tex
│   ├── 04-shape-operator.tex
│   ├── 05-index-notation.tex
│   ├── 06-christoffel.tex
│   ├── 07-theorema-egregium.tex
│   ├── 08-examples.tex
│   ├── 09-epilogue.tex
│   └── appendix-hints.tex
├── figures/                   # added later, when real figures replace the placeholders
└── verify/                    # SymPy/NumPy checks of every formula (uv project)
    ├── pyproject.toml, uv.lock
    ├── geometry.py            # fundamental forms, Christoffel symbols, curvature formulas
    └── tests/                 # one pytest file per group of sections
```

Run the checks from `theorema_egregium/verify/` with `uv run pytest`.

### Figure Placeholders

During initial drafting, each figure is a `figure` environment containing a framed placeholder box that describes the intended figure, plus a real `\caption` and `\label`.
This keeps `\cref{fig:...}` references working, so each placeholder can later be swapped for the real figure without touching the surrounding text.
The placeholder macro is defined once in `theorema_egregium.tex`, not in `chalkboard.sty`.

## Resolved Before Drafting

- [x] Sign conventions fixed: see **Notation Conventions** above ($S = -d\mathbf{n}$, $h_{ij} = \mathbf{x}_{ij}\cdot\mathbf{n}$, outward normal on the sphere, Gauss equation in classical form only).
- [x] Historical dates and quotations checked against secondary sources (the history remarks in §0, §2, §3, §4, §7 and §9). Corrections made:
  - Euler's memoir is cited by its 1767 publication; it was read in 1763, and the often-quoted 1760 date is uncertain.
  - The Hanover triangle is presented as a legend.
  - Hohenhagen is spelled Hoher Hagen.

## Deferred Until Figure Generation

- [ ] pgfplots 3D figures may compile slowly. Consider TikZ externalization or caching the figures as PDFs.
