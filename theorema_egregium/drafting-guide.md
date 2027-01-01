# Drafting Guide: *Gaussian Curvature and the Theorema Egregium*

Every agent working on the first draft must follow this guide.
The content source is [outline.md](outline.md); this guide covers conventions, ownership and process.

## 1. Required Reading

Read these before doing anything else:

1. `chalkboard/AGENTS.md` (repo rules)
2. `chalkboard/.agents/skills/latex/SKILL.md` (non-interactive builds)
3. `chalkboard/theorema_egregium/outline.md` (the approved content plan: what each section contains)
4. This guide
5. `chalkboard/styles/chalkboard.sty` and the preamble of `chalkboard/theorema_egregium/theorema_egregium.tex` (available macros and environments)

## 2. Ground Rules

- **Never run `jj` or `git`.** The coordinator handles version control.
- **Edit only the files you own** (see §3). Never edit `chalkboard.sty`, `theorema_egregium.tex`, `references.bib`, `outline.md`, this guide, `verify/geometry.py`, `verify/tests/surfaces.py`, the existing `verify/tests/test_s*.py`, or another writer's files.
- **Need a new macro, citation or cross-section label?** Don't add it yourself. List it under `requests` in your final report, and write around it for now (spell the notation out inline, or leave a `% REQUEST:` comment).
- **No `\newcommand`, `\def` or `\renewcommand` in section or hints files.**
- **Don't delete or clean build directories other than your own** (`build/<pair>`).

## 3. Ownership

| Pair | Writer owns | Verifier owns |
| :-- | :-- | :-- |
| a | `sections/00-introduction.tex`, `sections/01-curves.tex`, `hints/01.tex` | `verify/tests/test_draft_a.py` |
| b | `sections/02-surfaces.tex`, `sections/03-gauss-map.tex`, `hints/02.tex`, `hints/03.tex` | `verify/tests/test_draft_b.py` |
| c | `sections/04-shape-operator.tex`, `sections/05-index-notation.tex`, `hints/04.tex`, `hints/05.tex` | `verify/tests/test_draft_c.py` |
| d | `sections/06-christoffel.tex`, `sections/07-theorema-egregium.tex`, `hints/06.tex`, `hints/07.tex` | `verify/tests/test_draft_d.py` |
| e | `sections/08-examples.tex`, `sections/09-epilogue.tex`, `hints/08.tex`, `hints/09.tex` | `verify/tests/test_draft_e.py` |

All paths are relative to `chalkboard/theorema_egregium/`.
Each section stub already contains its `\section{...}\label{sec:...}` line; keep both unchanged.
Each hints stub already contains its `\subsection{...}` heading; keep it.

## 4. Notation and Sign Conventions (mandatory)

| Object | Write it as | Notes |
| :-- | :-- | :-- |
| Surface patch | `\vx(u,v)`, partials `\vx_u`, `\vx_v`, `\vx_{uv}` | `\vx` is bold x |
| Unit normal | `\vn = \frac{\vx_u \times \vx_v}{\abs{\vx_u \times \vx_v}}` | bold lowercase, so it never clashes with the coefficient $N$ |
| First fundamental form | `\I`, coefficients plain `E, F, G` | |
| Second fundamental form | `\II`, coefficients plain `L, M, N` | $L = \vx_{uu}\cdot\vn$, $M = \vx_{uv}\cdot\vn$, $N = \vx_{vv}\cdot\vn$ |
| Shape operator | `S = -d\vn` | so $S(\vx_u) = -\vn_u$; $L = -\vx_u\cdot\vn_u$, etc. |
| Normal curvature | `\kappa_n(w) = \II(w,w) = \gamma''\cdot\vn` | positive when the surface bends toward $\vn$ |
| Principal curvatures, mean curvature | `\kappa_1, \kappa_2`, `H = \tfrac12(\kappa_1+\kappa_2)` | |
| Gaussian curvature | `K` | |
| Index notation (from §5 on) | `u^1 = u`, `u^2 = v`, `\vx_i`, `g_{ij}`, `g^{ij}`, `h_{ij}`, `\Gamma^k_{ij}`, `\partial_i` | Einstein summation convention |
| Plane curves (§1) | `\gamma(s)`, `T`, `\nu` (T rotated by $+90^\circ$), signed `\kappa` | $T' = \kappa\nu$, $\nu' = -\kappa T$ |

**Sphere orientation.** Parametrize the sphere by (longitude, latitude) $= (u, v)$:
$\vx = r(\cos v\cos u, \cos v\sin u, \sin v)$, so $\vx_u \times \vx_v$ points outward and $\vn = \vx/r$.
Then $\kappa_1 = \kappa_2 = -1/r$ and $H = -1/r$, while $K = 1/r^2$.
Flipping $\vn$ flips $\II$, $S$, $\kappa_i$ and $H$ but never $K$; §4 states this as `rem:orientation`.

**Standard parametrizations** (use exactly these so the verifiers can check them):

| Surface | $\vx(u,v)$ |
| :-- | :-- |
| Sphere | $r(\cos v\cos u,\ \cos v\sin u,\ \sin v)$ |
| Cylinder | $(r\cos u,\ r\sin u,\ v)$ |
| Cone | $(v\cos u,\ v\sin u,\ v)$ |
| Torus | $((R + r\cos v)\cos u,\ (R + r\cos v)\sin u,\ r\sin v)$, $R > r > 0$ |
| Catenoid | $(\cosh v\cos u,\ \cosh v\sin u,\ v)$ |
| Helicoid | $(\sinh v\cos u,\ \sinh v\sin u,\ u)$ |
| Saddle | graph of $z = xy$, parametrized by $(x, y)$ |
| Surface of revolution | $(\rho(v)\cos u,\ \rho(v)\sin u,\ z(v))$ |

**Gauss equation.** State it only in the classical form below (no Riemann tensor):
$$-EK = (\Gamma^2_{12})_u - (\Gamma^2_{11})_v + \Gamma^1_{12}\Gamma^2_{11} + \Gamma^2_{12}\Gamma^2_{12} - \Gamma^2_{11}\Gamma^2_{22} - \Gamma^1_{11}\Gamma^2_{12}.$$

> **Macro clashes to avoid.** `chalkboard.sty` defines `\N` ($\mathbb{N}$), `\E` ($\mathbb{E}$), `\F` ($\mathbb{F}$), `\C`, `\Z`, `\Q`, `\R`.
> Write the fundamental-form coefficients as plain letters `E, F, G, L, M, N`, **never** `\E`, `\F` or `\N`.
> Also available: `\abs`, `\norm`, `\inner` (starred versions auto-size), `\dd`, `\dv`, `\pdv`, `\grad`, `\Span`, `\diag`, `\Tr`.

## 5. Labels

**Registry labels** are the only labels used across sections.
Define the ones assigned to your sections (at the natural place), and reference other sections only through registry labels.
Forward references are fine.

| Section | Labels to define |
| :-- | :-- |
| §0 | `sec:intro` |
| §1 | `sec:curves`, `def:signed-curvature`, `eq:normal-turning` ($\nu' = -\kappa T$), `rem:curves-extrinsic` |
| §2 | `sec:surfaces`, `def:regular-patch`, `def:first-fundamental-form`, `def:isometry`, `prop:isometry-efg`, `def:intrinsic`, `eq:catenoid-helicoid-metric` |
| §3 | `sec:gauss-map`, `def:gauss-map`, `def:gaussian-curvature`, `prop:gauss-map-area` |
| §4 | `sec:shape-operator`, `def:shape-operator`, `lem:self-adjoint`, `def:second-fundamental-form`, `prop:weingarten-matrix`, `eq:K-LMN`, `thm:meusnier`, `def:principal-curvatures`, `thm:euler`, `def:mean-curvature`, `rem:orientation`, `eq:torus-K` |
| §5 | `sec:index-notation`, `tab:dictionary`, `eq:K-det-h` |
| §6 | `sec:christoffel`, `eq:gauss-formulas`, `eq:weingarten-equations`, `lem:christoffel`, `eq:christoffel-orthogonal` |
| §7 | `sec:egregium`, `eq:gauss-equation`, `thm:egregium`, `rem:codazzi`, `cor:orthogonal` |
| §8 | `sec:examples-intrinsic` |
| §9 | `sec:epilogue`, `cor:no-flat-map`, `eq:mercator-metric` |
| App. | `sec:hints` (already defined in the main file) |

`rem:` labels need a `remark` environment, which `cleveref` names "Remark".

**Local labels** (used only inside your own sections) must carry your section number to avoid collisions:
`<type>:s<N>-<slug>`, for example `eq:s4-normal-section` or `fig:s3-saddle-gauss-map`.

Reference with `\cref{...}` / `\Cref{...}` (sentence start); never hard-code numbers.

## 6. Environments

- Results: `theorem`, `lemma`, `proposition`, `corollary`, `definition`, `example`, `remark`, `proof` (from `chalkboard.sty`).
- **Exercises:** `\begin{exercise}\label{ex:s<N>-<slug>} ... \end{exercise}`, grouped in a `\subsection*{Exercises}` at the end of each section.
  They are numbered within each section (Exercise 4.1, 4.2, …).
- **Hints:** in `hints/<NN>.tex`, one paragraph per exercise, in order:
  `\paragraph{\Cref{ex:s4-slug}.} Hint or answer text.`
  Every exercise needs exactly one hint paragraph. Give final answers where there is one, and an outline of the argument for proofs.
- **Figures:** one placeholder per item in the outline's **Figures** lists, placed near where the text first needs it:
  `\figureplaceholder{fig:s<N>-<slug>}{Caption sentence.}{What the figure should show: objects, viewpoint, labels, colors, and which tool (pgfplots, TikZ, tikz-3dplot).}`
  Refer to it in the text with `\cref{fig:...}`.
- **History remarks:** `\begin{remark}[Historical note] ... \end{remark}`, with citations.

## 7. Citations

Use `\textcite{key}` or `\parencite{key}` with these keys from `references.bib`:
`docarmo2016`, `pressley2010`, `oneill2006`, `needham2021`, `struik1961`, `spivak1999v2`, `gauss1828`, `gauss1902translation`, `euler1767`, `meusnier1785`, `riemann1868`, `miller1972`.
Historical facts must match the outline exactly (dates, attributions, the Hanover legend caveat, the quotations).
Don't add facts that aren't in the outline without flagging them in your report.

## 8. Prose Style

- **Semantic line breaks:** one sentence or clause per line in the source.
- **Tone:** conversational lecture notes for a reader who knows vector calculus and basic linear algebra. Motivate before defining, and say *why* a computation is done before doing it.
- **Hooks:** the map-making question, the 2D inhabitant, and paper/pizza recur where the outline places them.
- **Rigor:** smooth regular local patches, everything local, no manifolds. State hypotheses. Give complete proofs of every numbered result unless the outline says to sketch it.
- **Length targets (pages):** §0 1.5 · §1 2.5 · §2 3 · §3 3 · §4 4 · §5 1.5 · §6 3 · §7 3 · §8 2.5 · §9 2 · hints 2–3 total.
- **Seams:** you can't see the other writers' drafts. Open each section with one or two sentences connecting to the previous section's topic as described in the outline, and close with a short pointer to the next.

## 9. Building and Checking

Run all commands from `chalkboard/` (the repository root), so `.latexmkrc` applies.

**Isolated build of your own parts** (each pair uses its own output folder):

```bash
cd /home/hoisinberg/workspace/chalkboard
latexmk -cd -auxdir=build/<pair> -outdir=build/<pair> -usepretex='\def\onlysections{<section files>,hints-<NN>,...}' theorema_egregium/theorema_egregium.tex
```

For example, pair b uses `-auxdir=build/b -outdir=build/b` and `\def\onlysections{02-surfaces,03-gauss-map,hints-02,hints-03}`.
The PDF and log land in `theorema_egregium/build/<pair>/`.

Check the log:

```bash
grep -nE "^!|Error|Undefined control|Citation .* undefined|Reference .* undefined|Overfull" theorema_egregium/build/<pair>/theorema_egregium.log
```

Undefined references to **registry labels owned by other pairs** are expected in isolated builds; everything else must be clean.

**Lint:** `chktex -q theorema_egregium/sections/<file>.tex` (fix real problems; ignore false positives on math such as `\vx_u`).

**Math checks** (verifiers; writers rerun them after revising):

```bash
cd /home/hoisinberg/workspace/chalkboard/theorema_egregium/verify
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_draft_<pair>.py
```

Reuse the helpers in `verify/geometry.py` (fundamental forms, Christoffel symbols, extrinsic, classical and orthogonal curvature formulas, `numerically_zero`) and `verify/tests/surfaces.py` (the standard parametrizations above).
Use symbolic checks where `sp.simplify` succeeds, and `numerically_zero` at random points where it doesn't (for example, `Abs(cos v)` artifacts).
