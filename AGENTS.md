# Chalkboard Repository Rules

## LaTeX Conventions

- Load the shared package with `\usepackage{chalkboard}` (from `styles/chalkboard.sty`) instead of duplicating standard preambles or redefining common macros.
- Place new standalone `.tex` files directly in the repository root directory.
- Use `amsthm` environments (`theorem`, `lemma`, `proposition`, `corollary`, `definition`, `remark`, `proof`) and reference them with `cleveref` (`\cref{...}`, `\Cref{...}`) using consistent label prefixes (`thm:`, `lem:`, `prop:`, `cor:`, `def:`, `eq:`, `sec:`).
- Use semantic line breaks (one sentence or logical clause per line) so `jj diff` remains clean and readable.
- Before compiling, linting, or scaffolding LaTeX files, load and follow the `latex` skill (`.agents/skills/latex/SKILL.md`).
