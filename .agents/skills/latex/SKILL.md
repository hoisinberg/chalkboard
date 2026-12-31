---
name: latex
description: >-
  Use this skill when writing, scaffolding, compiling, linting, or verifying
  LaTeX proof documents in the chalkboard repository. Enforces non-interactive
  builds via latexmk, shared styles/chalkboard.sty usage, and log verification.
---

# LaTeX Workflow for Chalkboard

## Non-Interactive Builds by Default

Never run `pdflatex`, `lualatex`, or `xelatex` in interactive mode; TeX will hang on a `?` prompt when an error occurs.

### Recommended Build (`latexmk`)
Run from the repository root so `.latexmkrc` is picked up automatically (which sets `TEXINPUTS` to `styles//`, outputs to `build/`, and enables `-interaction=nonstopmode -halt-on-error`):

```bash
latexmk example.tex
```

To force a specific engine:
```bash
latexmk -pdflatex example.tex
latexmk -lualatex example.tex
```

To clean intermediate files (keeping PDFs) or clean everything including PDFs:
```bash
latexmk -c example.tex
latexmk -C example.tex
```

### Direct Engine Fallback (without `latexmk`)
If `latexmk` is unavailable, pass non-interactive flags and `TEXINPUTS` explicitly:
```bash
TEXINPUTS="./styles//:" pdflatex -interaction=nonstopmode -halt-on-error -file-line-error -output-directory=build example.tex
```

## Starter Template for a New Proof

Place new `.tex` documents directly in the top-level directory using this minimal template:

```latex
\documentclass[11pt]{article}
\usepackage{chalkboard}

\title{Theorem Title}
\author{}
\date{}

\begin{document}
\maketitle

\section{Setup}

\begin{definition}\label{def:example}
State the key definitions clearly.
\end{definition}

\section{Main Result}

\begin{theorem}\label{thm:main}
State the theorem using semantic macros such as $\R$, $\norm*{x}$, and $\bigO(n)$.
\end{theorem}

\begin{proof}
Write one sentence or logical clause per line.
Reference definitions and results with \cref{def:example} and \cref{thm:main}.
\end{proof}

\end{document}
```

## Linting and Verification

1. **Check compilation status:** Confirm the build exits with code `0`.
2. **Inspect warnings in the log:** Check `build/<name>.log` for unresolved references, undefined control sequences, or layout issues:
   ```bash
   grep -E "Undefined|Warning|Overfull|Underfull|Error" build/example.log || true
   ```
3. **Optional static lint:** If `chktex` is installed, run:
   ```bash
   chktex -q example.tex
   ```
4. **Update shared macros thoughtfully:** When adding a reusable macro used across multiple proofs, add it to `styles/chalkboard.sty` instead of redefining it in individual `.tex` files.
