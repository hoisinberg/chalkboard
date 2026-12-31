use Cwd qw(abs_path);
use File::Basename qw(dirname);

# Resolve repo root relative to this .latexmkrc so nested builds find styles/
my $repo_root = dirname(abs_path(__FILE__));
ensure_path('TEXINPUTS', "$repo_root/styles//");

# Default to pdflatex (change to 4 for lualatex, 5 for xelatex)
$pdf_mode = 1;

# Always run non-interactively and stop on the first error
$pdflatex = 'pdflatex -interaction=nonstopmode -halt-on-error -file-line-error -synctex=1 %O %S';
$lualatex = 'lualatex -interaction=nonstopmode -halt-on-error -file-line-error -synctex=1 %O %S';
$xelatex  = 'xelatex  -interaction=nonstopmode -halt-on-error -file-line-error -synctex=1 %O %S';

# Keep intermediate build artifacts in build/ while placing final PDFs alongside .tex files
$emulate_aux = 1;
$aux_dir = 'build';
$out_dir = '.';
