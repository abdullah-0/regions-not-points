# Shared by `scripts/session.sh paper` and LaTeX Workshop in VS Code (D-41): pdflatex, output in build/
$pdf_mode = 1;
$out_dir = 'build';
$pdflatex = 'pdflatex -synctex=1 -interaction=nonstopmode -file-line-error %O %S';
@default_files = ('main.tex');
