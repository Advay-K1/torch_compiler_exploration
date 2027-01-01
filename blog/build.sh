#!/bin/bash
# Build the blog from mlp_blog.md:  index.html (self-contained), mlp_blog.tex, mlp_blog.pdf.
#   blog/build.sh            (run blog/figures.py first if the data changed)
# Needs pandoc and tectonic (a conda env with both: conda create -p ~/.conda/envs/tex -c conda-forge pandoc tectonic).
set -euo pipefail
cd "$(dirname "$0")"
BIN=${TEX_ENV:-$HOME/.conda/envs/tex}/bin
PANDOC=$BIN/pandoc
TECTONIC=$BIN/tectonic

# HTML: one file with the CSS and SVG figures embedded; MathML needs no network.
"$PANDOC" mlp_blog.md -s --toc --toc-depth=2 --mathml --embed-resources --css style.css \
    --default-image-extension=svg --highlight-style=pygments -o index.html

# LaTeX: PDF figures, long code lines wrapped (fvextra), DejaVu Sans Mono for the symbols used in code.
"$PANDOC" mlp_blog.md -s --toc --toc-depth=2 --default-image-extension=pdf --highlight-style=tango \
    -V documentclass=article -V fontsize=11pt -V geometry:margin=1in -V colorlinks=true -V linkcolor=black \
    -V urlcolor=blue -V monofont="DejaVu Sans Mono" -V monofontoptions="Scale=0.82" \
    -H latex_header.tex -o mlp_blog.tex

"$TECTONIC" -X compile --keep-logs mlp_blog.tex >/dev/null 2>tectonic.err || { cat tectonic.err; exit 1; }
grep -i "overfull" mlp_blog.log | wc -l | xargs echo "overfull boxes:"
rm -f tectonic.err
echo "built: blog/index.html blog/mlp_blog.tex blog/mlp_blog.pdf"
