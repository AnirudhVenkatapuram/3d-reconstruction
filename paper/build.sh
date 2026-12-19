#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
python3 "$repo/evidence/summarize.py"
cd "$repo/paper"
python3 ../evidence/render_supplement_tables.py > supplement_tables.md
pandoc paper.md --lua-filter=prefer-vector.lua --pdf-engine=xelatex -o paper.pdf
pandoc supplement.md supplement_tables.md --lua-filter=prefer-vector.lua --pdf-engine=xelatex -o supplement.pdf
pandoc paper.md --standalone --self-contained --mathml | sed 's/[[:blank:]]*$//' > paper.html
