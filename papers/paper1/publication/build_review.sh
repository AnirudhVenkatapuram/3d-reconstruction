#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 evidence/summarize.py
python3 evidence/render_supplement_tables.py > supplement_tables.md
pandoc paper.md --pdf-engine=xelatex -o paper.pdf
pandoc supplement.md supplement_tables.md --pdf-engine=xelatex -o supplement.pdf
pandoc paper.md --standalone --self-contained --mathml -o paper.html
