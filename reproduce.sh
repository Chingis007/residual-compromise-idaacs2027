#!/bin/sh
# Rebuild all results and figures from scratch (~3 min, uses the archived attacker pools).
set -e
cd "$(dirname "$0")"
python3 sim.py
python3 figures/fig1.py
python3 figures/fig2_en.py
python3 figures/fig2_uk.py
echo "Done: results.json, results.md, figures/*.png|pdf"
