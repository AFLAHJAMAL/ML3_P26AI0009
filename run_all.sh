#!/usr/bin/env bash
# Reproduces every experiment of the report, in order.
# Each step reuses the outputs of the previous ones (split, checkpoints, results).
# On macOS, keep the machine awake with:  caffeinate ./run_all.sh
set -euo pipefail
PY="${PY:-.venv/bin/python}"

$PY q1a.py
$PY q1b.py
$PY q2_a.py
$PY q2_b.py
$PY q2_c.py
$PY q3_a.py
$PY q3_b.py
$PY q3_c.py
[ -f ckpt/q3_ae512.pt ] || $PY q4_prep_ae.py
$PY q4_a.py
$PY q4_b.py
$PY q4_c.py

echo "All experiments finished."
