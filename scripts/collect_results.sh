#!/bin/bash
# Copies every run's results.json into results/<tag>.json so the repo carries the
# numbers behind the report. Run from the folder that holds runs/ (on Delta).
set -euo pipefail
mkdir -p results
n=0
for f in runs/*/results.json; do
  tag=$(basename "$(dirname "$f")"); cp "$f" "results/${tag}.json"; n=$((n+1))
done
echo "copied $n results files into results/"
