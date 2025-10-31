#!/usr/bin/env bash
set -e
python eval.py | tee results.csv
echo "Wrote results to results.csv and console."
