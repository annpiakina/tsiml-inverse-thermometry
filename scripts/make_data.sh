#!/usr/bin/env bash
set -e
python - <<'PY'
import yaml
from data import generate_manifests
with open("config.yaml","r") as f: cfg = yaml.safe_load(f)
generate_manifests(cfg, out_dir="data")
print("Data manifests created in ./data")
PY
