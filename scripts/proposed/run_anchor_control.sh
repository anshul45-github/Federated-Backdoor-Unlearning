#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
for setting in iid noniid; do
  out="results/jacobian/followup_${setting}_stale_anchor5_w2"
  marker="results/jacobian/followup_${setting}_stale_anchor5_w2.DONE"
  if [[ ! -s "$out/metrics.json" || ! -f "$marker" ]]; then
    "${PYTHON:-python3}" scripts/proposed/run_jvp_cal.py --trajectory "results/jacobian/${setting}_attack_logged" --out-dir "$out" --method stale --anchor-every 5 --warmup 2
    test -s "$out/metrics.json"
    touch "$marker"
  fi
done
touch results/jacobian/followup_anchor_control.DONE
