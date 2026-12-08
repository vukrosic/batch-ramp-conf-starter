#!/bin/sh
# Main protocol: grid.jsonl, 12 runs of 3-5 s each on a laptop CPU: constant, decay, batch ramp and combined arms at their best learning rates (Muon at widths 64 and 32, Adam only at width 64).
set -e
cd "$(dirname "$0")"
[ -d data/fineweb_v1024 ] || python3 -I testbed/prepare_data.py --vocab 1024
rm -f runs/repro.jsonl
python3 analysis/run_grid.py grid.jsonl runs/repro.jsonl --procs 1 --threads 1 --own 1
python3 analysis/check_repro.py grid.jsonl runs/repro.jsonl
