#!/usr/bin/env bash
# Build, ensure a dataset exists, run the full multi-library pipeline, keep logs.
set -euo pipefail
cd "$(dirname "$0")"

INPUT_DIR="${INPUT_DIR:-data/input}"
OUTPUT_DIR="${OUTPUT_DIR:-data/output}"
MASK="${MASK:-5}"
GAMMA="${GAMMA:-0.75}"
CUTOFF="${CUTOFF:-0.25}"
LOG="results/run_log.txt"

mkdir -p bin "$INPUT_DIR" "$OUTPUT_DIR" results

echo "[run.sh] building..."
make -s

if [ "$(find "$INPUT_DIR" -maxdepth 1 -iname '*.pgm' | wc -l)" -eq 0 ]; then
  echo "[run.sh] '$INPUT_DIR' has no images -> generating 400 synthetic images"
  python3 tools/prepare_data.py --synth 400 --out "$INPUT_DIR"
fi

COUNT=$(find "$INPUT_DIR" -maxdepth 1 -iname '*.pgm' | wc -l)
echo "[run.sh] $COUNT input images"

./bin/gpuCapstone \
  --input "$INPUT_DIR" \
  --output "$OUTPUT_DIR" \
  --csv results/metrics.csv \
  --mask "$MASK" \
  --gamma "$GAMMA" \
  --cutoff "$CUTOFF" 2>&1 | tee "$LOG"

echo "[run.sh] charts (optional, needs matplotlib)"
python3 tools/plot_results.py || echo "[run.sh] skipped charts"

echo "[run.sh] done."
echo "  log      : $LOG"
echo "  metrics  : results/metrics.csv"
echo "  histogram: results/histogram.csv"
echo "  images   : $OUTPUT_DIR ($(find "$OUTPUT_DIR" -maxdepth 1 -iname '*.pgm' | wc -l) files)"
