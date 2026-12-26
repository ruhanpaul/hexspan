#!/usr/bin/env bash
# Step 1, on several machines at once: play varied swap-rule games and let the teacher judge the positions.
set -euo pipefail
cd "$(dirname "$0")"
COLLECT=${COLLECT:-18000}; RUN=${RUN:-1}; PART=${PART:-1}; LIVE=../engine/net.bin; CPUS=$(nproc); TAG=$(printf 'r%05d_%s' "$RUN" "$PART")
clang -O3 -march=native -ffast-math -shared -fPIC -o hex.so ../engine/hex.c -lm
python3 teacher.py
mkdir -p data; P=()
for i in $(seq 1 "$CPUS"); do
  if [ $((i % 2)) = 0 ]; then kind=collect_search; else kind=collect_fast; fi
  OMP_NUM_THREADS=1 taskset -c $((i-1)) python3 $kind.py "$COLLECT" "${TAG}_$i" $(( (RUN * 1000003 + PART * 15485863 + i * 7919) % 2000000000 )) $LIVE > log_$i.txt 2>&1 & P+=($!)
done
bad=0; for p in "${P[@]}"; do wait "$p" || bad=$((bad+1)); done
tail -qn2 log_*.txt
[ "$bad" -lt "$CPUS" ]
