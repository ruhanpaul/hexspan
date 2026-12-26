#!/usr/bin/env bash
# One round of self-improvement. Times in seconds; override through the environment.
set -euo pipefail
cd "$(dirname "$0")"
COLLECT=${COLLECT:-8400}; LEARN=${LEARN:-6600}; RUN=${RUN:-$(date +%s)}; LIVE=../engine/net.bin; CPUS=$(nproc)
clang -O3 -march=native -ffast-math -shared -fPIC -o hex.so ../engine/hex.c -lm
python3 teacher.py
mkdir -p data
# 1. play varied swap-rule games, and let the teacher judge the positions
for i in $(seq 1 "$CPUS"); do
  if [ $((i % 2)) = 0 ]; then kind=collect_search; else kind=collect_fast; fi
  OMP_NUM_THREADS=1 taskset -c $((i-1)) python3 $kind.py "$COLLECT" "${RUN}_$i" $(( (RUN * 31 + i * 7919) % 2000000000 )) $LIVE > log_$i.txt 2>&1 &
done
wait
tail -qn1 log_*.txt
# 2. keep the newest data, up to about 2.5 GB
python3 - <<'P'
import glob,os
t=0
for f in sorted(glob.glob('data/d_*.npz'),key=os.path.getmtime,reverse=True):
    t+=os.path.getsize(f)
    if t>2.5e9: os.remove(f)
P
# 3. learn from it
python3 learn.py "$LEARN" new.bin $LIVE "${RATE:-0.0007}" 'data/d_*.npz'
# 4. it must beat the live network before it replaces it
if python3 gate.py new.bin $LIVE; then cp new.bin $LIVE; echo "accepted=yes" >> "${GITHUB_OUTPUT:-/dev/null}"; else echo "accepted=no" >> "${GITHUB_OUTPUT:-/dev/null}"; fi
python3 - <<'P'
import json,datetime,os
r=json.load(open('gate.json')); r['date']=datetime.date.today().isoformat(); f='history.json'
h=json.load(open(f)) if os.path.exists(f) else []; json.dump(h+[r],open(f,'w'),indent=1)
P
