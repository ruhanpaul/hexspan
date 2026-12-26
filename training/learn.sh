#!/usr/bin/env bash
# Step 2: train one candidate network, starting from the live one, on the newest positions (up to about 2.5 GB).
set -euo pipefail
cd "$(dirname "$0")"
python3 - <<'P'
import glob,os
t=0
for f in sorted(glob.glob('data/d_*.npz'),key=lambda f:(os.path.basename(f)[2]=='r',os.path.basename(f)),reverse=True):   # newest round first
    t+=os.path.getsize(f)
    if t>2.5e9: os.remove(f)
P
python3 learn.py "${LEARN:-17400}" "cand_$NAME.bin" ../engine/net.bin "$RATE" 'data/d_*.npz'
