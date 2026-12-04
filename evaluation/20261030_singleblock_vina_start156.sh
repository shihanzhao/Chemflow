#!/usr/bin/env bash
set -eo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate vina_env
cd /home/ZhaoSH
DATA=/home/ZhaoSH/20261030_singleblock_energy
ENTRY=/home/ZhaoSH/scripts/20261030_singleblock_vina.py
test -f "$ENTRY"
if [ -e "$DATA/vina_redock/.run.lock" ]; then
  echo "Existing scoring lock; inspect its PID before starting again:"
  cat "$DATA/vina_redock/.run.lock"
  exit 1
fi
test -x /home/ZhaoSH/vina/vina_1.2.7_linux_x86_64
command -v obabel >/dev/null
python -c 'from rdkit import rdBase; print("Scoring RDKit:", rdBase.rdkitVersion)'
python "$ENTRY" verify --dataset-dir "$DATA"
RESUME=()
if [ -e "$DATA/vina_redock" ]; then RESUME=(--resume); fi
nohup python -u "$ENTRY" dock --dataset-dir "$DATA" --cpu 10 "${RESUME[@]}" \
  >> "$DATA.vina.log" 2>&1 < /dev/null &
PID=$!
echo "Started PID=$PID; log=$DATA.vina.log"
sleep 3
if ! kill -0 "$PID" 2>/dev/null; then
  tail -n 12 "$DATA.vina.log"
  exit 1
fi
python "$ENTRY" status --dataset-dir "$DATA"
