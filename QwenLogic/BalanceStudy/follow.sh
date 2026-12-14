#!/usr/bin/env bash
# Called from the experiment directory by the detached per-GPU launcher.
set -euo pipefail
card=$1
PY=$2
case "$card" in
2) jobs=(1-42 3-42 1-43 3-43 1-44); more=(3-42);;
7) jobs=(3-44); more=(3-44 3-43);;
*) exit 1;;
esac
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
until test -e logs/pair$card.exit; do sleep 4; done
grep -qx 0 "logs/pair$card.exit"
for job in "${jobs[@]}"; do
  for _ in {1..90}; do
    if test -f "runs/k$job.pt"; then break; fi
    sleep 5
  done
  test -f "runs/k$job.pt"
done
start(){
  local mode=$1
  shift
  local name=$mode$card
  local free
  for _ in {1..20}; do
    free=$(nvidia-smi -i "$card" --query-gpu=memory.free --format=csv,noheader,nounits)
    if ((free>=27500)); then break; fi
    sleep 3
  done
  if ((free<27500)); then echo "GPU $card busy"; exit 1; fi
  test ! -e "logs/$name.log"
  echo "START $name"; date -Is
  status=0
  "$PY" -B -u measure.py "$card" "$mode" "$@" >"logs/$name.log" 2>&1 || status=$?
  echo $status >"logs/$name.exit"
  if ((status!=0)); then exit $status; fi
}
start main "${jobs[@]}"
for job in "${more[@]}";do
  for _ in {1..120}; do
    if test -f "runs/k$job/fresh.npz"; then break; fi
    sleep 3
  done
  test -f "runs/k$job/fresh.npz"
done
start diag "${more[@]}"
echo "DONE queue $card"; date -Is
