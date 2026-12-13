#!/usr/bin/env bash
cd "$(dirname "$0")"
source remote.env
date -Is
tail -3 prepare.log
tail -c 500 preflight.log
for g in 6 7;do
  echo; cat "ppu0$g.status"
  tail -c 450 "ppu0$g.log" | tr '\r' '\n' |tail -4
done
/usr/local/cuda/bin/nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tail -2
