#!/bin/bash
# 1) Acceptance + throughput for all five -it pairs (bf16, greedy).
# 2) MTP oracle re-verification against the proper -it backbones.
set -x
PY=/home/muks/torch/bin/python

for M in E2B E4B 12B 26B-A4B 31B; do
  NT=48; [ "$M" = "31B" ] && NT=32
  $PY py/accept_rate.py --backbone google/gemma-4-$M-it \
      --assistant google/gemma-4-$M-it-assistant --new-tokens $NT 2>/dev/null | grep RESULT
done

for M in E2B E4B 12B 26B-A4B 31B; do
  $PY py/encode_prompt.py --model google/gemma-4-$M-it \
      --prompt "Why is the sky blue? Answer in one short paragraph." --chat \
      --out out/ids_${M}-it.txt || exit 1
  ./gemma4-oracle --model google/gemma-4-$M-it --ids out/ids_${M}-it.txt \
      --out out/mtp_${M}it_cpp --mtp google/gemma-4-$M-it-assistant --draft 8 || exit 1
  $PY py/ref_forward.py --model google/gemma-4-$M-it --ids out/ids_${M}-it.txt \
      --out out/mtp_${M}it_ref --load streamed --pure \
      --mtp-assistant google/gemma-4-$M-it-assistant --draft 8 || exit 1
done
echo ALL_DONE
