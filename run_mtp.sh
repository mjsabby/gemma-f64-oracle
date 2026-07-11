#!/bin/bash
# MTP verification: backbone prefill + 8 greedy draft steps, oracle vs HF.
set -x
PY=/home/muks/torch/bin/python

run() { # backbone_repo assistant_repo ids_file tag load_mode
  ./gemma4-oracle --model $1 --ids $3 --out out/mtp_$4_cpp --mtp $2 --draft 8 || exit 1
  $PY py/ref_forward.py --model $1 --ids $3 --out out/mtp_$4_ref \
      --load $5 --pure --mtp-assistant $2 --draft 8 || exit 1
}

run google/gemma-4-31B-it google/gemma-4-31B-it-assistant out/ids_short.txt 31B streamed
run google/gemma-4-12B google/gemma-4-12B-it-assistant out/ids_gemma-4-12B.txt 12B streamed
run google/gemma-4-26B-A4B google/gemma-4-26B-A4B-it-assistant out/ids_gemma-4-26B-A4B.txt 26B streamed
run google/gemma-4-E2B google/gemma-4-E2B-it-assistant out/ids_gemma-4-E2B.txt E2B streamed
run google/gemma-4-E4B google/gemma-4-E4B-it-assistant out/ids_gemma-4-E4B.txt E4B streamed
echo ALL_DONE
