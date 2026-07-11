#!/bin/bash
set -x
PY=/home/muks/torch/bin/python
# 31B with hidden dumps (3e-9 investigation); the other four re-gated after fixes
./gemma4-oracle --model google/gemma-4-31B-it --ids out/mm_gemma-4-31B-it/ids.txt \
    --out out/vis_gemma-4-31B-it_cpp --mm-inputs out/mm_gemma-4-31B-it --dump-hidden || exit 1
$PY py/ref_forward.py --model google/gemma-4-31B-it --ids out/mm_gemma-4-31B-it/ids.txt \
    --out out/vis_gemma-4-31B-it_ref --load streamed --pure \
    --mm-inputs out/mm_gemma-4-31B-it --dump-hidden || exit 1
for M in gemma-4-E2B-it gemma-4-E4B-it gemma-4-12B-it gemma-4-26B-A4B-it; do
  $PY py/prepare_image.py --model google/$M --seed 7 --out out/mm_$M || exit 1
  ./gemma4-oracle --model google/$M --ids out/mm_$M/ids.txt \
      --out out/vis_${M}_cpp --mm-inputs out/mm_$M || exit 1
  $PY py/ref_forward.py --model google/$M --ids out/mm_$M/ids.txt \
      --out out/vis_${M}_ref --load streamed --pure --mm-inputs out/mm_$M || exit 1
done
echo VISION_DONE
