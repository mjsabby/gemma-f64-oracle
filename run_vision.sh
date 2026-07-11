#!/bin/bash
# Vision verification: synthetic image through the canonical processor, then
# C++ oracle vs streamed pure-f64 HF on the full multimodal forward.
set -x
PY=/home/muks/torch/bin/python

for M in gemma-4-31B-it gemma-4-E2B-it gemma-4-E4B-it gemma-4-12B-it gemma-4-26B-A4B-it; do
  $PY py/prepare_image.py --model google/$M --seed 7 --out out/mm_$M || exit 1
  ./gemma4-oracle --model google/$M --ids out/mm_$M/ids.txt \
      --out out/vis_${M}_cpp --mm-inputs out/mm_$M || exit 1
  $PY py/ref_forward.py --model google/$M --ids out/mm_$M/ids.txt \
      --out out/vis_${M}_ref --load streamed --pure --mm-inputs out/mm_$M || exit 1
done
echo VISION_DONE
