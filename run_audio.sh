#!/bin/bash
set -x
PY=/home/muks/torch/bin/python
for M in gemma-4-E2B-it gemma-4-E4B-it gemma-4-12B-it; do
  $PY py/prepare_audio.py --model google/$M --seed 11 --out out/aud_$M || exit 1
  ./gemma4-oracle --model google/$M --ids out/aud_$M/ids.txt \
      --out out/audres_${M}_cpp --audio-inputs out/aud_$M || exit 1
  $PY py/ref_forward.py --model google/$M --ids out/aud_$M/ids.txt \
      --out out/audres_${M}_ref --load streamed --pure --audio-inputs out/aud_$M || exit 1
done
echo AUDIO_DONE
