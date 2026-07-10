#!/bin/bash
# Sequential verification runs for the gemma-4 family (base models).
set -x
PROMPT="The Standard Model of particle physics describes the electromagnetic, weak and strong interactions. In quantum chromodynamics, the color charge of quarks is exchanged by gluons, and confinement implies that"
PY=/home/muks/torch/bin/python

for M in gemma-4-E2B gemma-4-E4B gemma-4-12B gemma-4-26B-A4B; do
  R=google/$M
  $PY py/encode_prompt.py --model $R --prompt "$PROMPT" --out out/ids_$M.txt || exit 1
  ./gemma4-oracle --model $R --ids out/ids_$M.txt --out out/${M}_cpp --dump-hidden || exit 1
  $PY py/ref_forward.py --model $R --ids out/ids_$M.txt --out out/${M}_ref_pure \
      --load streamed --pure --dump-hidden || exit 1
done
# quirk floors for the two novel-feature models
$PY py/ref_forward.py --model google/gemma-4-E2B --ids out/ids_gemma-4-E2B.txt \
    --out out/gemma-4-E2B_ref_stock --load streamed || exit 1
$PY py/ref_forward.py --model google/gemma-4-26B-A4B --ids out/ids_gemma-4-26B-A4B.txt \
    --out out/gemma-4-26B-A4B_ref_stock --load streamed || exit 1
echo ALL_DONE
