#!/bin/zsh
# Planted-feature study after the ImageNet queue, then ViT-B/16 at reduced size. Resumable.
cd "$(dirname "$0")/.."
until grep -q ALL_IMAGENET_DONE ~/eri-runs/imagenet.log; do sleep 120; done
for s in 0 1 2; do
  ~/eri-env/bin/python -W ignore scripts/planted_train.py --seed $s || echo "FAILED train $s"
  ~/eri-env/bin/python -W ignore scripts/planted_eval.py --seed $s || echo "FAILED eval $s"
done
~/eri-env/bin/python -W ignore scripts/eval_imagenet.py --model vit_b_16 --n 50 --draws 3 --internal-bs 16 \
   --out results/imagenet_reduced || echo "FAILED vit"
echo ALL_PLANTED_DONE
