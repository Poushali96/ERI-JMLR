#!/bin/zsh
# ImageNet models (internal batch 16 avoids memory swapping on a 16 GB Mac), then the
# ImageNet self-noise sweep. Resumable: finished files are skipped.
cd "$(dirname "$0")/.."
for m in resnet50 densenet121 convnext_tiny swin_t; do
  ~/eri-env/bin/python -W ignore scripts/eval_imagenet.py --model $m --n 150 --draws 5 --internal-bs 16 || echo "FAILED $m"
done
for m in resnet50 swin_t; do
  ~/eri-env/bin/python -W ignore scripts/eval_selfnoise.py --dataset imagenet --model $m --n 50 --bs 10 --draws 3 \
     --nsamples 4,16,64 --ig-steps 16 --internal-bs 16 || echo "FAILED selfnoise $m"
done
echo ALL_IMAGENET_DONE
