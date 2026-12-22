#!/bin/zsh
# Extra seeds for the ImageNet self-noise sweep (each seed = a different random set of
# 50 ImageNetV2 images and explainer seed). Ordered so the most useful runs finish first:
#   1) ResNet-50 and Swin-T, seeds 1-2   2) DenseNet-121 and ConvNeXt-T, seeds 0-2
#   3) all four models, seeds 3-4. Resumable: finished files are skipped.
cd "$(dirname "$0")/.."
run() {
  ~/eri-env/bin/python -W ignore scripts/eval_selfnoise.py --dataset imagenet --model $1 --seed $2 --n 50 --bs 10 \
     --draws 3 --nsamples 4,16,64 --ig-steps 16 --internal-bs 16 || echo "FAILED selfnoise $1 seed $2"
}
for s in 1 2; do for m in resnet50 swin_t; do run $m $s; done; done
for s in 0 1 2; do for m in densenet121 convnext_tiny; do run $m $s; done; done
for s in 3 4; do for m in resnet50 swin_t densenet121 convnext_tiny; do run $m $s; done; done
echo ALL_SELFNOISE_SEEDS_DONE
