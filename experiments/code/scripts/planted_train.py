"""Train ResNet-18 on planted-feature CIFAR-10 (eribench/planted.py).
Patches are re-drawn every epoch (positions and mismatches), so the model must
learn the pattern, not memorise positions. Reports accuracy and patch reliance
(accuracy w.r.t. the patch class when patch and object disagree).

Usage: python scripts/planted_train.py --seed 0 [--epochs 5]
"""
import argparse, json, os, sys, time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eribench.cifar_data import load_cifar10, augment
from eribench.models import resnet18_cifar
from eribench.planted import plant

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--epochs", type=int, default=5)
ap.add_argument("--out", default=os.path.expanduser("~/eri-runs/planted"))
a = ap.parse_args()
dev = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
out = os.path.join(a.out, f"seed{a.seed}"); os.makedirs(out, exist_ok=True)
if os.path.exists(os.path.join(out, "model.pt")):
    print("exists"); sys.exit(0)
d = load_cifar10(dev)
torch.manual_seed(a.seed)
m = resnet18_cifar().to(dev)
opt = torch.optim.SGD(m.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=True)
spe = (d["x_train"].shape[0] + 255) // 256
sch = torch.optim.lr_scheduler.OneCycleLR(opt, 0.1, epochs=a.epochs, steps_per_epoch=spe, pct_start=0.15)
xv, yv, _ = plant(d["x_val"], d["y_val"], seed=99)
for ep in range(a.epochs):
    m.train(); t0 = time.time()
    xt, yt, _ = plant(d["x_train"], d["y_train"], seed=a.seed * 100 + ep)
    perm = torch.randperm(len(yt), device=dev)
    for k in range(0, len(yt), 256):
        i = perm[k:k + 256]
        loss = F.cross_entropy(m(augment(xt[i])), yt[i])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
    m.eval()
    with torch.no_grad():
        acc = sum((m(xv[k:k+1000]).argmax(1) == yv[k:k+1000]).sum().item() for k in range(0, len(yv), 1000)) / len(yv)
    print(f"seed {a.seed} epoch {ep+1} val acc {acc:.4f} ({time.time()-t0:.0f}s)", flush=True)
# patch reliance on test: patch class always differs from the object class
xt, yt, _ = plant(d["x_test"], d["y_test"], seed=7, p_match=0.0)
with torch.no_grad():
    pred = torch.cat([m(xt[k:k+1000]).argmax(1) for k in range(0, len(yt), 1000)])
rel = (pred == yt).float().mean().item(); obj = (pred == d["y_test"]).float().mean().item()
json.dump({"val_acc": acc, "follows_patch_when_conflicting": rel, "follows_object_when_conflicting": obj},
          open(os.path.join(out, "summary.json"), "w"), indent=2)
torch.save(m.state_dict(), os.path.join(out, "model.pt"))
print("summary", rel, obj, flush=True)
