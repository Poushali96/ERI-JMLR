"""Train CIFAR-10 ResNet-18 and save a dense run of late checkpoints.

Resumable: re-running the same command continues from the last finished epoch.

Usage:
  python scripts/train_cifar.py --seed 0 [--epochs 30] [--save-from 15]
"""
import argparse, csv, json, os, platform, sys, time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eribench.cifar_data import load_cifar10, augment
from eribench.models import resnet18_cifar

p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, required=True)
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--save-from", type=int, default=15, help="save every epoch from here on")
p.add_argument("--bs", type=int, default=256)
p.add_argument("--lr", type=float, default=0.1)
p.add_argument("--wd", type=float, default=5e-4)
p.add_argument("--runs", default=os.path.expanduser("~/eri-runs/cifar"))
p.add_argument("--max-batches", type=int, default=0, help="smoke test: stop each epoch early")
a = p.parse_args()

dev = torch.device("mps" if torch.backends.mps.is_available() else
                   "cuda" if torch.cuda.is_available() else "cpu")
out = os.path.join(a.runs, f"seed{a.seed}")
os.makedirs(os.path.join(out, "ckpt"), exist_ok=True)

data = load_cifar10(dev, os.path.join(a.runs, "split_manifest.json"))
Xtr, ytr, Xva, yva = data["x_train"], data["y_train"], data["x_val"], data["y_val"]

torch.manual_seed(a.seed)
model = resnet18_cifar().to(dev)
opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9,
                      weight_decay=a.wd, nesterov=True)
steps_per_epoch = (Xtr.shape[0] + a.bs - 1) // a.bs
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, epochs=a.epochs,
                                            steps_per_epoch=steps_per_epoch,
                                            pct_start=0.15)
start = 0
state_path = os.path.join(out, "latest_state.pt")
if os.path.exists(state_path):
    st = torch.load(state_path, map_location=dev)
    model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
    sched.load_state_dict(st["sched"]); start = st["epoch"]
    torch.set_rng_state(st["cpu_rng"])
    print(f"resuming seed {a.seed} from epoch {start}", flush=True)
else:
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump({**vars(a), "device": str(dev), "torch": torch.__version__,
                   "python": platform.python_version(), "machine": platform.machine(),
                   "schedule": "OneCycle pct_start=0.15, SGD nesterov m=0.9"}, f, indent=2)


@torch.no_grad()
def evaluate(x, y):
    model.eval(); loss = 0.0; correct = 0
    for k in range(0, x.shape[0], 1000):
        o = model(x[k:k+1000]); loss += F.cross_entropy(o, y[k:k+1000], reduction="sum").item()
        correct += (o.argmax(1) == y[k:k+1000]).sum().item()
    return loss / x.shape[0], correct / x.shape[0]


log_path = os.path.join(out, "training_log.csv")
new_log = not os.path.exists(log_path)
for ep in range(start, a.epochs):
    model.train(); t0 = time.time(); g = torch.Generator(device="cpu").manual_seed(a.seed * 1000 + ep)
    perm = torch.randperm(Xtr.shape[0], generator=g).to(dev)
    tl = 0.0; tc = 0; nseen = 0
    for b, k in enumerate(range(0, Xtr.shape[0], a.bs)):
        if a.max_batches and b >= a.max_batches:
            break
        idx = perm[k:k+a.bs]
        xb, yb = augment(Xtr[idx]), ytr[idx]
        o = model(xb); loss = F.cross_entropy(o, yb)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        tl += loss.item() * len(idx); tc += (o.argmax(1) == yb).sum().item(); nseen += len(idx)
    vl, va = evaluate(Xva, yva)
    dt = time.time() - t0
    with open(log_path, "a", newline="") as f:
        w = csv.writer(f)
        if new_log:
            w.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr", "seconds"]); new_log = False
        w.writerow([ep + 1, f"{tl/nseen:.4f}", f"{tc/nseen:.4f}", f"{vl:.4f}", f"{va:.4f}",
                    f"{sched.get_last_lr()[0]:.5f}", f"{dt:.1f}"])
    print(f"seed {a.seed} epoch {ep+1}/{a.epochs} train_acc {tc/nseen:.3f} val_acc {va:.4f} ({dt:.0f}s)", flush=True)
    if ep + 1 >= a.save_from or ep + 1 in (1, 5, 10):
        torch.save(model.state_dict(), os.path.join(out, "ckpt", f"epoch{ep+1:03d}.pt"))
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                "epoch": ep + 1, "cpu_rng": torch.get_rng_state()}, state_path + ".tmp")
    os.replace(state_path + ".tmp", state_path)

with open(os.path.join(out, "DONE"), "w") as f:
    f.write("ok\n")
print("done", flush=True)
