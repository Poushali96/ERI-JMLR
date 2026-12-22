"""Recreate the inputs of eval_selfnoise.py (ImageNet) and store the full admissibility rule per draw.
Only forward passes are needed. The perturbations come from a CPU generator, so they are identical."""
import os, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get("ERI_CODE", "..")))
from eribench.imagenet import load_model, load_images
from eribench import protocol as P
out = sys.argv[1]; rows = []
for m in ["resnet50", "densenet121", "convnext_tiny", "swin_t"]:
    model = load_model(m, "cpu")
    for seed in range(5):
        X, ids, _ = load_images(50, "cpu", seed=seed, n_bg=1)
        g = torch.Generator().manual_seed(seed * 7 + 3)
        for b in range(0, 50, 10):
            x = X[b:b + 10]
            with torch.no_grad(): p0 = torch.softmax(model(x), 1)
            t = p0.argmax(1)
            for k in range(3):
                xs = x + 0.03 * torch.randn(x.shape, generator=g)
                with torch.no_grad(): p1 = torch.softmax(model(xs), 1)
                ok, conf, js = P.admissible(p0, p1, t)
                for i in range(len(x)):
                    rows.append((m, seed, int(ids[b + i]), k, bool(p1[i].argmax() == t[i]), float(conf[i]), float(js[i]), bool(ok[i])))
        print(m, seed, flush=True)
pd.DataFrame(rows, columns="model seed sample draw same_class conf_change js_nats admissible".split()).to_csv(out, index=False)
