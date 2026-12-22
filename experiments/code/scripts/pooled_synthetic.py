import numpy as np, pandas as pd
rng = np.random.default_rng(11); D, P, R = 500, 150, 20; lam0 = np.arange(1, D + 1) ** -1.0; lam0 /= lam0.sum(); rows = []
for c in [0.99, 0.8]:
    for rho in [0.25, 1, 4, 16]:
        lam = lam0 / rho; res = []
        for r in range(R):
            mu = rng.standard_normal((P, D)); mu /= np.linalg.norm(mu, axis=1, keepdims=True) * np.sqrt(1)
            v = rng.standard_normal((P, D)); v -= (v * mu).sum(1, keepdims=True) * mu; v /= np.linalg.norm(v, axis=1, keepdims=True)
            mup = c * mu + np.sqrt(1 - c * c) * v; scale = rng.uniform(0.5, 2, (P, 1)); mu, mup = mu * scale, mup * scale
            e = lambda: rng.standard_normal((P, D)) * np.sqrt(lam) * scale
            A1, A2, B1, B2 = mu + e(), mu + e(), mup + e(), mup + e()
            truth = np.sqrt(2 - 2 * (mu * mup).sum() / np.sqrt((mu * mu).sum() * (mup * mup).sum()))
            Ab, Bb = A1 + A2, B1 + B2; cA = (Ab * Bb).sum() / np.sqrt((Ab * Ab).sum() * (Bb * Bb).sum())
            cr = 0.25 * ((A1 * B1).sum() + (A1 * B2).sum() + (A2 * B1).sum() + (A2 * B2).sum()); cC = cr / np.sqrt((A1 * A2).sum() * (B1 * B2).sum())
            den = (A1 * A2).sum(1); den2 = (B1 * B2).sum(1); cp = 0.25 * ((A1 * B1).sum(1) + (A1 * B2).sum(1) + (A2 * B1).sum(1) + (A2 * B2).sum(1)) / np.sqrt(np.clip(den * den2, 1e-30, None))
            res.append(dict(errA=np.sqrt(max(0, 2 - 2 * cA)) - truth, errC=np.sqrt(max(0, 2 - 2 * min(cC, 1))) - truth, aggclip=cC > 1, pairclip=np.mean((np.abs(cp) > 1) | (den <= 0) | (den2 <= 0))))
        q = pd.DataFrame(res); rows.append(dict(c=c, rho_call=rho, truth_D=round(np.sqrt(2 - 2 * c), 3), mseA=(q.errA ** 2).mean(), mseC=(q.errC ** 2).mean(), biasA=q.errA.mean(), biasC=q.errC.mean(), aggclip=q.aggclip.mean(), pairclip=q.pairclip.mean()))
print(pd.DataFrame(rows).round(5).to_string(index=False)); pd.DataFrame(rows).to_csv('results/tables/pooled_synthetic.csv', index=False)
