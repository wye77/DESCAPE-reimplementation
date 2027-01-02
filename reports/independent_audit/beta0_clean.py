"""Corrected beta 0 vs released comparison. POST HOC: written after beta0_compare.py showed that the saved
alignment (fitted on even steps only) lets released-Probe training rows into its "held-out" set.

Row difficulty is removed with the beta 0 Probe's error on the same row, which sharpens the alignment. Offsets are
cross-fitted: even-step rows are judged with offsets fitted on odd steps and vice versa. CPU, no training."""
from pathlib import Path
from paths import ALIGN
import json
import numpy as np, torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
z, old = np.load(ROOT / "outputs/beta0_split01/validation.npz"), np.load(ROOT / "outputs/official_split01/validation.npz")
y, idx, pr = z["target"].astype(float), z["index"], z["prompt"]
P = {k: v.astype(float) for k, v in dict(beta0=z["beta0"], released=z["released"], beta2_official=old["official"], beta2_grouped=old["grouped"]).items()}
G = np.isin(z["group"], json.loads((Path.home() / "DESCAPE-results/full01/validation.json").read_text())["validation_groups"])
D, NP = np.arange(-3000, 3010, 10), 3000


def split(n):
    m = np.zeros(n + 20000, bool)
    m[torch.randperm(n, generator=torch.Generator().manual_seed(42))[n - int(n * 0.2):].numpy()] = True
    return m


ours = split(2073480)[idx]
# |released error| after regressing out |beta0 error|, its square root and target size, within our split side and rank.
e = np.zeros(len(y))
for s in (False, True):
    for k in range(10):
        q = (ours == s) & (idx % 10 == k)
        a = abs(P["beta0"][q] - y[q])
        X = np.c_[np.ones(q.sum()), a, a**0.5, abs(y[q]), abs(P["beta0"][q])]
        t = abs(P["released"][q] - y[q])
        e[q] = t - X @ np.linalg.lstsq(X, t, rcond=None)[0]
e = np.clip(e, *np.percentile(e, [0.5, 99.5]))
even = (idx // 10) % 2 == 0


def align(m, rows, gap):
    s2, x = e.var(), e[rows] / e.var() * gap
    L = np.empty((NP, len(D)))
    for j, d in enumerate(D):
        a = m[np.clip(idx[rows] + d, 0, None)]
        L[:, j] = np.bincount(pr[rows], np.where(a, x * .8 - (gap * .8)**2 / 2 / s2, -x * .2 - (gap * .2)**2 / 2 / s2), NP)
    sw, S, bp = np.log(1e-4), L[0].copy(), np.zeros((NP, len(D)), int)
    for i in range(1, NP):
        b = S.argmax(); stay = S >= S[b] + sw
        bp[i] = np.where(stay, np.arange(len(D)), b); S = np.where(stay, S, S[b] + sw) + L[i]
    path = [S.argmax()]
    for i in range(NP - 1, 0, -1):
        path.append(bp[i][path[-1]])
    return D[np.array(path[::-1])]


def z_gap(a, q):
    A, B = e[q & a], e[q & ~a]
    return A.mean() - B.mean(), (A.mean() - B.mean()) / np.sqrt(A.var() / len(A) + B.var() / len(B))


def table(name, q):
    for k, p in P.items():
        d = p[q] - y[q]
        print(f"{name:34s} {k:15s} n={q.sum()} rho={spearmanr(p[q], y[q])[0]:.4f} bias={d.mean():+.3f} MAE={abs(d).mean():.4f} risk%={100*(p[q]>3).mean():.2f} bonus%={100*((p[q]>=.5)&(p[q]<3)).mean():.2f}")


if __name__ == "__main__":
    m = split(2073780)
    stale = np.load(ALIGN)["path"]
    a0 = m[np.clip(idx + stale[pr], 0, None)]
    print("Old alignment, gap and z on odd steps: %.3f %.1f" % z_gap(a0, ~even))
    gap = 0.4
    pe, po = align(m, even, gap), align(m, ~even, gap)
    a = np.where(even, m[np.clip(idx + po[pr], 0, None)], m[np.clip(idx + pe[pr], 0, None)])
    print("Cross-fitted alignment, gap and z: %.3f %.1f" % z_gap(a, np.ones(len(a), bool)))
    same = pe == po
    print("Prompts where both fits agree: %.1f%%; agree with old: %.1f%%; changes %d/%d; final %d/%d" % (100 * same.mean(), 100 * (pe == stale).mean(), (np.diff(pe) != 0).sum(), (np.diff(po) != 0).sum(), pe[-1], po[-1]))
    c = split(2073490)
    ce, co = align(c, even, gap), align(c, ~even, gap)
    print("Control size 2,073,490, cross-fitted gap and z: %.3f %.1f" % z_gap(np.where(even, c[np.clip(idx + co[pr], 0, None)], c[np.clip(idx + ce[pr], 0, None)]), np.ones(len(a), bool)))
    S = same[pr]
    print("Old 'held out' rows that are released training rows (agreeing prompts): %.1f%%" % (100 * (~a)[a0 & S & G & ours].mean()))
    table("released train, all agreeing", ~a & S & G)
    table("released validation, agreeing", a & S & G)
    table("our validation, all", ours)
    both = ours & a & S
    table("held out by beta0 and released", both)
    table("held out by all probes", both & G)
    u, inv = np.unique(pr[both], return_inverse=True)
    where = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
    b, r, t = P["beta0"][both], P["released"][both], y[both]
    rng, out = np.random.default_rng(0), []
    for _ in range(500):
        i = np.concatenate([where[j] for j in rng.integers(0, len(u), len(u))])
        out.append((spearmanr(b[i], t[i])[0] - spearmanr(r[i], t[i])[0], (abs(b[i] - t[i]) - abs(r[i] - t[i])).mean()))
    print("beta0 - released: rho %+.4f, MAE %+.4f; 95%% prompt bootstrap" % (spearmanr(b, t)[0] - spearmanr(r, t)[0], (abs(b - t) - abs(r - t)).mean()), np.percentile(out, [2.5, 97.5], axis=0).round(4).tolist())
    zone = lambda s: np.where(s > 3, 2, ((s >= .5) & (s < 3)).astype(int))  # noqa: E731
    print("score agreement: rho %.4f, same zone %.2f%%" % (spearmanr(b, r)[0], 100 * (zone(b) == zone(r)).mean()))
    for k in ("beta0", "released"):
        p = P[k][both]; print(k, "risk recall %.2f%% false risk %.2f%%" % (100 * (p > 3)[t > 3].mean(), 100 * (p > 3)[t <= 3].mean()))
