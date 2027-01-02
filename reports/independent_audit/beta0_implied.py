"""Implied beta again, with the corrected alignment and the new Probe as a known beta 0 control. CPU, under a minute."""
import numpy as np
from beta0_clean import D, NP, P, align, even, idx, ours, pr, split, y  # noqa: F401

m = split(2073780)
pe, po = align(m, even, .4), align(m, ~even, .4)
a = np.where(even, m[np.clip(idx + po[pr], 0, None)], m[np.clip(idx + pe[pr], 0, None)])
train = dict(beta0=~ours, beta2_official=~ours, released=~a & (pe == po)[pr])
B = np.array([-.05, -.02, 0, .01, .02, .05, .1, .25, .5, 1, 2])


def score(p, t, rng):
    """Mean over shuffled batches of 512 of sum softmax(beta*relu(t)) * clip(p-t,-1,1), for each beta."""
    o = rng.permutation(len(t))[:len(t) // 512 * 512].reshape(-1, 512)
    t, c = t[o], np.clip(p[o] - t[o], -1, 1)
    r = np.maximum(t, 0)
    out = []
    for b in B:
        w = np.exp(b * r - (b * r).max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
        out.append((w * c).sum(1).mean())
    return np.array(out)


print("beta      ", *("%7.2f" % b for b in B))
for k, q in train.items():
    f = np.mean([score(P[k][q], y[q], np.random.default_rng(s)) for s in range(3)], axis=0)
    print("%-15s" % k, *("%+7.3f" % v for v in f), "n", q.sum())
    u = np.unique(pr[q]); rows = {g: np.where(q & (pr == g))[0] for g in u}
    roots = []
    for s in range(100):
        rng = np.random.default_rng(s); i = np.concatenate([rows[g] for g in rng.choice(u, len(u))])
        g = score(P[k][i], y[i], rng); x = np.where((g[:-1] > 0) & (g[1:] <= 0))[0]
        if len(x): j = x[0]; roots.append(B[j] + (B[j + 1] - B[j]) * g[j] / (g[j] - g[j + 1]))
    if roots: print("   implied beta %.3f, 95%% %.3f to %.3f (%d/100 resamples crossed)" % (np.mean(roots), *np.percentile(roots, [2.5, 97.5]), len(roots)))
