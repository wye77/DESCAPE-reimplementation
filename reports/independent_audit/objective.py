import numpy as np, json
from paths import RECEIPT, VALIDATION
from scipy.stats import spearmanr
z=np.load(VALIDATION); val=json.load(open(RECEIPT))
m=np.isin(z["group"],val["validation_groups"]); y=z["target"][m].astype(float); P={k:z[k][m].astype(float) for k in("grouped","official","released")}
rng=np.random.default_rng(1); 
def w(t,b):
    a=b*np.maximum(t,0); a=np.exp(a-a.max()); return a/a.sum()
half=rng.permutation(len(y)); A,B=half[:len(y)//2],half[len(y)//2:]
def mk(pool,b,nb=800):
    I=np.stack([rng.choice(pool,512,replace=False) for _ in range(nb)]); return I,np.stack([w(y[i],b) for i in I])
hub=lambda e:np.where(abs(e)<=1,.5*e*e,abs(e)-.5)
from scipy.optimize import minimize
for b in (0,.5,1.,2.):
    Ia,Wa=mk(A,b); Ib,Wb=mk(B,b)
    L=lambda f,I,W:(W*hub(f[I]-y[I])).sum(1).mean()
    cs=np.arange(-4,16,.1); best=min(cs,key=lambda c:(Wa*hub(c-y[Ia])).sum(1).mean())
    const=(Wb*hub(best-y[Ib])).sum(1).mean()
    r=P["released"]
    fn=lambda t:(Wa*hub(t[0]+t[1]*r[Ia]-y[Ia])).sum(1).mean()
    o=min((minimize(fn,x0,method="Nelder-Mead") for x0 in([0,1],[5,1],[10,.3])),key=lambda o:o.fun)
    rb=o.x[0]+o.x[1]*r
    print(f"beta={b}: heldout loss const({best:.1f})={const:.3f} grouped={L(P['grouped'],Ib,Wb):.3f} official={L(P['official'],Ib,Wb):.3f} released={L(r,Ib,Wb):.3f} affine(released)={L(rb,Ib,Wb):.3f} coef={o.x.round(2)} bias={np.mean(rb-y):+.2f} rho={spearmanr(rb,y)[0]:.3f} risk%={100*(rb>3).mean():.1f}")
# bootstrap by prompt for stationarity of released
pr=z["prompt"][m]; u=np.unique(pr); psi=np.clip(P["released"]-y,-1,1); s=np.bincount(pr,psi,3000)[u]; n=np.bincount(pr,minlength=3000)[u]
bs=[(lambda i:s[i].sum()/n[i].sum())(rng.integers(0,len(u),len(u))) for _ in range(5000)]; print("released beta=0 stationarity, prompt-cluster 95% CI",np.percentile(bs,[2.5,97.5]).round(4))
