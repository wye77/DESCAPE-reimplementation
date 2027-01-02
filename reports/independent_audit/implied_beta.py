import numpy as np, torch, json
from paths import ALIGN, RECEIPT, VALIDATION
from scipy.stats import spearmanr
z=np.load(VALIDATION); val=json.load(open(RECEIPT))
path=np.load(ALIGN)["path"]
G=np.isin(z["group"],val["validation_groups"]); idx=z["index"]; pr=z["prompt"]; y=z["target"].astype(float); P={k:z[k].astype(float) for k in("grouped","official","released")}; R=P["released"]
n=2073780; p=torch.randperm(n,generator=torch.Generator().manual_seed(42)); m=np.zeros(n+20000,bool); m[p[n-int(n*.2):].numpy()]=True
print("last grouped prompt",pr[G].max(),"rows after it in collection",2073480-idx[G].max()-1)
e=np.abs(R-y); 
for lo in (2960,2975,2985,2992):
    q=pr>=lo; v=[]
    for d in range(200,521,10):
        a=m[idx[q]+d]; x=e[q]; v.append((round((x[a].mean()-x[~a].mean())/(x.std()*np.sqrt(1/a.sum()+1/(~a).sum())),1),d))
    print("prompts>=",lo,q.sum(),"rows best",sorted(v)[::-1][:3],"| at 300:",[t for t in v if t[1]==300])
# refit using full-fit path (rerun quickly, saved path is the cross-fit one)
import subprocess
a=m[np.clip(idx+path[pr],0,None)]
# beta root on author-train rows with prompt bootstrap
T=np.where(G&~a)[0]; rng=np.random.default_rng(0)
def w(t,b): q=b*np.maximum(t,0); q=np.exp(q-q.max(1,keepdims=True)); return q/q.sum(1,keepdims=True)
def S(b,I,f=R): return (w(y[I],b)*np.clip(f[I]-y[I],-1,1)).sum(1).mean()
def root(I):
    lo,hi=-.2,.5
    for _ in range(25):
        c=(lo+hi)/2
        if S(c,I)>0: lo=c
        else: hi=c
    return c
by=[T[pr[T]==u] for u in np.unique(pr[T])]; ro=[]
for _ in range(40):
    pool=np.concatenate([by[i] for i in rng.integers(0,len(by),len(by))]); ro.append(root(pool[rng.integers(0,len(pool),(250,512))]))
print("author-TRAIN rows: implied beta root mean %.4f, prompt-bootstrap 95%% [%.4f, %.4f]"%(np.mean(ro),*np.percentile(ro,[2.5,97.5])))
I=T[rng.integers(0,len(T),(600,512))]; print("S(beta) on author-TRAIN:",{b:round(S(b,I),3) for b in(0,.05,.1,.25,.5,1,2)})
# same test for our official-split head on ITS training rows
off=np.zeros(2073480,bool); off[torch.randperm(2073480,generator=torch.Generator().manual_seed(42))[-414696:].numpy()]=True
T2=np.where(G&~off[idx])[0]; I=T2[rng.integers(0,len(T2),(600,512))]; print("S(beta) our official-split head on its TRAIN rows:",{b:round(S(b,I,P["official"]),3) for b in(0,.5,1,2)})
# within-step rho on author val/ train
