import numpy as np, torch, json, sys
from paths import ALIGN, RECEIPT, VALIDATION
from scipy.stats import spearmanr
z=np.load(VALIDATION); val=json.load(open(RECEIPT))
g=np.isin(z["group"],val["validation_groups"]); idx=z["index"]; o=np.argsort(idx); idx=idx[o]; G=g[o]
y=z["target"][o].astype(float); R=z["released"][o].astype(float); pr=z["prompt"][o]
e=np.abs(R-y); r=idx%10
for k in range(10): e[r==k]-=e[r==k].mean()
D=np.arange(-3000,3010,10); NP=3000
def run(n,name,rows,fit=None):
    """Viterbi over prompts; state=row offset; constant-gap Gaussian score. Only rows in `rows` used for fitting."""
    p=torch.randperm(n,generator=torch.Generator().manual_seed(42)); m=np.zeros(n+20000,bool); m[p[n-int(n*.2):].numpy()]=True
    s2=e.var(); gap=.4
    ll=np.zeros((NP,len(D)))
    x=(gap*(e-e.mean()))/s2
    for j,d in enumerate(D):
        a=m[np.clip(idx+d,0,None)]; t=np.where(a,x*.8-(gap*.8)**2/2/s2,-x*.2-(gap*.2)**2/2/s2)
        ll[:,j]=np.bincount(pr[rows],t[rows],NP)
    sw=np.log(1e-4); S=ll[0].copy(); bp=np.zeros((NP,len(D)),int)
    for i in range(1,NP):
        b=S.argmax(); stay=S>=S[b]+sw; bp[i]=np.where(stay,np.arange(len(D)),b); S=np.where(stay,S,S[b]+sw)+ll[i]
    path=[S.argmax()]
    for i in range(NP-1,0,-1): path.append(bp[i][path[-1]])
    path=D[np.array(path[::-1])]; a=m[np.clip(idx+path[pr],0,None)]
    print(f"\n{name}: n={n} fit on {rows.sum()} rows; total log-lik {S.max():.1f}; #offset changes {(np.diff(path)!=0).sum()}; first/last offsets {path[:3]} {path[-60::6]} final {path[-1]} (expected {n-2073480})")
    return path,a
def rep(a,rows,t):
    for nm,q in((t+" author-VAL",rows&a),(t+" author-TRAIN",rows&~a)):
        d=R[q]-y[q]; print("  ",nm,q.sum(),"frac %.4f rho %.4f MAE %.4f mean-res %+.4f S0=%+.4f"%(q.sum()/rows.sum(),spearmanr(R[q],y[q])[0],abs(d).mean(),d.mean(),np.clip(d,-1,1).mean()))
which=sys.argv[1]
if which=="main":
    path,a=run(2073780,"grouped prompts only",G); rep(a,G,"grouped rows")
    # cross-fit: offsets learnt on even steps, gap evaluated on odd steps (no selection bias)
    ev=(idx//10)%2==0
    path,a=run(2073780,"fit even steps",G&ev); rep(a,G&~ev,"HELD-OUT odd steps")
    ALIGN.parent.mkdir(parents=True,exist_ok=True); np.savez(ALIGN,path=path)
    q=G&~ev; A=a[q]; E=e[q]; print("   held-out z for |err| gap: %.1f"%((E[A].mean()-E[~A].mean())/(E.std()*np.sqrt(1/A.sum()+1/(~A).sum()))))
    print("   all rows together (val+train) rho %.4f"%spearmanr(R[G],y[G])[0])
else:
    ev=(idx//10)%2==0
    for n in (2073480,2070010,2073770,2073790,2080000):
        path,a=run(n,"CONTROL fit even",G&ev); q=G&~ev; A=a[q]; E=e[q]; print("   held-out z %.1f"%((E[A].mean()-E[~A].mean())/(E.std()*np.sqrt(1/A.sum()+1/(~A).sum()))))
