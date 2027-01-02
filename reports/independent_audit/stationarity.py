import numpy as np, json
from paths import RECEIPT, VALIDATION
from scipy.stats import spearmanr
z=np.load(VALIDATION)
y=z["target"].astype(float); P={k:z[k].astype(float) for k in("grouped","official","released")}
idx=z["index"]; pr=z["prompt"]; g=z["group"]
val=json.load(open(RECEIPT))
print({k:(v if not isinstance(v,(list,dict)) or len(str(v))<700 else type(v)) for k,v in val.items()})
gv=np.isin(g,val["validation_groups"])
import torch
n=2073480; off=np.zeros(n,bool); off[torch.randperm(n,generator=torch.Generator().manual_seed(42))[-int(n*.2):].numpy()]=True
ov=off[idx]; print("partition sizes",gv.sum(),ov.sum(),(gv&ov).sum())
psi=lambda e:np.clip(e,-1,1)
hub=lambda e:np.where(abs(e)<=1,.5*e*e,abs(e)-.5)
rng=np.random.default_rng(0)
# batches are drawn from whole-group validation rows: unbiased sample of candidate population
R=np.where(gv)[0]; 
def batches(nb=800):
    for _ in range(nb): yield rng.choice(R,512,replace=False)
B=list(batches())
def w(t,b):
    a=b*np.maximum(t,0); a=np.exp(a-a.max()); return a/a.sum()
print("\n== target stats",np.percentile(y[R],[0,1,5,25,50,75,95,99,100]).round(3),"mean",y[R].mean(),"sd",y[R].std())
print("== effective batch / max share")
for b in (0,.05,.1,.25,.5,1,2):
    W=[w(y[i],b) for i in B]; print(b,"ESS %.2f max %.4f weight on y>3 %.5f"%(np.mean([1/(q**2).sum() for q in W]),np.mean([q.max() for q in W]),np.mean([q[y[i]>3].sum() for q,i in zip(W,B)])))
print("\n== stationarity S(beta)=E_batch sum p_i*clip(pred-y): 0 if head is optimal (in bias) for that beta. and loss, and best shift")
for b in (0,.05,.1,.25,.5,1,2):
    row=[]
    for k,p in P.items():
        v=np.array([(w(y[i],b)*psi(p[i]-y[i])).sum() for i in B]); L=np.mean([(w(y[i],b)*hub(p[i]-y[i])).sum() for i in B])
        # shift c minimising weighted loss
        lo,hi=-30,30
        WW=np.concatenate([w(y[i],b) for i in B]); E=np.concatenate([p[i]-y[i] for i in B])
        for _ in range(40):
            m=(lo+hi)/2
            if (WW*psi(E+m)).sum()>0: hi=m
            else: lo=m
        row.append(f"{k}: S={v.mean():+.3f}±{v.std()/len(v)**.5:.3f} L={L:.3f} c*={m:+.2f}")
    print(b," | ".join(row))
print("\n== in-step softmax weighting (K=10), beta=2 and 1")
# full steps only from grouped validation rows
I=R[np.argsort(idx[R])].reshape(-1,10); assert (idx[I][:,0]%10==0).all() and (np.diff(idx[I],axis=1)==1).all()
for b in (0,.5,1,2):
    a=b*np.maximum(y[I],0); q=np.exp(a-a.max(1,keepdims=True)); q/=q.sum(1,keepdims=True)
    print(b,{k:round(float((q*psi(p[I]-y[I])).sum(1).mean()),3) for k,p in P.items()})
for name,wf in {"1+2*y+":1+2*np.maximum(y,0),"1+2*[y>3]":1+2*(y>3)}.items():
    print(name,{k:round(float((wf[R]*psi(p[R]-y[R])).sum()/wf[R].sum()),3) for k,p in P.items()})
print("\n== calibration: OLS target~pred, conditional residual by prediction decile (released)")
for k,p in P.items():
    s,c=np.polyfit(p[R],y[R],1); print(k,"slope %.3f int %.3f sd(pred) %.3f"%(s,c,p[R].std()))
q=np.quantile(P["released"][R],np.linspace(0,1,11)); d=np.clip(np.searchsorted(q,P["released"][R])-1,0,9)
print([ (round(P["released"][R][d==j].mean(),2),round((P["released"]-y)[R][d==j].mean(),2)) for j in range(10)])
print("\n== membership: released by prompt id block (full grouped-val steps)")
for lo in range(0,3000,500):
    m=R[(pr[R]>=lo)&(pr[R]<lo+500)]; print(lo,len(m),{k:round(spearmanr(p[m],y[m])[0],4) for k,p in P.items()},"released MAE %.3f bias %.3f"%(abs(P["released"][m]-y[m]).mean(),(P["released"]-y)[m].mean()))
for lo,hi in((0,1000),(1000,3000)):
    m=R[(pr[R]>=lo)&(pr[R]<hi)]; print(lo,hi,round(spearmanr(P["released"][m],y[m])[0],4))
    m=np.where(ov&(pr>=lo)&(pr<hi))[0]; print("  official-val rows",len(m),round(spearmanr(P["released"][m],y[m])[0],4),"MAE",abs(P["released"][m]-y[m]).mean().round(4))
print("== seen/unseen under our index seed-42 split (same groups)")
for nm,m in(("official-val rows",gv&ov),("official-train rows",gv&~ov)):
    print(nm,{k:(round(spearmanr(p[m],y[m])[0],4),round(abs(p[m]-y[m]).mean(),4),round((p-y)[m].mean(),4)) for k,p in P.items()})
print("\n== zone table on grouped-val (real rows, pred cols) released; zone agreement, risk FP")
Z=lambda s:(s>=.5).astype(int)+(s>=3)
for k,p in P.items():
    T=np.array([[((Z(y[R])==i)&(Z(p[R])==j)).sum() for j in range(3)] for i in range(3)]); print(k,T.tolist(),"agree %.4f riskFP %.4f"%(np.trace(T)/T.sum(),T[:2,2].sum()/T[:2].sum()))
print("\n== rank structure")
rk=idx%10
print("target mean by rank",[round(y[R][rk[R]==r].mean(),2) for r in range(10)])
base=np.array([y[~gv&(rk==r)].mean() for r in range(10)])[rk]
print("rank-only rho",spearmanr(base[R],y[R])[0], "released within-step rho",np.nanmean([spearmanr(a,b)[0] for a,b in zip(P["released"][I[:6000]],y[I[:6000]])]), {k:np.nanmean([spearmanr(a,b)[0] for a,b in zip(P[k][I[:6000]],y[I[:6000]])]).round(3) for k in("grouped","official")})
res=(y-P["released"])[R]; print("released residual var",res.var(),"beta*var",2*res.var())
ss=(y[I]-y[I].mean(1,keepdims=True)).var(); print("within-step target var",ss,"between",y[I].mean(1).var())
