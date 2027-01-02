import numpy as np, torch
from paths import VALIDATION
from multiprocessing import Pool
z=np.load(VALIDATION)
idx=z["index"]; o=np.argsort(idx); idx=idx[o]; e0=np.abs(z["released"][o].astype(float)-z["target"][o])
Ms=[1000,3000,10000,30000]; c=np.searchsorted(idx,Ms); idx=idx[:c[-1]]; e=e0[:c[-1]].copy(); r=idx%10
for k in range(10): e[r==k]-=e[r==k].mean()
def mask(n):
    p=torch.randperm(n,generator=torch.Generator().manual_seed(42)); m=torch.zeros(n,dtype=torch.bool); m[p[n-int(n*.2):]]=True; return m.numpy()[idx]
def zs(a,x): return [ (x[:k][a[:k]].mean()-x[:k][~a[:k]].mean())/(x[:k].std()*np.sqrt(1/a[:k].sum()+1/(~a[:k]).sum())) for k in c]
# planted control: pretend true n=PL, add an error gap of 0.4 nats on its validation rows
PL=2070010; rows1k=None
def f(n):
    torch.set_num_threads(1); a=mask(n); return n,zs(a,e),zs(a,E2)
E2=e+.4*mask(PL)
if __name__=="__main__":
    ns=list(range(667000,716000,10))+list(range(2053000,2094500,10))
    with Pool(6) as P: R=P.map(f,ns,chunksize=40)
    N=np.array([x[0] for x in R])
    for nm,j in(("released",1),("planted control n=%d gap .4"%PL,2)):
        A=np.array([x[j] for x in R]); print(nm)
        for q,M in enumerate(Ms):
            t=np.argsort(-A[:,q])[:3]; print("  index<",M,"rows",c[q],"sd %.2f"%A[:,q].std(),[(int(N[i]),round(A[i,q],2)) for i in t],"| at n=2073480: %.2f"%A[N==2073480][0,q])
    print("tests",len(N))
