"""Three heads on candidates that each head held out of its own training (run split_recovery.py main first)."""
import numpy as np, torch, json
from paths import ALIGN, RECEIPT, VALIDATION
from scipy.stats import spearmanr
z=np.load(VALIDATION); val=json.load(open(RECEIPT))
path=np.load(ALIGN)["path"]; idx=z["index"]; y=z["target"].astype(float); G=np.isin(z["group"],val["validation_groups"])
def m(n):
    p=torch.randperm(n,generator=torch.Generator().manual_seed(42)); a=np.zeros(n+20000,bool); a[p[n-int(n*.2):].numpy()]=True; return a
auth=m(2073780)[np.clip(idx+path[z["prompt"]],0,None)]; ours=m(2073480)[idx]; sh=G&ours
print("84,978-row table: share in authors' training split %.3f"%(~auth[sh]).mean()); q=sh&auth
for k in("grouped","official","released"):
    p=z[k][q].astype(float); print(k,q.sum(),"rho %.4f bias %+.3f MAE %.3f risk%% %.2f bonus%% %.2f"%(spearmanr(p,y[q])[0],(p-y[q]).mean(),abs(p-y[q]).mean(),100*(p>3).mean(),100*((p>=.5)&(p<3)).mean()))
