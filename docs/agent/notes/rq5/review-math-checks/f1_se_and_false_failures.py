import numpy as np
from math import erf,sqrt
rng=np.random.default_rng(3)
def macro(y,p,K=4):
    f=[]
    for c in range(K):
        tp=((p==c)&(y==c)).sum(); fp=((p==c)&(y!=c)).sum(); fn=((p!=c)&(y==c)).sum()
        f.append(0 if tp==0 else 2*tp/(2*tp+fp+fn))
    return np.mean(f)
for counts in ([50,50,50,50],[50,50,50,1000],[500,500,500,500]):
    y=np.repeat(np.arange(4),counts)
    for acc in (0.5,0.7):
        m=[];d=[]
        for r in range(4000):
            keep=rng.random(y.size)<acc
            p1=np.where(keep,y,rng.integers(0,4,y.size))
            keep2=rng.random(y.size)<acc-0.05
            # paired: share the randomness partly
            p2=np.where(keep2,y,rng.integers(0,4,y.size))
            m.append(macro(y,p1)); d.append(macro(y,p1)-macro(y,p2))
        print(counts,acc,"SD macroF1=%.3f SD dF1(indep preds)=%.3f"%(np.std(m),np.std(d)))
# false failures from noise alone
def pz(x): return 1-erf(x/sqrt(2))
for rho in (0.01,0.02,0.05):
    for th in (0.1,0.2,0.3):
        for s in (1.0,sqrt(2)):
            p=pz(th/(s*rho)); print(f"rho={rho} theta={th} sd={s:.2f}rho per-step P={p:.1e} 30-step union<= {min(1,30*p):.1e}")
