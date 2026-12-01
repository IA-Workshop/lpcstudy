import numpy as np
rng=np.random.default_rng(2)
M,G,R=800,8,2000
def wstar(EC,EP,C):
    k=EC+EP-2*C; return np.clip((EP-C)/k,0,1), (EP-C)/k
def run(u, clip=True):
    # e_C, e_P zero-mean Gaussian: choose var C=1, cov c so that u=(EP-C)/(EC+EP-2C)
    EC=1.0; EP=1.0+0.0; # pick EP and C to give u
    # solve with EC=1, C=0.3: u=(EP-0.3)/(1+EP-0.6) -> EP=(0.3+u*0.4)/(1-u)
    Cc=0.3; EP=(Cc+u*(1-2*Cc))/(1-u)
    L=np.linalg.cholesky(np.array([[EC,Cc],[Cc,EP]]))
    z=rng.standard_normal((R,M,2))@L.T
    ec,ep=z[...,0],z[...,1]
    gc=(ec**2).reshape(R,G,-1).mean(2); gp=(ep**2).reshape(R,G,-1).mean(2); gx=(ec*ep).reshape(R,G,-1).mean(2)
    w,uu=wstar(gc.mean(1),gp.mean(1),gx.mean(1))
    loo=lambda a:(a.sum(1,keepdims=True)-a)/(G-1)
    wj,uj=wstar(loo(gc),loo(gp),loo(gx))
    t= wj if clip else uj
    se=np.sqrt((G-1)/G*((t-t.mean(1,keepdims=True))**2).sum(1))
    est= w if clip else uu
    zero=(se==0).mean()
    return np.sqrt((se**2).mean())/est.std(), zero, (est==0).mean()
for u in (0.4,0.1,0.03,0.0,-0.03):
    r,z,atb=run(u)
    print(f"u={u:5.2f} clipped: RMS SE_J/SD={r:.3f}  share SE_J=0: {z:.2f}  share w=0: {atb:.2f}")
r,_,_=run(0.4,clip=False); print("u=0.4 unclipped",round(r,3))
