import numpy as np
rng=np.random.default_rng(0)
n,p=2000,60
for logk in (4,6,8):
    U,_=np.linalg.qr(rng.standard_normal((n,p))); V,_=np.linalg.qr(rng.standard_normal((p,p)))
    s=np.logspace(0,-logk,p)*np.sqrt(n)
    F=(U*s)@V.T
    y=F@rng.standard_normal(p)+rng.standard_normal(n)  # O(1) residual
    for alpha in (1e-12,1e-8,1e-4):
        Uf,sf,Vt=np.linalg.svd(F,full_matrices=False)
        w_svd=Vt.T@((sf/(sf**2+n*alpha))*(Uf.T@y))
        A=np.vstack([F,np.sqrt(n*alpha)*np.eye(p)]); b=np.concatenate([y,np.zeros(p)])
        w_ls=np.linalg.lstsq(A,b,rcond=None)[0]
        ka=np.linalg.cond(A)
        print(f"cond(F)=1e{logk} alpha={alpha:g} cond(aug)={ka:.1e} relerr={np.linalg.norm(w_svd-w_ls)/np.linalg.norm(w_ls):.1e} kappa^2 eps={ka**2*2.2e-16:.1e}")
