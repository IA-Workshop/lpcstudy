import numpy as np, itertools
def feats(Y, m):
    # Y: (n,k) taps in [-1,1]; constant + monomials up to degree m
    n,k=Y.shape; cols=[np.ones(n)]
    for d in range(1,m+1):
        for c in itertools.combinations_with_replacement(range(k),d):
            cols.append(np.prod(Y[:,c],axis=1))
    return np.stack(cols,1)
def fit(F,t,alpha):
    n=F.shape[0]; U,s,Vt=np.linalg.svd(F,full_matrices=False)
    return Vt.T@((s/(s**2+n*alpha))*(U.T@t)), s[0]/s[-1]
for N in (40,100,300,1000):
    y=np.zeros(N); y[0]=1.0; y[1]=0.5
    for t in range(1,N-1): y[t+1]=1.6*y[t]-0.8*y[t-1]
    lo,hi=y.min(),y.max(); r=2*(y-lo)/(hi-lo)-1
    Y=np.stack([r[1:-1],r[:-2]],1); F=feats(Y,2); tgt=r[2:]-r[1:-1]
    w,c=fit(F,tgt,1e-14)
    # undo rescale: r = a y + b ; r_{t+1}=r_t+w.F -> linear in y. true in r-units: r_{t+1} = 1.6 r_t -0.8 r_{t-1} + b(1-1.6+0.8)
    a=2/(hi-lo); b=-2*lo/(hi-lo)-1
    true=np.array([0.2*b, 0.6, -0.8, 0,0,0])
    print(f"N={N} cond(F)={c:.1e} max|w-true|={np.abs(w-true).max():.1e}")
# Henon
for N in (100,1000):
    y=np.zeros(N); y[0]=0.1;y[1]=0.1
    for t in range(1,N-1): y[t+1]=1-1.4*y[t]**2+0.3*y[t-1]
    y=y[50:]
    Y=np.stack([y[1:-1],y[:-2]],1); F=feats(Y,2); tgt=y[2:]
    w,c=fit(F,tgt,0.0 if False else 1e-16)
    true=np.zeros(6); true[0]=1; true[2]=0.3; true[3]=-1.4
    err=np.abs(w-true).max()
    # rollout 10 steps from several starts with fitted map vs true map
    worst=0
    for s0 in range(0,len(y)-12,5):
        a,b=y[s0+1],y[s0]; ah,bh=a,b
        for k in range(10):
            a,b=1-1.4*a*a+0.3*b,a
            f=feats(np.array([[ah,bh]]),2)[0]; ah,bh=f@w,ah
        worst=max(worst,abs(a-ah))
    print(f"Henon N={N} cond={c:.1e} coef err={err:.1e} worst 10-step rollout err={worst:.1e}")
