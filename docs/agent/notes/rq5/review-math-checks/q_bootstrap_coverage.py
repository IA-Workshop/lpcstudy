import numpy as np
rng=np.random.default_rng(1)
S,n,blk=5,1000,5
sig=np.sqrt(np.log(1+2.5**2)); rho=0.5; phi=0.3; cap=100.0
def draw(size_s, mu_a):
    za=np.empty((size_s,n)); zb=np.empty((size_s,n))
    e1=rng.standard_normal((size_s,n)); e2=rng.standard_normal((size_s,n))
    u=e1; v=rho*e1+np.sqrt(1-rho**2)*e2
    za[:,0]=u[:,0]; zb[:,0]=v[:,0]
    for t in range(1,n):
        za[:,t]=phi*za[:,t-1]+np.sqrt(1-phi**2)*u[:,t]
        zb[:,t]=phi*zb[:,t-1]+np.sqrt(1-phi**2)*v[:,t]
    a=np.minimum(np.exp(mu_a+sig*za-sig**2/2),cap); b=np.minimum(np.exp(sig*zb-sig**2/2),cap)
    return a,b
# choose scale so mean b ~ 1 (NMSE units); true capped Q via big MC
mu_a=np.log(1.15)
a,b=draw(400,mu_a); Qtrue=a.mean()/b.mean()
print("true capped Q ~",Qtrue, "(target 1.15 before cap)")
R,B=300,1000; cover=0
nb=n//blk
for r in range(R):
    a,b=draw(S,mu_a)
    ca=np.cumsum(np.pad(a,((0,0),(1,0))),1); cb=np.cumsum(np.pad(b,((0,0),(1,0))),1)
    bsa=ca[:,blk:]-ca[:,:-blk]; bsb=cb[:,blk:]-cb[:,:-blk]
    st=rng.integers(0,n-blk+1,size=(B,S,nb))
    SA=np.take_along_axis(np.broadcast_to(bsa,(B,S,n-blk+1)),st,2).sum((1,2))
    SB=np.take_along_axis(np.broadcast_to(bsb,(B,S,n-blk+1)),st,2).sum((1,2))
    U=np.quantile(SA/SB,0.95)
    cover+= U>=Qtrue
print(f"coverage {cover/R:.3f} +- {np.sqrt(0.95*0.05/R):.3f} (R={R},B={B})")
