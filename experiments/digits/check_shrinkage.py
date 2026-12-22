import numpy as np
g=np.random.default_rng(1)
for Deff_spec,r in [(np.ones(2000),2),(np.ones(50),2),(np.ones(5),2),(1/np.arange(1,2001)**1.0,2),(np.ones(5),8)]:
    s=Deff_spec/Deff_spec.sum(); D=len(s); mu=np.zeros(D); mu[0]=1.; De=1/(s**2).sum(); T=20000 if D<100 else 3000
    a=mu+g.standard_normal((T,r,D))*np.sqrt(s*4) if D<100 else np.concatenate([mu+g.standard_normal((500,r,D))*np.sqrt(s*4) for _ in range(T//500)])
    A=a.mean(1); tr=((a-A[:,None])**2).sum((1,2))/(r-1); q=(A**2).sum(1)
    ls=np.linspace(0,1.2,121); m=[((q-l*tr/r-1)**2).mean() for l in ls]; print(round(De,1),r,'best',ls[np.argmin(m)],'formula',round(1/(1+2/((r-1)*De)),3))
