"""Reduction check: with server 2 disabled, the switching-plane rule
argmin_i (w_i n_i + c_i) (ties to the faster server) is the manuscript's
two-parameter curve rule n0 >= a n1 + b, with (w1, c1) = (a, b - 1) for
integer a, b. Also re-runs the manuscript's search ranges at N = 60."""
import numpy as np, time
from plane3 import *
from sor3 import stationary_sor
r=0.2; rho=0.8; N=48; lam=rho*(1.0+r); g=make_cost2(N)
opt2=solve2(N,lam,1.0,r,g,tol=1e-10)[0]
mu3=(1.0,r,0.25); BIG=1e9
worst=0; rows=[]
for a in (2,3,4,5,6):
    for b in (0,1,2,3,4,6):
        e2=solve2(N,lam,1.0,r,g,A=policy_sw2(N,a,b),tol=1e-10)[0]
        A3=pol_plane3(N,a,b-1,BIG,BIG); assert not (A3==2).any()
        pi,e3,sw,res=stationary_sor(N,lam,mu3,A3,omega=1.3,tol=1e-10,max_sweeps=4000)
        if res>=1e-10: pi,e3,sw,res=stationary_sor(N,lam,mu3,A3,omega=1.0,tol=1e-10,max_sweeps=30000)
        worst=max(worst,abs(e2-e3)); rows.append((a,b,e2,e3))
        print(f"({a},{b}) curve {e2:.8f}  plane {e3:.8f}  |diff| {abs(e2-e3):.1e}")
best=min(rows,key=lambda x:x[2])
print(f"max |diff| {worst:.1e}; best pair ({best[0]},{best[1]}) gap {gap(best[2],opt2):.3f}% at N={N}")
N=60; g=make_cost2(N); opt2=solve2(N,lam,1.0,r,g,tol=1e-10)[0]; bestv=None
for a in np.arange(1,6.01,0.5):
    for b in range(0,16):
        e=solve2(N,lam,1.0,r,g,A=policy_sw2(N,a,b),tol=1e-9)[0]
        if bestv is None or e<bestv[0]: bestv=(e,a,b)
print(f"N=60 search: best (a,b)=({bestv[1]},{bestv[2]}) gap={gap(bestv[0],opt2):.4f}%")
