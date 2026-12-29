"""cross-run regression of the light on vortex (Ei) and sound (Ec) energy, 8 um box. Needs RUNS/tempscan/vvs.npz from vortex_vs_sound.py."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS
os.chdir(RUNS + "/tempscan")
import numpy as np, h5py, glob
d=np.load('vvs.npz'); t=d['t']; L=d['light']; Ei=d['Ei_s']; Ec=d['Ec_s']; nv=d['nv']; N=d['N']
Ln = L/ (N/N.mean(0))**2   # remove atom-number differences between runs (light ~ N^2)
print("cross-run regression at each time: light_i = c + a*Ei_i + b*Ec_i   (coarse-grained energies, nK/atom)")
print(" t(ms)  <light>  <Ei>   <Ec>   a(ph/nK)   b(ph/nK)   R2   R2_Ei_only R2_Ec_only  corr(Ei,Ec)  a<Ei>  b<Ec>")
for x in [2.0,2.5,3,3.5,4,5,6,7,8,10,12,15]:
    i=np.argmin(abs(t-x)); y=Ln[:,i]; X=np.c_[np.ones(len(y)),Ei[:,i],Ec[:,i]]
    c,res,_,_=np.linalg.lstsq(X,y,rcond=None); r2=1-((y-X@c)**2).sum()/((y-y.mean())**2).sum()
    r2a=np.corrcoef(y,Ei[:,i])[0,1]**2; r2b=np.corrcoef(y,Ec[:,i])[0,1]**2
    print(f"{x:5.1f} {y.mean():7.2f} {Ei[:,i].mean():6.3f} {Ec[:,i].mean():6.3f} {c[1]:9.2f} {c[2]:9.2f} {r2:6.2f} {r2a:8.2f} {r2b:9.2f} {np.corrcoef(Ei[:,i],Ec[:,i])[0,1]:9.2f}  {c[1]*Ei[:,i].mean():6.2f} {c[2]*Ec[:,i].mean():6.2f}")
# pooled fit over 2.5-15 ms with a common smooth baseline (atom-loss drift) : light = base(t) + a Ei + b Ec
k=(t>=2.5)&(t<=15); tt=np.tile(t[k],(len(L),1)).ravel()
X=np.c_[np.ones(tt.size), tt, tt**2, Ei[:,k].ravel(), Ec[:,k].ravel()]; y=Ln[:,k].ravel()
c=np.linalg.lstsq(X,y,rcond=None)[0]
print(f"\npooled 2.5-15 ms: a={c[3]:.2f} ph/nK (vortex), b={c[4]:.2f} ph/nK (sound)")
for x in [2.5,3,4,5,6,8,10]:
    i=np.argmin(abs(t-x)); print(f"  t={x:4.1f}: light excess from vortices {c[3]*Ei[:,i].mean():5.2f}, from sound {c[4]*Ec[:,i].mean():5.2f} photons; <light>-<light@12ms> = {Ln[:,i].mean()-Ln[:,np.argmin(abs(t-12))].mean():5.2f}")
