"""per-shot amplitude of the 4 kHz light line vs energies, 8 um box. Needs RUNS/tempscan/vvs.npz from vortex_vs_sound.py."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS
os.chdir(RUNS + "/tempscan")
import numpy as np, h5py, glob
from scipy.signal import butter, sosfiltfilt, hilbert, welch, detrend
d=np.load('vvs.npz'); t=d['t']; Ei=d['Ei_s']; Ec=d['Ec_s']; nv=d['nv']; N=d['N']
paths=sorted(glob.glob('states/T20/s*/*.hdf5'))
sos=butter(4,[3e3,5.5e3],btype='band',fs=1e6,output='sos')
A2=[]; LV=[]; F=[]
for p in paths:
    with h5py.File(p) as f: L=np.abs(f['cavity/alpha_post_quench'][:])**2
    env=np.abs(hilbert(sosfiltfilt(sos,L)))**2/2       # mean-square of the 4 kHz ringing (photons^2)
    idx=np.round(t*1e3).astype(int).clip(0,len(L)-1)
    A2.append([env[max(0,i-250):i+250].mean() for i in idx]); LV.append([L[max(0,i-250):i+250].mean() for i in idx])
    fr,pp=welch(detrend(L[6500:20500]),fs=1e6,nperseg=4000); k=(fr>2e3)&(fr<7e3); F.append(fr[k][np.argmax(pp[k])])
A2=np.array(A2); LV=np.array(LV)/(N/N.mean(0))**2
print(f"peak frequency 6.5-20.5 ms: {np.mean(F)/1e3:.2f} +- {np.std(F)/1e3:.2f} kHz")
print(" t   <light>  rms4k(ph)  <Ei_s>  <nv>")
for x in [2,2.5,3,4,5,6,8,10,12,15,20,25]:
    i=np.argmin(abs(t-x)); print(f"{x:4.1f} {LV[:,i].mean():7.2f} {np.sqrt(A2[:,i].mean()):8.2f} {Ei[:,i].mean():7.3f} {nv[:,i].mean():5.2f}")
print("\ncross-run: light level (0.5 ms avg) = c + a*Ei_s + b*Ec_s + g*A2(4kHz)")
print(" t    R2   partial-corr: Ei   Ec   A2      a*<Ei>  g*<A2>")
for x in [2.5,3,4,5,6,8,10,12,15]:
    i=np.argmin(abs(t-x)); y=LV[:,i]; Z=[Ei[:,i],Ec[:,i],A2[:,i]]; X=np.c_[np.ones(len(y)),*Z]
    c=np.linalg.lstsq(X,y,rcond=None)[0]; r2=1-((y-X@c)**2).sum()/((y-y.mean())**2).sum()
    pc=[]
    for j in range(3):
        o=[Z[m] for m in range(3) if m!=j]; Xo=np.c_[np.ones(len(y)),*o]
        ry=y-Xo@np.linalg.lstsq(Xo,y,rcond=None)[0]; rz=Z[j]-Xo@np.linalg.lstsq(Xo,Z[j],rcond=None)[0]; pc.append(np.corrcoef(ry,rz)[0,1])
    print(f"{x:4.1f} {r2:5.2f}   {pc[0]:5.2f} {pc[1]:5.2f} {pc[2]:5.2f}    {c[1]*Ei[:,i].mean():6.2f} {c[3]*A2[:,i].mean():6.2f}")
# does the ringing decay faster when vortices are present?
k=(t>=6)&(t<=20); lo=[];hi=[]
for r in range(len(A2)):
    s=np.polyfit(t[k],np.log(A2[r,k]),1)[0]; (hi if nv[r,(t>=6)&(t<=12)].mean()>0.3 else lo).append(s)
print(f"\n4 kHz energy decay rate 6-20 ms: runs with vortices left at 6-12 ms {-np.mean(hi):.3f}/ms (n={len(hi)}), vortex-free {-np.mean(lo):.3f}/ms (n={len(lo)})  [+- {np.std(hi)/np.sqrt(len(hi)):.3f}, {np.std(lo)/np.sqrt(len(lo)):.3f}]")
np.savez('vvs_amp.npz',A2=A2,LV=LV)
