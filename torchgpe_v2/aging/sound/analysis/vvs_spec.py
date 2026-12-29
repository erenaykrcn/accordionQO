"""spectra of the light in time windows (random 4 kHz line vs phase-locked ringing), 8 um box. Needs RUNS/tempscan/vvs.npz from vortex_vs_sound.py."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS
os.chdir(RUNS + "/tempscan")
import numpy as np, h5py, glob
from scipy.signal import welch, detrend
d=np.load('vvs.npz'); t=d['t']; Ec=d['Ec_s']; Ei=d['Ei_s']
paths=sorted(glob.glob('states/T20/s*/*.hdf5'))
wins=[(2.5,6.5),(6.5,10.5),(10.5,14.5),(16,20)]
P={w:[] for w in wins}; Ps={w:[] for w in wins}
rng=np.random.default_rng(0); eff=0.07; rate=131.9e-3  # clicks per us per photon at 7%
for p in paths:
    with h5py.File(p) as f: L=np.abs(f['cavity/alpha_post_quench'][:])**2
    for w in wins:
        y=L[int(w[0]*1e3):int(w[1]*1e3)]
        fr,pp=welch(detrend(y),fs=1e6,nperseg=1000,noverlap=500); P[w].append(pp)
        c=rng.poisson(y*rate)/rate                    # photon-counted version
        fr,pp=welch(detrend(c),fs=1e6,nperseg=1000,noverlap=500); Ps[w].append(pp)
fr=fr/1e3  # kHz
print("ensemble-mean light PSD (photons^2/kHz), noiseless | counted at 7%")
print(" f(kHz) "+"  ".join(f"{w[0]}-{w[1]}ms".rjust(18) for w in wins))
for i in range(1,26):
    print(f"{fr[i]:6.1f} "+"  ".join(f"{np.mean(P[w],0)[i]*1e3:8.3f} {np.mean(Ps[w],0)[i]*1e3:8.3f}" for w in wins))
print(f"shot-noise floor (white) ~ {np.mean(Ps[wins[1]],0)[200:400].mean()*1e3:.3f}")
# per run: band power 1-8 kHz vs sound energy in the window
for w in wins:
    k=(t>=w[0])&(t<=w[1]); bp=np.array([pp[(fr>=1)&(fr<=8)].sum() for pp in P[w]]); bps=np.array([pp[(fr>=1)&(fr<=8)].sum() for pp in Ps[w]])
    ec=Ec[:,k].mean(1); ei=Ei[:,k].mean(1)
    print(f"{w}: corr(band power, Ec)={np.corrcoef(bp,ec)[0,1]:.2f}  corr(band,Ei)={np.corrcoef(bp,ei)[0,1]:.2f} | counted: corr Ec {np.corrcoef(bps,ec)[0,1]:.2f}, Ei {np.corrcoef(bps,ei)[0,1]:.2f};  rms 1-8kHz {np.sqrt(bp.mean()*1):.2f} ph")
np.savez('vvs_spec.npz',fr=fr,**{f"P{w[0]}":np.array(P[w]) for w in wins},**{f"Ps{w[0]}":np.array(Ps[w]) for w in wins})
