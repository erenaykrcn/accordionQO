import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS
import h5py,glob,numpy as np
def load(cond='R1.8',L=24,T=20):
    rows=[]
    for d in sorted(glob.glob(f'{RUNS}/boxscan/out/L{L}/{cond}/T{T}/s*')):
        fs=sorted(glob.glob(d+'/*.hdf5'))
        if not fs: continue
        try:
            h=h5py.File(fs[-1],'r')
            a=np.abs(h['cavity/alpha_post_quench'][:])**2
            a0=np.abs(h['cavity/alpha_pump_ramp'][:])**2
            nv=h['monitor/vortices_post_quench'][:]; tv=h['monitor/state_times_post_quench'][:]
            N=h['monitor/N_post_quench'][:]
        except Exception as e: print(d,e); continue
        rows.append(dict(seed=int(d.split('/s')[-1]),a=a,a0=a0,nv=nv,tv=tv,N=N))
    return rows
