"""Why does the kick readout not follow the fast wave dips of the equal-time coherence (VP_high 12, 20)?
A kicked atom keeps the local flow velocity u of the gas it left; in its co-moving frame the phase it carries relative to the
gas it lands in is m v^2 s / 2 hbar, independent of u.  So the light is blind to flows that are smooth over the flight
distance (long-wavelength phonon velocity), while the equal-time |G(d)| is not (pairs pick up m u.d / hbar).
Test: comparator G_sigma(d) = sum psi*(x) psi(x+d) exp(-i k_sigma(x).d) / N with k_sigma = density-weighted local
wavevector j/rho smoothed over sigma; sigma None = plain |G|^2.  R = (counts - b) / (a |G_sigma|^2) for kick 0.2, readout
pump 1.5, first NSEED seeds.  Prints R(tau) per VP_high and, per sigma, the spread of ln R over tau within each VP_high
(the tau-structure the light does not follow) and its mean (the overall level).
Usage: readout_comoving.py [NSEED=8]"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glob,h5py,numpy as np
from scipy.ndimage import gaussian_filter
from paths import RUNS
from wave_readout import RW, DX
d=np.load(f'{RUNS}/wave/readout_table.npz'); a=float(d['a'])
SIG=(None,0.5,1.0,2.0,3.0,5.0); NSEED=int(sys.argv[1]) if len(sys.argv)>1 else 8; TAUS=(0.5,1,1.5,2,3,4,6,8)
def comoving_G(psi,sig_um):
    n=psi.shape[0]; rho=abs(psi)**2; N=rho.sum()
    if sig_um is None: kx=ky=np.zeros_like(rho)
    else:
        gx=(np.roll(psi,-1,0)-np.roll(psi,1,0))/(2*DX); gy=(np.roll(psi,-1,1)-np.roll(psi,1,1))/(2*DX)
        jx=np.imag(np.conj(psi)*gx); jy=np.imag(np.conj(psi)*gy); s=sig_um/DX
        den=gaussian_filter(rho,s)+1e-12*rho.max(); kx=gaussian_filter(jx,s)/den; ky=gaussian_filter(jy,s)/den
    imax=int(RW[1]/(DX*np.sqrt(2)))+1; out=[]
    for i in range(imax+1):
        acc=0
        for sx,sy in ((1,1),(-1,-1),(1,-1),(-1,1)):
            # psi(x+d) psi*(x) with d=i*(sx,sy)*DX, no wrap (zero outside)
            A=np.zeros_like(psi); xs=slice(max(0,-sx*i),n-max(0,sx*i)); ys=slice(max(0,-sy*i),n-max(0,sy*i))
            xd=slice(max(0,sx*i),n-max(0,-sx*i)); yd=slice(max(0,sy*i),n-max(0,-sy*i))
            prod=psi[xd,yd]*np.conj(psi[xs,ys])              # psi(x+d) psi*(x), at x in (xs,ys)
            ph=np.exp(-1j*(kx[xs,ys]*sx+ky[xs,ys]*sy)*i*DX)  # remove local flow phase k.d
            acc+=(prod*ph).sum()/N
        out.append(acc/4)
    r=np.arange(imax+1)*DX*np.sqrt(2); k=(r>=RW[0])&(r<=RW[1]); return np.mean(abs(np.array(out)[k])**2)
res={}
for V in ('12','20','30','50'):
    for tau in TAUS:
        m=(d['K']==0.2)&(d['V']==float(V))&(d['tau']==tau); rows=[]
        for s,c,b in list(zip(d["seed"][m],d["counts"][m],d["bg"][m]))[:NSEED]:
            g=glob.glob(f'{RUNS}/wave/L24_V{V}/truth/s{s}/*.hdf5')[0]
            with h5py.File(g) as f:
                t=f['monitor/state_times_post_quench'][:]*1e3; psi=f['states/post_quench'][np.argmin(abs(t-1.8-tau))]
            rows.append([(c-b)/(a*comoving_G(psi,sg)) for sg in SIG])
        res[(V,tau)]=np.mean(rows,0)
    print(f'V{V}', flush=True)
print("tau = 0 left out (the twin's own light interferes with the signal there)")
for j,sg in enumerate(SIG):
    print(f"sigma {sg} um:")
    for V in ('12','20','30','50'):
        R=np.array([res[(V,t)][j] for t in TAUS]); lr=np.log(R)
        print(f"   V{V:>2s}: R(tau) " + " ".join(f"{x:.2f}" for x in R) + f"   level {np.exp(lr.mean()):.2f}  tau-spread (sd ln R) {lr.std():.3f}")
