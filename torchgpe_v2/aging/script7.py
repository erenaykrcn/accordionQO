"""
Pump quench in a fixed trap (script7).

    thermal gas --> pump 0 -> VP_high --> hold --> VP_high -> VP_low --> hold
                    (T_ramp_up)         (t_high)   (T_ramp_down)      (t_hold)
                                                   ^ t = 0

The trap (--trap box or gaussian), the temperature and the scattering length never change. Deep in
the lattice (VP_high) the sites are weakly coupled, so their phases
randomize. Ramping the pump down to VP_low (still above threshold) couples
them again: vortices appear and decay during the hold at constant pump.

Physics is the same as script6: SGPE + three-body loss + photon-scattering
loss (torchgpe_v2/bec2D/sgpe_loss.py).

Optional readout (--readout_every): during the hold, at regular intervals on
the SAME gas, a short light pulse (pump + weak light through the cavity)
imprints the phase --readout_kick * cos(k x) cos(k y). A small fraction
(kick^2 / 4) of the atoms gets the momentum sqrt(2) k_L and flies over the
rest at 8.3 um/ms. The density grating between the two parts scatters pump
light into the cavity as long as the phase is the same at both places, so the
light at delay tau measures the phase coherence over 8.3 um/ms * tau. All
back-action stays in the gas. --readout_kick 0 is the matched control: same
timing, pump and noise, no pulse.
Use VP_low below threshold with it: above threshold the light is dominated
by the self-organized density pattern.

Caching: the thermal state and the state at the end of the VP_high hold are
saved, and reused automatically when every setting that affects them
(including the seed) is the same. So runs that differ only in VP_low,
T_ramp_down, t_hold or gamma_hold start directly at the quench.

Output (HDF5), same layout as script6:
    states/pump_ramp, states/post_quench        every --save_every ms
                                                (--no_states: last one only)
    cavity/alpha_pump_ramp, alpha_post_quench   every step
    monitor/N_*, order_*, Delta_tilde_*, gamma1_t_*
    monitor/vortices_*, coherence_*, state_times_*   per saved state
    readout/*                                   one entry per readout
"""

import argparse
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import h5py
import numpy as np
import psutil
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


# ============================================================
# Arguments
# ============================================================

parser = argparse.ArgumentParser(
    description="Pump quench VP_high -> VP_low at fixed box.",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter)
add = parser.add_argument

# gas
add("--N_particles", type=int, required=True)
add("--temperature", type=float, required=True,
    help="Temperature in units of 5.58 nK.")
add("--a_s", type=float, default=500,
    help="Scattering length (a0) at the 1 um reference thickness. Real Rb "
         "needs l_z = (100/a_s) um: 1000 <-> 100 nm, 500 <-> 200 nm.")
add("--l_z", type=float, default=200e-9, help="Axial oscillator length (m).")
add("--trap", default="box", choices=["box", "gaussian"])
add("--box_length", type=float, default=None, help="Fixed box (m).")
add("--trap_freq", type=float, default=None,
    help="Gaussian trap: in-plane frequency at the centre (Hz).")
add("--trap_waist", type=float, default=30e-6,
    help="Gaussian trap: 1/e^2 beam radius (m).")
add("--mask_radius", type=float, default=4.5,
    help="Gaussian trap: vortices are counted within this radius (um).")
add("--wall_height", type=float, default=1000)
add("--servo_target", type=float, default=None,
    help="Hold |alpha|^2 / (N / 1e4)^2 at this value by adjusting the pump "
         "after the ramp down. None: pump follows VP_low / VP_hold_rate.")
add("--servo_signal", default="light_per_N2",
    choices=["light_per_N2", "light"],
    help="'light': feed back on |alpha|^2 alone (what an experiment sees); "
         "--servo_target is then a photon number.")
add("--servo_tau", type=float, default=8e-3,
    help="Response time of the servo (s). Changes much faster than this "
         "stay in the light, slower ones go into the pump.")
add("--servo_gain", type=float, default=8.0,
    help="Assumed d ln(light) / d ln(pump).")
add("--servo_delay", type=float, default=1e-3,
    help="Servo starts this long after the end of the ramp down (s).")
add("--wall_low", type=float, default=None)
add("--T_wall_down", type=float, default=1e-3)
add("--t_wall_low", type=float, default=8e-3)
add("--T_wall_up", type=float, default=2e-3)
add("--absorb_rate", type=float, default=2e4)
add("--absorb_start", type=float, default=0.5)

# pump protocol (VP in recoil energies)
add("--VP_high", type=float, required=True)
add("--VP_low", type=float, required=True,
    help="Pump after the quench. Above threshold: self-organized hold. "
         "Below: use with --readout_every.")
add("--T_ramp_up", type=float, default=5e-3, help="0 -> VP_high (s), smooth.")
add("--t_high", type=float, default=10e-3, help="Hold at VP_high (s).")
add("--T_ramp_down", type=float, default=1e-3,
    help="VP_high -> VP_low (s), linear.")
add("--t_hold", type=float, default=20e-3,
    help="Hold at VP_low after the ramp down (s).")
add("--VP_hold_rate", type=float, default=0.0,
    help="During the hold the pump rises as VP_low * exp(rate * t) (1/s), "
         "to follow the threshold as atoms are lost. 0: constant pump.")

# cavity
add("--atomic_detuning", type=float, default=90e9)
add("--cavity_detuning", type=float, default=0.1e6)
add("--cavity_decay", type=float, default=150e3,
    help="Cavity field decay rate kappa / 2pi (Hz).")
add("--pump_scheme", default="lin_perp_lin",
    choices=["standing_wave", "lin_perp_lin"])
add("--pump_angle_deg", type=float, default=90.0)
add("--cavity_angle_deg", type=float, default=0.0)

# SGPE
add("--gamma", type=float, required=True, help="Damping.")
add("--gamma_high", type=float, default=None,
    help="Damping (and noise) during the pump ramp up and the VP_high hold. "
         "None: same as --gamma. 0: closed (projected GPE) evolution from "
         "the thermal state on.")
add("--gamma_hold", type=float, default=None,
    help="Damping from the ramp down on. None: same as --gamma. 0: closed "
         "(projected GPE) evolution after the quench.")
add("--thermalization_time", type=float, default=10e-3)
add("--time_step", type=float, default=1e-6)
add("--grid_size", type=float, required=True, help="Grid side (m).")
add("--N_grid", type=int, required=True)
add("--k_cut", type=float, default=20,
    help="Projector cutoff (1/um). Must exceed sqrt(2) k_L = 11.4.")

# phase-coherence readout during the hold
add("--readout_every", type=float, default=0,
    help="Time between readouts (s). 0: no readout.")
add("--readout_kick", type=float, default=0.4,
    help="Imprinted phase amplitude (rad); kicks a fraction kick^2/4.")
add("--readout_detuning", default=None,
    type=lambda v: v if v == "auto" else float(v),
    help="Pump-cavity detuning during a readout (Hz). 'auto': on the shifted "
         "cavity resonance, U0 N / 2. None: same as --cavity_detuning.")
add("--readout_pulse", type=float, default=10e-6, help="Pulse length (s).")
add("--readout_VP", type=float, default=1.5,
    help="Pump during a readout (below threshold).")
add("--readout_time", type=float, default=0.5e-3,
    help="Length of one readout, pulse included (s).")
add("--readout_window", type=float, nargs=2, default=(200e-6, 480e-6),
    metavar=("T0", "T1"), help="Photons are counted between these times "
    "after the start of the readout (s).")
add("--readout_gamma", type=float, default=0.0,
    help="Damping during a readout. 0: the SGPE bath would otherwise stop "
         "the kicked atoms artificially.")
add("--detection", type=float, default=0.07,
    help="Detected fraction of the photons leaving the cavity.")

# losses
add("--K3", type=float, default=5.8e-42,
    help="Three-body loss coefficient (m^6/s). 0 = off.")
add("--gamma1", default="auto",
    type=lambda v: v if v == "auto" else float(v),
    help="'auto': photon scattering rate of pump + cavity light. A number: "
         "constant rate (1/s).")
add("--scatter_loss_fraction", type=float, default=1.0,
    help="Atoms lost per scattered photon.")

# run
add("--seed", type=int, default=None, help="None: random.")
add("--save_every", type=float, default=0.5,
    help="Time between saved states / vortex counts (ms).")
add("--output_dir", default="results7")
add("--cache_dir", default="cache7")
add("--recompute", action="store_true", help="Ignore cached states.")
add("--thermal_seed", type=int, default=None,
    help="Use the thermal state of this seed (same settings otherwise) from "
         "--cache_dir; it is made once if missing. The later stages still "
         "use --seed. Default: --seed.")
add("--thermal_state", default=None,
    help="Start from this thermal state (.pt file holding the state tensor, "
         "e.g. from cache7/ or script6's thermal cache) instead of "
         "thermalizing. Its grid must match --N_grid; its atom number, "
         "temperature and trap are whatever it was made with.")
add("--no_states", action="store_true",
    help="Do not store the states in the output file, only the last one of "
         "each stage. Vortices and coherence are still counted every "
         "--save_every ms; light, N and order are kept. About 10x smaller.")

# live windows (as in script6)
add("--live_alpha", action="store_true")
add("--live_xlim", type=float, nargs=2, default=None, metavar=("T0", "T1"))
add("--live_vortex", action="store_true")
add("--live_mask", type=float, nargs=2, default=None, metavar=("LX", "LY"))
add("--live_vortex_every", type=float, default=0.1)
add("--vortex_sigma", type=float, default=0.39,
    help="Smoothing width (um) before counting vortices.")
add("--mask_fraction", type=float, default=0.65,
    help="Vortices are counted in a centred square of this fraction of the "
         "box side.")

args = parser.parse_args()

if args.VP_low >= args.VP_high:
    parser.error("--VP_low must be below --VP_high.")
if args.trap == "box" and args.box_length is None:
    parser.error("--trap box needs --box_length.")
if args.trap == "gaussian" and args.trap_freq is None:
    parser.error("--trap gaussian needs --trap_freq.")
# size of the region where vortices are counted (box side or diameter)
region = (args.box_length if args.trap == "box"
          else 2 * args.mask_radius * 1e-6)
if args.grid_size <= region:
    parser.error("--grid_size must be larger than the box / mask.")
if args.T_ramp_up <= 0 or args.T_ramp_down <= 0 or args.t_high < 0 \
        or args.t_hold < 0:
    parser.error("Ramp times must be positive and hold times not negative.")
dx_um = args.grid_size * 1e6 / (args.N_grid - 1)
if args.k_cut <= np.sqrt(2) * 8.06:
    parser.error("--k_cut is below the checkerboard momentum 11.4 /um.")
if args.k_cut >= np.pi / dx_um:
    parser.error(f"--k_cut exceeds the grid's Nyquist wavenumber "
                 f"{np.pi / dx_um:.1f} /um: raise --N_grid.")
if args.live_mask is not None:
    args.live_vortex = True
if args.live_xlim is not None:
    args.live_alpha = True

if args.readout_every:
    if args.readout_time >= args.readout_every:
        parser.error("--readout_time must be shorter than --readout_every.")
    if not (args.readout_pulse < args.readout_window[0]
            < args.readout_window[1] <= args.readout_time):
        parser.error("Need pulse < window start < window end <= readout_time.")

# Project imports (after argument checks, they are slow)
import thermal
from thermal import BoxTrap, get_thermal_state, make_bilayer
from live_alpha import LiveAlpha
from live_vortex import LiveVortex, smooth, winding
from utils import save_quench_run
from torchgpe.bec2D.callbacks import CavityMonitor
from torchgpe.bec2D.potentials import Contact, DispersiveCavity
from torchgpe.utils.potentials import LinearPotential

sys.path.append("../../")
from torchgpe_v2.bec2D.cross_polarized_cavity import CrossPolarizedCavity
from torchgpe_v2.bec2D.sgpe_loss import (propagate_sgpe_loss,
                                         three_body_2d_coefficient)

thermal.K_CUT_UM = args.k_cut
seed = args.seed if args.seed is not None else np.random.randint(1_000_000)
gamma_hold = args.gamma if args.gamma_hold is None else args.gamma_hold
gamma_high = args.gamma if args.gamma_high is None else args.gamma_high
monitor_every = max(1, round(args.save_every * 1e-3 / args.time_step))
t_prep = args.T_ramp_up + args.t_high
t_post = args.T_ramp_down + args.t_hold

K3_2D = three_body_2d_coefficient(args.K3, args.l_z) if args.K3 > 0 else 0.0
gamma1_auto = args.gamma1 == "auto"
gamma1 = 0.0 if gamma1_auto else args.gamma1

print(f"[RUN] seed {seed}; pump 0 -> {args.VP_high:g} -> {args.VP_low:g} Er; "
      f"{args.N_particles} atoms, {args.trap} trap; "
      f"K3_2D = {K3_2D:.3e} m^4/s, gamma1 = {args.gamma1}", flush=True)


# ============================================================
# Building blocks
# ============================================================

def pump_up(t):
    """0 -> VP_high with zero slope at both ends, then constant."""
    x = min(max((t or 0.0) / args.T_ramp_up, 0.0), 1.0)
    return args.VP_high * (10 * x**3 - 15 * x**4 + 6 * x**5)


def pump_down(t):
    """VP_high -> VP_low, linear, then VP_low * exp(VP_hold_rate * t_hold)."""
    t = t or 0.0
    if t >= args.T_ramp_down:
        return args.VP_low * np.exp(args.VP_hold_rate * (t - args.T_ramp_down))
    x = max(t / args.T_ramp_down, 0.0)
    return args.VP_high + (args.VP_low - args.VP_high) * x


def pump_hold(t):
    """Pump during the hold, t counted from the quench."""
    return pump_down(max(t or 0.0, args.T_ramp_down))


def make_cavity(depth, detuning=None):
    common = dict(lattice_depth=depth,
                  cavity_detuning=(args.cavity_detuning if detuning is None
                                   else detuning),
                  atomic_detuning=args.atomic_detuning,
                  cavity_decay=args.cavity_decay,
                  cavity_coupling=1.95e6,
                  cavity_angle=np.deg2rad(args.cavity_angle_deg),
                  pump_angle=np.deg2rad(args.pump_angle_deg))
    if args.pump_scheme == "standing_wave":
        return DispersiveCavity(**common)
    return CrossPolarizedCavity(**common, pump_scheme=args.pump_scheme)


class GaussianTrap(LinearPotential):
    """One red-detuned Gaussian beam: U0 (1 - exp(-2 r^2 / w^2))."""

    def __init__(self, freq, waist):
        super().__init__()
        self.freq, self.waist = freq, waist
        self.is_time_dependent = False

    def get_potential(self, X, Y, time=None):
        w = self.waist / self.gas.adim_length
        depth = (2 * np.pi * self.freq / self.gas.adim_pulse * w) ** 2 / 4
        return depth * (1 - torch.exp(-2 * (X**2 + Y**2) / w**2))


if args.trap == "box":
    trap = BoxTrap(box_length=args.box_length, wall_height=args.wall_height)
    trap_name = f"box{args.box_length*1e6:g}"
    trap_tag = f"{trap_name}_w{args.wall_height:g}"
else:
    trap = GaussianTrap(args.trap_freq, args.trap_waist)
    trap_name = trap_tag = (f"gauss{args.trap_freq:g}Hz_"
                            f"w{args.trap_waist*1e6:g}")

title = (f"T {args.temperature:g}, N {args.N_particles}, pump "
         f"{args.VP_high:g} -> {args.VP_low:g}, gamma {args.gamma:g}, "
         f"seed {seed}")
live = LiveAlpha(xlim=args.live_xlim, title=title) if args.live_alpha else None
live_v = None
if args.live_vortex:
    live_v = LiveVortex(
        np.linspace(-args.grid_size / 2, args.grid_size / 2, args.N_grid) * 1e6,
        mask=args.live_mask, every_ms=args.live_vortex_every,
        sigma_um=args.vortex_sigma, mask_fraction=args.mask_fraction,
        title=title)


class KickPulse(LinearPotential):
    """Light pulse at t = 0: imprints the phase kick * cos(k x) cos(k y)."""

    def __init__(self, cavity, kick, length):
        super().__init__()
        self.cavity, self.kick, self.length = cavity, kick, length
        self.is_time_dependent = True

    def on_propagation_begin(self):
        g, c = self.gas, np.deg2rad(args.cavity_angle_deg)
        p = np.deg2rad(args.pump_angle_deg)
        k = self.cavity.adim_k_pump
        self.shape = (torch.cos(k * (g.X * np.cos(c) + g.Y * np.sin(c)))
                      * torch.cos(k * (g.X * np.cos(p) + g.Y * np.sin(p))))

    def get_potential(self, X, Y, time=None):
        on = time is not None and time < self.length
        return self.shape * (self.kick / (self.length * self.gas.adim_pulse)
                             if on else 0.0)


class Servo:
    """Slow integrator on ln(light / N^2 / target). Acts as the pump depth."""

    def __init__(self, cavity=None):
        self.u, self.last, self.pump = 0.0, None, []

    def depth(self, t):
        return pump_down(t) * np.exp(self.u)

    def tap(self, cavity, gas):
        servo = self

        class Tap:
            def __getattr__(self, name):
                return getattr(cavity, name)

            def get_alpha(self, psi, time=None):
                alpha = cavity.get_alpha(psi, time=time)
                N = float((psi.abs() ** 2).sum() * gas.dx * gas.dy
                          ) * gas.N_particles
                servo.update(time, float((alpha.abs() ** 2).sum()), N)
                return alpha
        return Tap()

    def update(self, t, light, N):
        dt = 0.0 if self.last is None else t - self.last
        self.last = t
        if t > args.T_ramp_down + args.servo_delay:
            n2 = (N / 1e4) ** 2 if args.servo_signal == "light_per_N2" else 1.0
            e = np.log(max(light, 1e-3) / n2 / args.servo_target)
            e = min(max(e, -1.0), 1.0)
            self.u -= dt * e / (args.servo_gain * args.servo_tau)
        self.pump.append(self.depth(t))


def wall_t(t):
    t = t or 0.0
    a, b, c = args.T_wall_down, args.t_wall_low, args.T_wall_up
    H, W = args.wall_height, args.wall_low
    if t < a: return H * (W / H) ** (t / a)
    if t < a + b: return W
    if t < a + b + c: return W * (H / W) ** ((t - a - b) / c)
    return H


def propagate(state, duration, depth, gamma, noise_seed, t_offset, kick=0.0,
              detuning=None):
    """One stage of the protocol. Returns the result dict of sgpe_loss."""
    evap = args.wall_low is not None and t_offset >= 0
    trap = (BoxTrap(box_length=args.box_length, wall_height=lambda t:
                        wall_t((t or 0.0) + t_offset))
            if evap else globals()["trap"])
    layer = make_bilayer(state, state, noise_seed, trap=trap,
                         N_grid=args.N_grid, N_particles=args.N_particles,
                         grid_size=args.grid_size)
    gas, projector = layer[0].layer1, layer[3]
    servo = (Servo() if args.servo_target is not None and t_offset >= 0
             and not args.readout_every else None)
    cavity = make_cavity(servo.depth if servo else depth, detuning)
    absorber = None
    if evap:
        e = args.box_length * 5e5 + args.absorb_start
        d = torch.maximum(gas.X.abs(), gas.Y.abs()) * gas.adim_length * 1e6 - e
        absorber = args.absorb_rate * (d / 0.3).clamp(0, 1) ** 2
    monitor = cavity
    if servo:
        monitor = servo.tap(cavity, gas)
    if live is not None:
        monitor = live.tap(monitor, t_offset)
    if live_v is not None:
        monitor = live_v.tap(monitor, t_offset, lambda t: region)
    res = propagate_sgpe_loss(
        gas, final_time=duration, time_step=args.time_step,
        temperature=args.temperature, gamma=gamma,
        potentials=[trap, Contact(a_s=args.a_s), cavity]
        + ([KickPulse(cavity, kick, args.readout_pulse)] if kick else []),
        projector=projector, K3_2D=K3_2D, gamma1=gamma1, absorber=absorber,
        light_cavity=cavity if gamma1_auto else None,
        scatter_loss_fraction=args.scatter_loss_fraction,
        monitor_cavity=monitor, monitor_every=monitor_every)
    for window in (live, live_v):
        if window is not None:
            window.flush()
    res["state_times"] = (t_offset + args.time_step * monitor_every
                          * np.arange(len(res["states"])))
    # sgpe_loss stores states at the start of a step: add the final one.
    if servo:
        res["pump"] = np.asarray(servo.pump)
    res["final"] = res["gas"].psi.detach().cpu().clone()
    return res


def count_vortices(states):
    """Vortices + antivortices in the central mask, one number per state."""
    sigma = args.vortex_sigma / dx_um
    if args.trap == "box":
        inside = np.outer(mask_1d(), mask_1d())
    else:
        x = (np.arange(args.N_grid - 1) + 0.5) * dx_um - args.grid_size * 5e5
        inside = x[:, None]**2 + x**2 < args.mask_radius**2
    return np.array([
        int(np.abs(winding(smooth(np.asarray(s).squeeze(), sigma))
                   )[inside].sum()) for s in states])


def mask_1d():
    x = (np.arange(args.N_grid - 1) + 0.5) * dx_um - args.grid_size * 5e5
    return np.abs(x) < args.mask_fraction * region * 5e5


def coherence(states):
    """|<psi>|^2 / <|psi|^2> in the mask: 1 = one common phase, 0 = none."""
    i = np.flatnonzero(mask_1d())
    cut = [np.asarray(s).squeeze()[np.ix_(i, i)] for s in states]
    return np.array([abs(c.mean())**2 / (abs(c)**2).mean() for c in cut])


def join(parts):
    """Glue consecutive stages into one result dict."""
    out = {k: np.concatenate([np.asarray(p[k]) for p in parts])
           for k in ("alpha", "N", "order", "Delta_tilde", "gamma1_t",
                     "state_times")}
    out["states"] = [s for p in parts for s in p["states"]]
    out["final"] = parts[-1]["final"]
    starts = np.cumsum([0] + [len(p["times"]) for p in parts[:-1]])
    out["times"] = np.concatenate([np.asarray(p["times"]) + a * args.time_step
                                   for p, a in zip(parts, starts)])
    return out


def hold_with_readouts(state):
    """Ramp down, then readouts every --readout_every on the same gas."""
    parts = [propagate(state, args.T_ramp_down, pump_down, gamma_hold,
                       seed + 1, 0.0)]
    n = int(round(args.t_hold / args.readout_every))
    rows = []
    for i in range(n):
        t0 = args.T_ramp_down + i * args.readout_every
        start = parts[-1]["final"]
        det = args.readout_detuning
        if det == "auto":
            det = (1.95e6 ** 2 / args.atomic_detuning
                   * parts[-1]["N"][-1] / 2)
        r = propagate(start, args.readout_time, args.readout_VP,
                      args.readout_gamma, seed + 2 + 2 * i, t0,
                      kick=args.readout_kick, detuning=det)
        a, b = (round(w / args.time_step) for w in args.readout_window)
        n_photon = np.abs(np.asarray(r["alpha"])).reshape(
            len(r["alpha"]), -1)**2
        # photons leaving the cavity per second: 2 kappa |alpha|^2
        counts = (n_photon.sum(1)[a:b].sum() * args.time_step
                  * 4 * np.pi * args.cavity_decay * args.detection)
        rows.append((t0, counts, count_vortices([start])[0],
                     coherence([start])[0], r["N"][0]))
        parts += [r, propagate(r["final"], args.readout_every
                               - args.readout_time,
                               lambda t, t1=t0 + args.readout_time:
                               pump_hold(t1 + (t or 0.0)), gamma_hold,
                               seed + 3 + 2 * i, t0 + args.readout_time)]
        print(f"[READOUT] t = {t0*1e3:5.1f} ms: {counts:5.1f} photons "
              f"expected, {rows[-1][2]} vortices, coherence "
              f"{rows[-1][3]:.2f}, N = {rows[-1][4]:.0f}", flush=True)
    keys = ("time", "photons_expected", "vortices", "coherence", "N")
    out = dict(zip(keys, (np.array(c) for c in zip(*rows))))
    # what one experimental run would record (shot noise)
    out["photons_single_shot"] = np.random.default_rng(seed).poisson(
        out["photons_expected"])
    return join(parts), out


# ============================================================
# Caches: file names hold every setting the state depends on
# ============================================================

cache_dir = Path(args.cache_dir)
cache_dir.mkdir(parents=True, exist_ok=True)

gas_tag = (f"T{args.temperature:g}_N{args.N_particles}_as{args.a_s:g}_"
           f"g{args.gamma:g}_th{args.thermalization_time*1e3:g}_"
           f"{trap_tag}_"
           f"grid{args.grid_size*1e6:g}x{args.N_grid}_kc{args.k_cut:g}_"
           f"dt{args.time_step*1e6:g}")
thermal_seed = seed if args.thermal_seed is None else args.thermal_seed
thermal_path = cache_dir / f"thermal_{gas_tag}_s{thermal_seed}.pt"
gas_tag += f"_s{seed}" + (f"_ts{thermal_seed}" if thermal_seed != seed else "")
if args.thermal_state:
    thermal_path = Path(args.thermal_state)
    if not thermal_path.is_file():
        sys.exit(f"--thermal_state: no such file {thermal_path}")
    gas_tag += f"_from-{thermal_path.stem}"   # keeps the high caches apart
high_path = cache_dir / (
    f"high_{gas_tag}_VP{args.VP_high:g}_{args.T_ramp_up*1e3:g}+"
    f"{args.t_high*1e3:g}ms_Da{args.atomic_detuning/1e9:g}_"
    f"Dc{args.cavity_detuning/1e6:g}_{args.pump_scheme}_"
    f"pa{args.pump_angle_deg:g}_ca{args.cavity_angle_deg:g}_"
    f"K3{args.K3:g}_lz{args.l_z*1e9:g}_G{args.gamma1}_"
    f"f{args.scatter_loss_fraction:g}_se{args.save_every:g}"
    + (f"_gh{gamma_high:g}" if gamma_high != args.gamma else "")
    + (f"_kap{args.cavity_decay/1e3:g}" if args.cavity_decay != 150e3 else "")
    + ".pt")


_process = psutil.Process(os.getpid())


def print_mem(label):
    rss = _process.memory_info().rss / 1024**3
    print(f"[MEM] {label}: {rss:.3f} GB", flush=True)


def cached(path, make):
    if path.exists() and not args.recompute:
        print(f"[CACHE] Loading {path}", flush=True)
        return torch.load(path, map_location="cpu", weights_only=False)
    out = make()
    # write then rename: parallel jobs never read a half-written file
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    torch.save(out, tmp)
    os.replace(tmp, path)
    print(f"[CACHE] Saved {path}", flush=True)
    return out


def make_thermal():
    print("[1/3] Thermalizing", flush=True)
    res = get_thermal_state(
        args.temperature, thermalization_time=args.thermalization_time,
        grid_size=args.grid_size, N_particles=args.N_particles,
        monitor_cavity=CavityMonitor(make_cavity(0.0)), monitor_every=500,
        gamma=args.gamma, contact_as=args.a_s, N_grid=args.N_grid,
        trap=trap, seed=thermal_seed, imaginary_steps=2000, J=0)
    return res["states"][-1].detach().cpu()


def make_high():
    print_mem("before thermal")
    if args.thermal_state:
        print(f"[1/3] Loading thermal state {thermal_path}", flush=True)
        state = torch.load(thermal_path, map_location="cpu",
                           weights_only=False)
        if state.shape[-1] != args.N_grid:
            sys.exit(f"--thermal_state has a {tuple(state.shape)} grid, "
                     f"but --N_grid is {args.N_grid}")
    else:
        state = cached(thermal_path, make_thermal)
    print_mem("after thermal")
    print(f"[2/3] Pump up to {args.VP_high:g} Er and hold", flush=True)
    res = propagate(state, t_prep, pump_up, gamma_high, seed, -t_prep)
    res.pop("gas")
    return res


# ============================================================
# Run
# ============================================================

loaded = high_path.exists() and not args.recompute
res1 = cached(high_path, make_high)
print_mem("after pump up")
if loaded and live is not None:
    live.add_trace(res1["times"], res1["alpha"], t_offset=-t_prep)
    live.flush()

print(f"[3/3] Pump down to {args.VP_low:g} Er and hold", flush=True)
# seed + 1: otherwise the noise of the first stage would be repeated.
readout = None
if args.readout_every:
    res2, readout = hold_with_readouts(res1["final"])
else:
    res2 = propagate(res1["final"], t_post, pump_down, gamma_hold, seed + 1,
                     0.0)
print_mem("after hold")
res2["states"].append(res2["final"])
res2["state_times"] = np.append(res2["state_times"],
                                len(res2["N"]) * args.time_step)

vortices = {"pump_ramp": count_vortices(res1["states"]),
            "post_quench": count_vortices(res2["states"])}
coherences = {"pump_ramp": coherence(res1["states"]),
              "post_quench": coherence(res2["states"])}
print_mem("after vortex count")
if args.no_states:   # keep only the last state of each stage
    res1 = {**res1, "states": res1["states"][-1:]}
    res2 = {**res2, "states": res2["states"][-1:]}


# ============================================================
# Save
# ============================================================

save_path = save_quench_run(
    output_dir=args.output_dir, temperature=args.temperature,
    result1=res1, result2=res2, cavity_monitor1=None, cavity_monitor2=None,
    N_particles1=args.N_particles, N_particles2=args.N_particles,
    gamma=args.gamma, dt=args.time_step,
    thermalization_time=args.thermalization_time, grid_size=args.grid_size,
    final_time1=t_prep, final_time2=t_post, J=0,
    detuning=args.cavity_detuning, N_grid=args.N_grid, VP=args.VP_high,
    a_s=args.a_s,
    prefix=f"Pump_Quench_VPlow{args.VP_low:g}_"
    + (f"rate{args.VP_hold_rate:g}_" if args.VP_hold_rate else "")
    + (f"gh{gamma_high:g}_" if gamma_high != args.gamma else "")
    + (f"gho{gamma_hold:g}_" if gamma_hold != args.gamma else "")
    + (f"kap{args.cavity_decay/1e3:g}_" if args.cavity_decay != 150e3 else "")
    + f"{trap_name}_s{seed}"
    + (f"_ro{args.readout_kick:g}" if args.readout_every else ""),
    extra_attrs=dict(
        script="script7", seed=seed, VP_high=args.VP_high, VP_low=args.VP_low,
        T_ramp_up=args.T_ramp_up, t_high=args.t_high,
        T_ramp_down=args.T_ramp_down, t_hold=args.t_hold,
        VP_hold_rate=args.VP_hold_rate,
        gamma_hold=gamma_hold, gamma_high=gamma_high, trap=args.trap,
        box_length=(args.box_length or np.nan),
        trap_freq=(args.trap_freq or np.nan), trap_waist=args.trap_waist,
        mask_radius_um=args.mask_radius,
        wall_height=args.wall_height, a_s=args.a_s, l_z=args.l_z,
        K3=args.K3, K3_2D=K3_2D, gamma1=float(res2["gamma1_t"].mean()),
        gamma1_mode="auto" if gamma1_auto else "fixed",
        scatter_loss_fraction=args.scatter_loss_fraction, k_cut=args.k_cut,
        atomic_detuning=args.atomic_detuning,
        cavity_detuning=args.cavity_detuning, cavity_decay=args.cavity_decay,
        pump_scheme=args.pump_scheme,
        pump_angle_deg=args.pump_angle_deg,
        cavity_angle_deg=args.cavity_angle_deg, save_every_ms=args.save_every,
        readout_every=args.readout_every, readout_kick=args.readout_kick,
        readout_pulse=args.readout_pulse, readout_VP=args.readout_VP,
        readout_time=args.readout_time, readout_window=args.readout_window,
        readout_gamma=args.readout_gamma, detection=args.detection,
        vortex_sigma_um=args.vortex_sigma, mask_fraction=args.mask_fraction,
        thermal_state=str(args.thermal_state or ""), thermal_seed=thermal_seed,
        states_saved="last only" if args.no_states else "every save_every",
        temperature_unit_nK=5.5815))

with h5py.File(save_path, "a") as f:
    mon = f.create_group("monitor")
    for stage, res in (("pump_ramp", res1), ("post_quench", res2)):
        for key in ("N", "order", "Delta_tilde", "gamma1_t"):
            mon.create_dataset(f"{key}_{stage}", data=np.asarray(res[key]),
                               compression="gzip", compression_opts=4,
                               shuffle=True)
        mon.create_dataset(f"vortices_{stage}", data=vortices[stage])
        mon.create_dataset(f"coherence_{stage}", data=coherences[stage])
    mon.create_dataset("state_times_post_quench", data=res2["state_times"])
    if "pump" in res2:
        mon.create_dataset("pump_post_quench", data=res2["pump"],
                           compression="gzip")
    for key in ("wall_low", "T_wall_down", "t_wall_low", "T_wall_up",
                "absorb_rate", "absorb_start", "servo_target", "servo_tau",
                "servo_gain", "servo_delay", "servo_signal",
                "readout_detuning"):
        value = getattr(args, key)
        f.attrs[key] = np.nan if value is None else value
    if readout is not None:
        for key, value in readout.items():
            f.create_dataset(f"readout/{key}", data=value)
    mon.attrs["vortices"] = ("vortices + antivortices in the central mask, "
                             "for every saved state")


# ============================================================
# Summary
# ============================================================

print_mem("after save")

a2 = np.abs(np.asarray(res2["alpha"])).reshape(len(res2["alpha"]), -1) ** 2
a2 = a2.sum(1)
per_ms = max(1, round(1e-3 / args.time_step))
print("[SUMMARY] N: start {}, at quench {:.0f}, after ramp {:.0f}, end {:.0f}"
      .format(args.N_particles, res1["N"][-1],
              res2["N"][min(round(args.T_ramp_down / args.time_step),
                            len(res2["N"])) - 1], res2["N"][-1]))
print("[SUMMARY] |alpha|^2, 1 ms means:",
      np.round(a2[:len(a2) // per_ms * per_ms].reshape(-1, per_ms).mean(1), 1))
print(f"[SUMMARY] vortices every {args.save_every:g} ms:",
      vortices["post_quench"])
print(f"[DONE] {save_path}", flush=True)
