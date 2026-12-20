import argparse
from pathlib import Path
import os
import sys
import psutil
import torch
import numpy as np

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "0"):
        return False
    raise argparse.ArgumentTypeError("Expected a boolean value.")


os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
torch.set_num_threads(1)
torch.set_num_interop_threads(1)


# ============================================================
# Arguments
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument("--temperature1", type=float, default=75)
parser.add_argument("--temperature2", type=float, required=True)

parser.add_argument("--N_particles1", type=int, required=True)
parser.add_argument("--N_particles2", type=int, required=True)

parser.add_argument("--grid_size", type=float, default=20e-6)
parser.add_argument("--thermalization_time", type=float, required=True)

parser.add_argument("--gamma", type=float, required=True)
parser.add_argument("--gamma_quench", type=float, default=None,
                    help="SGPE damping after the quench (compression and "
                         "hold). Default: same as --gamma. --gamma still sets "
                         "the thermal and SO preparation stages, so caches "
                         "are shared between gamma_quench values.")
parser.add_argument("--gamma_thermal", type=float, default=None,
                    help="SGPE damping of the thermalization stage only, "
                         "e.g. 0.1 to reuse the thermal state cached by a "
                         "--gamma 0.1 run. Default: same as --gamma.")
parser.add_argument("--VP", type=float, default=15)
parser.add_argument("--VP_end", type=float, default=None,
                    help="Ramp the pump linearly from VP (at the quench) to "
                         "VP_end over --T_VP_ramp, then hold. Compensates the "
                         "threshold rising as atoms are lost. Default: no ramp.")
parser.add_argument("--T_VP_ramp", type=float, default=None,
                    help="Duration (s) of the VP -> VP_end ramp after the "
                         "quench. Default: the whole post-quench time.")

parser.add_argument("--enable_temperature", type=str2bool, default=True)

parser.add_argument("--final_time", type=float, default=60e-3)

parser.add_argument("--T_ramp_TP", type=float, default=8e-3)

parser.add_argument("--t_delay_temp1", type=float, default=0)

parser.add_argument("--trap_initial", type=float, default=None)
parser.add_argument("--trap_final", type=float, default=None)

parser.add_argument("--box_length", type=float, default=15e-6)
parser.add_argument("--final_length", type=float, default=15e-6)
parser.add_argument("--atomic_detuning", type=float, default=-76.6e9)
parser.add_argument("--cavity_detuning", type=float, default=-10e6)
parser.add_argument("--wall_height", type=float, default=1000)

parser.add_argument("--N_grid", type=float, default=256)


parser.add_argument("--t_probe_delay", type=float, default=0)
parser.add_argument("--f_probe_min", type=float, default=0)
parser.add_argument("--f_probe_max", type=float, default=0)
parser.add_argument("--probe_amplitude", type=float, default=0)
parser.add_argument("--probe_duration", type=float, default=0)
parser.add_argument("--time_step", type=float, default=1e-6)

parser.add_argument("--T_ramp_trap", type=float, default=1e-3)
parser.add_argument("--a_s", type=float, default=100)
parser.add_argument("--a_s2", type=float, default=-1)
parser.add_argument("--box_trap", type=str2bool, required=True)

# ------------------------------------------------------------
# Pump scheme
#
#   standing_wave : old TorchGPE DispersiveCavity (lin || lin),
#                   pump lattice + checkerboard. Default; identical
#                   to the previous behaviour.
#   lin_perp_lin  : Brantut-style cross-polarized retro-reflection,
#                   no pump lattice (CrossPolarizedCavity).
# ------------------------------------------------------------
parser.add_argument(
    "--pump_scheme",
    type=str,
    default="standing_wave",
    choices=["standing_wave", "lin_perp_lin"],
)
parser.add_argument("--pump_angle_deg", type=float, default=90.0,
                    help="Pump propagation angle in the 2D plane (deg).")
parser.add_argument("--cavity_angle_deg", type=float, default=0.0,
                    help="Cavity axis angle in the 2D plane (deg).")
parser.add_argument("--pump_pol_in_deg", type=float, default=None,
                    help="Override: incoming-beam polarization angle from the "
                         "out-of-plane axis (deg). lin_perp_lin default: -45.")
parser.add_argument("--pump_pol_out_deg", type=float, default=None,
                    help="Override: reflected-beam polarization angle (deg). "
                         "lin_perp_lin default: +45.")
parser.add_argument("--cavity_modes", type=str, default="auto",
                    choices=["auto", "out_of_plane", "in_plane", "both"])
parser.add_argument("--vector_shift_ratio", type=float, default=0.0,
                    help="Pump-only vector light shift ratio r_v "
                         "(see CrossPolarizedCavity docstring).")

parser.add_argument(
    "--init_state",
    type=str,
    default=None,
    help="Path to a .pt file containing {'state': tensor}. Skips thermalization and first SO propagation.",
)

# If supplied, try to skip the first SO propagation.
# If the requested cache does not exist, SO is performed and saved.
parser.add_argument(
    "--preload_SO",
    action="store_true",
    help="Load cached self-organized state instead of running first SO propagation.",
)

parser.add_argument(
    "--SO_cache_dir",
    type=str,
    default="SO_states",
)

parser.add_argument(
    "--thermal_cache_dir",
    type=str,
    default="thermal_states",
)

# ------------------------------------------------------------
# Atom loss (new in script6)
#
#   dn/dt = -K3_2D n^3 - gamma1 n,   K3_2D = K3 / (sqrt(3) pi l_z^2)
#
# Reference: 87Rb |F=1, mF=-1> condensate K3 ~ 5.8e-42 m^6/s
# (Burt et al., PRL 79, 337 (1997)).
# l_z: axial oscillator length of the accordion site. With
# a_orth = 1 um in Contact, a_s = 1000 a0 is real Rb at l_z = 100 nm.
# ------------------------------------------------------------
parser.add_argument("--K3", type=float, default=0.0,
                    help="Three-body loss coefficient (m^6/s). 0 = off.")
parser.add_argument("--l_z", type=float, default=100e-9,
                    help="Axial oscillator length (m) used to reduce K3 to 2D.")
parser.add_argument("--gamma1", default="auto",
                    type=lambda v: "auto" if v == "auto" else float(v),
                    help="One-body loss rate. 'auto' (default): local photon "
                         "scattering rate of the pump + cavity light, computed "
                         "at every step from VP, detunings and alpha(t). "
                         "A number: constant rate (1/s). 0 = off.")
parser.add_argument("--scatter_loss_fraction", type=float, default=1.0,
                    help="Atoms lost per scattered photon (0 to 1), used with "
                         "--gamma1 auto. 1 = every scattering event is a loss "
                         "(upper bound).")
parser.add_argument("--loss_in_SO", action="store_true",
                    help="Also apply losses during the SO preparation stage "
                         "(default: losses only after the quench).")
parser.add_argument("--k_cut", type=float, default=None,
                    help="Momentum cutoff (1/um) of the c-field projector. "
                         "Default: 0.7 x the grid's Nyquist wavenumber, which "
                         "changes with grid_size/N_grid (41 um / 300 points: "
                         "16.0 /um). Fix it to compare grids. Lattice momenta: "
                         "k_L = 8.06, sqrt(2) k_L = 11.4, 2 k_L = 16.1, "
                         "2 sqrt(2) k_L = 22.8 /um.")
parser.add_argument("--seed", type=int, default=None,
                    help="Fix the noise seed (e.g. to compare runs with and "
                         "without loss on the same noise realization).")
parser.add_argument("--output_dir", type=str, default="results")

# ------------------------------------------------------------
# Live |alpha|^2 window (see live_alpha.py)
# ------------------------------------------------------------
parser.add_argument("--live_alpha", action="store_true",
                    help="Plot |alpha(t)|^2 in a window while the script runs.")
parser.add_argument("--live_xlim", type=float, nargs=2, default=None,
                    metavar=("T0", "T1"),
                    help="Time slice (ms since the quench; the SO stage is at "
                         "t < 0) the live window zooms into. Once the run "
                         "passes T1 the slice moves along at constant width. "
                         "Editable in the window. Implies --live_alpha. "
                         "Default: full trace.")

# ------------------------------------------------------------
# Live vortex count + density / phase window (see live_vortex.py)
# ------------------------------------------------------------
parser.add_argument("--live_vortex", action="store_true",
                    help="Show density, phase and the vortex count in a "
                         "window while the script runs.")
parser.add_argument("--live_mask", type=float, nargs=2, default=None,
                    metavar=("LX", "LY"),
                    help="Size (um) of the centred region where vortices are "
                         "counted. Default: 65%% of the current box length in "
                         "both directions (follows the compression). Editable "
                         "in the window. Implies --live_vortex.")
parser.add_argument("--live_vortex_every", type=float, default=0.1,
                    help="Time between snapshots sent to the vortex window "
                         "(ms). Default 0.1.")
parser.add_argument("--live_vortex_sigma", type=float, default=0.39,
                    help="Smoothing width (um) applied before counting, so "
                         "the lattice is not counted. Default 0.39 (one site).")

args = parser.parse_args()

if args.live_mask is not None:
    args.live_vortex = True

if args.live_xlim is not None:
    args.live_alpha = True
    if args.live_xlim[1] <= args.live_xlim[0]:
        parser.error("--live_xlim needs T0 < T1.")

init_state = None
if args.init_state is not None:
    print(
        f"[INIT] Loading initial state:\n"
        f"       {args.init_state}",
        flush=True,
    )
    data = torch.load(
        args.init_state,
        map_location="cpu",
        weights_only=False,
    )
    init_state = data["state"]
    print(
        f"[INIT] Loaded state with shape: {tuple(init_state.shape)}",
        flush=True,
    )


# ============================================================
# Imports from project
# ============================================================

import thermal
from thermal import (
    get_thermal_state,
    make_bilayer,
    estimate_mu,
    get_BEC,
    BoxTrap,
)

from torchgpe.utils import parse_config

from utils import save_quench_run

from live_alpha import LiveAlpha
from live_vortex import LiveVortex

from torchgpe.bec2D.potentials import (
    Contact,
    DispersiveCavity,
)
from torchgpe.bec2D.potentials import Contact, DispersiveCavity, Trap

from torchgpe.bec2D.callbacks import CavityMonitor

sys.path.append("../../")

from torchgpe_v2.bec2D.sgpe_loss import (
    propagate_sgpe_loss,
    three_body_2d_coefficient,
)

from torchgpe_v2.bec2D.cross_polarized_cavity import (
    CrossPolarizedCavity,
)


# ============================================================
# Parameters
# ============================================================

monitor_every, monitor_every_th = (500, 500)
#monitor_every, monitor_every_th = (100000, 100000)

temperature1 = args.temperature1
temperature2 = args.temperature2

N_particles1 = args.N_particles1
N_particles2 = args.N_particles2
wall_height = args.wall_height

grid_size = args.grid_size
thermalization_time = args.thermalization_time

gamma = args.gamma
gamma_quench = gamma if args.gamma_quench is None else args.gamma_quench
gamma_thermal = gamma if args.gamma_thermal is None else args.gamma_thermal
VP = float(args.VP)

enable_temperature = args.enable_temperature

final_time = args.final_time

T_ramp_TP = args.T_ramp_TP

t_delay_temp1 = args.t_delay_temp1
N_grid = args.N_grid

box_length = args.box_length
final_length = args.final_length
T_ramp_trap = args.T_ramp_trap
atomic_detuning = args.atomic_detuning
cavity_detuning = args.cavity_detuning

t_probe_delay = args.t_probe_delay
f_probe_min = args.f_probe_min
f_probe_max = args.f_probe_max
probe_amplitude = args.probe_amplitude
probe_duration = args.probe_duration
box_trap = args.box_trap
a_s = args.a_s
a_s2 = args.a_s2

if a_s2 == -1:
    a_s2 = a_s

pump_scheme = args.pump_scheme
pump_angle = np.deg2rad(args.pump_angle_deg)
cavity_angle = np.deg2rad(args.cavity_angle_deg)
pump_pol_in = (
    None if args.pump_pol_in_deg is None else np.deg2rad(args.pump_pol_in_deg)
)
pump_pol_out = (
    None if args.pump_pol_out_deg is None else np.deg2rad(args.pump_pol_out_deg)
)

# The old DispersiveCavity is used whenever nothing beyond the old
# standing-wave model was requested, so old runs are bit-identical.
use_legacy_cavity = (
    pump_scheme == "standing_wave"
    and pump_pol_in is None
    and pump_pol_out is None
    and args.vector_shift_ratio == 0
    and args.cavity_modes in ("auto", "out_of_plane")
)

dt = args.time_step
J = 0
detuning = cavity_detuning
imaginary_steps = 500

K3_2D = three_body_2d_coefficient(args.K3, args.l_z) if args.K3 > 0 else 0.0
gamma1_auto = args.gamma1 == "auto"
gamma1 = 0.0 if gamma1_auto else args.gamma1  # constant part
scatter_loss_fraction = args.scatter_loss_fraction
loss_active = K3_2D > 0 or gamma1 > 0 or gamma1_auto

gamma1_text = (
    f"auto (photon scattering x {scatter_loss_fraction:g})"
    if gamma1_auto else f"{gamma1:g} 1/s"
)
print(
    f"[LOSS] K3 = {args.K3:g} m^6/s, l_z = {args.l_z*1e9:g} nm "
    f"-> K3_2D = {K3_2D:.3e} m^4/s; gamma1 = {gamma1_text}; "
    f"in SO stage: {args.loss_in_SO and loss_active}",
    flush=True,
)


thermal.K_CUT_UM = args.k_cut
_k_nyq = np.pi / (args.grid_size * 1e6 / (args.N_grid - 1))
print(
    f"[CUTOFF] projector k_cut = "
    + (f"{args.k_cut:g} /um (set)" if args.k_cut is not None
       else f"{0.7 * _k_nyq:.3g} /um (0.7 x Nyquist {_k_nyq:.3g} /um)"),
    flush=True,
)


def kcut_tag():
    """Filename tag for a fixed projector cutoff ('' for the default)."""
    return "" if args.k_cut is None else f"kc{args.k_cut:g}_"


def loss_tag():
    """Filename tag for the loss settings ('' when no loss)."""
    if not loss_active:
        return ""
    tag = ""
    if args.K3 > 0:
        tag += f"K3{args.K3:g}_lz{args.l_z*1e9:g}nm_"
    if gamma1_auto:
        tag += "G1auto_"
        if scatter_loss_fraction != 1:
            tag += f"f{scatter_loss_fraction:g}_"
    elif gamma1 > 0:
        tag += f"G1{gamma1:g}_"
    return tag


seed = args.seed if args.seed is not None else np.random.randint(1_000_000)
torch.manual_seed(seed)
np.random.seed(seed)

trap_initial_ = Trap(omegax=box_length, omegay=box_length)
if box_trap:
    print('Using BoxTrap')
    trap_initial_ = BoxTrap(
        box_length=box_length,
        wall_height=wall_height
    )

config = parse_config("config.yaml")
contact = Contact(a_s=a_s)
contact2 = Contact(a_s=a_s2)

_process = psutil.Process(os.getpid())

live = None
if args.live_alpha:
    live = LiveAlpha(
        xlim=args.live_xlim,
        title=(
            f"T {temperature1:g} -> {temperature2:g}, N {N_particles1}, "
            f"VP {VP:g}, gamma {gamma:g}, a_s {a_s:g}, seed {seed}"
        ),
    )

live_v = None
if args.live_vortex:
    live_v = LiveVortex(
        np.linspace(-grid_size / 2, grid_size / 2, int(N_grid)) * 1e6,
        mask=args.live_mask,
        every_ms=args.live_vortex_every,
        sigma_um=args.live_vortex_sigma,
        title=(
            f"T {temperature1:g} -> {temperature2:g}, N {N_particles1}, "
            f"VP {VP:g}, gamma {gamma:g}, a_s {a_s:g}, seed {seed}"
        ),
    )


# ============================================================
# Utility functions
# ============================================================

def live_tap(cavity, t_offset, box_length_of_t=None):
    """Cavity to pass as monitor_cavity: also feeds the live windows, if on.

    box_length_of_t(t) (m, t within this propagation) sets the default
    vortex-counting mask.
    """
    if live is not None:
        cavity = live.tap(cavity, t_offset)
    if live_v is not None:
        cavity = live_v.tap(cavity, t_offset, box_length_of_t
                            or (lambda t: box_length))
    return cavity


def live_stage_done(stage):
    if live_v is not None:
        live_v.flush()
    if live is None:
        return
    live.flush()
    if live.n_recorded == 0:
        print(
            f"[LIVE] No alpha received during {stage}: the propagator did not "
            f"call monitor_cavity.get_alpha(psi, time=...).",
            flush=True,
        )


def print_mem(label):
    rss = _process.memory_info().rss / 1024**3
    print(f"[MEM] {label}: {rss:.3f} GB", flush=True)

def omega_of_t(t, omega_initial, omega_final, T_ramp, t_delay=0):
    if t is None:
        t = 0.0
    if t <= t_delay:
        return omega_initial
    if t >= t_delay + T_ramp:
        return omega_final
    x = (t - t_delay) / T_ramp
    s = 10*x**3 - 15*x**4 + 6*x**5
    diff = omega_final - omega_initial
    return  diff * s + omega_initial

def L_of_t(t, L_initial=15e-6, L_final=15e-6, T_ramp=10e-3, t_delay_trap_ramp=0):
    if t is None:
        t = 0.0
    if t < t_delay_trap_ramp:
        return L_initial
    if t < T_ramp+t_delay_trap_ramp:
        return L_initial + (L_final - L_initial) * (t-t_delay_trap_ramp) / T_ramp
    return L_final


def lattice_ramp(
    t,
    T_ramp=8e-3,
    t_delay=0,
    VP=4,
):
    """
    Smooth quintic ramp:
        0 -> VP
    """

    if t is None:
        t = 0.0

    if t <= t_delay:
        return 0.0

    if t >= t_delay + T_ramp:
        return VP

    x = (t - t_delay) / T_ramp

    s = (
        10 * x**3
        - 15 * x**4
        + 6 * x**5
    )

    return VP * s


def lattice_static(t, VP=4):
    return VP


def lattice_linear(t, VP=4, VP_end=4, T_ramp=1e-3):
    """Linear VP -> VP_end over T_ramp, then hold (t from the quench)."""
    if t is None or t <= 0:
        return VP
    if t >= T_ramp:
        return VP_end
    return VP + (VP_end - VP) * t / T_ramp



def cavity_probe_chirp(
    t,
    t_probe_delay,
    f_probe_min,
    f_probe_max,
    amplitude,
    probe_duration,
    phase=0.0,
):
    if t < t_probe_delay:
        return 0.0

    tau = t - t_probe_delay

    if tau > probe_duration:
        return 0.0

    k = (f_probe_max - f_probe_min) / probe_duration

    phase_t = 2 * np.pi * (
        f_probe_min * tau
        + 0.5 * k * tau**2
    ) + phase

    return amplitude * np.cos(phase_t)


def cavity_probe_step(
    t,
    t_probe_delay,
    amplitude,
    probe_duration,
):  
    if t < t_probe_delay:
        return 0.0

    tau = t - t_probe_delay

    if tau > probe_duration:
        return 0.0
    return amplitude


cavity_probe = lambda t: cavity_probe_chirp(
    t,
    t_probe_delay=t_probe_delay,
    f_probe_min=f_probe_min,
    f_probe_max=f_probe_max,
    amplitude=probe_amplitude,
    probe_duration=probe_duration,
)
cavity_probe = lambda t: cavity_probe_step(
    t,
    t_probe_delay=t_probe_delay,
    amplitude=probe_amplitude,
    probe_duration=probe_duration,
)


# Ramp starts immediately.
lattice_ramp_ = lambda t: lattice_ramp(
    t,
    T_ramp=T_ramp_TP,
    t_delay=0,
    VP=VP,
)


# ============================================================
# Cavity factory: old standing-wave pump or polarized pump
# ============================================================

def make_cavity(lattice_depth):
    """
    Build the pumped cavity for the selected --pump_scheme.

    lattice_depth keeps the same meaning in both schemes: the depth
    (in Er) of the lin||lin standing wave the same pump power would make.
    """
    common = dict(
        lattice_depth=lattice_depth,
        cavity_detuning=detuning,
        atomic_detuning=atomic_detuning,
        cavity_decay=150e3,
        cavity_coupling=1.95e6,
        cavity_angle=cavity_angle,
        pump_angle=pump_angle,
    )

    if use_legacy_cavity:
        return DispersiveCavity(**common)

    return CrossPolarizedCavity(
        **common,
        pump_scheme=pump_scheme,
        pump_polarization_in=pump_pol_in,
        pump_polarization_out=pump_pol_out,
        cavity_modes=args.cavity_modes,
        vector_shift_ratio=args.vector_shift_ratio,
    )


def pump_tag():
    """
    Filename tag for the pump configuration. Empty for the legacy
    standing-wave pump at the old geometry, so existing caches and
    result names stay valid.
    """
    if use_legacy_cavity and args.pump_angle_deg == 90 and args.cavity_angle_deg == 0:
        return ""

    cav = make_cavity(0.0)

    if isinstance(cav, DispersiveCavity):
        return f"SW_pa{args.pump_angle_deg:g}_ca{args.cavity_angle_deg:g}_"

    tag = (
        f"{'LpL' if pump_scheme == 'lin_perp_lin' else 'POL'}_"
        f"pa{args.pump_angle_deg:g}_ca{args.cavity_angle_deg:g}_"
        f"pin{np.degrees(cav.chi_in):g}_pout{np.degrees(cav.chi_out):g}_"
        f"m{''.join(m[0] for m in cav.modes)}_"
    )
    if args.vector_shift_ratio != 0:
        tag += f"rv{args.vector_shift_ratio:g}_"
    return tag


if not use_legacy_cavity:
    print(make_cavity(0.0).describe(), flush=True)


# ============================================================
# Thermal-state cache
# ============================================================

def get_or_make_thermal_state(
    temperature,
    N_particles,
    gamma,
    thermalization_time,
    grid_size,
    box_length,
    trap,
    cavity_monitor,
    seed,
    imaginary_steps=500,
    N_grid=256,
    cache_dir="thermal_states",
):
    """
    Load the thermal state if it already exists.

    Otherwise:
        1. thermalize
        2. take final state
        3. save final state
        4. return it
    """

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    cache_path = cache_dir / (
        f"thermal_"
        f"{kcut_tag()}"
        f"T{temperature:g}_"
        f"N{N_particles}_"
        f"gamma{gamma:g}_"
        f"therm{thermalization_time * 1e3:g}ms_"
        f"grid{grid_size * 1e6:g}um_"
        f"box{box_length * 1e6:g}um.pt"
    )

    # --------------------------------------------------------
    # Cached state exists
    # --------------------------------------------------------

    if cache_path.exists():

        print(
            f"[THERMAL] Loading cached state:\n"
            f"          {cache_path}",
            flush=True,
        )

        state = torch.load(
            cache_path,
            map_location="cpu",
            weights_only=False,
        )

        return state

    # --------------------------------------------------------
    # Otherwise generate thermal state
    # --------------------------------------------------------

    print(
        "[THERMAL] No cached state found.",
        flush=True,
    )

    print(
        f"[THERMAL] Generating thermal state:\n"
        f"          {cache_path}",
        flush=True,
    )

    print(
        f"[THERMAL] Seed = {seed}",
        flush=True,
    )

    result = get_thermal_state(
        temperature,
        thermalization_time=thermalization_time,

        grid_size=grid_size,
        N_particles=N_particles,

        monitor_cavity=cavity_monitor,
        monitor_every=monitor_every_th,

        gamma=gamma,
        contact_as=a_s,
        N_grid=N_grid,

        trap=trap,

        seed=seed,

        imaginary_steps=imaginary_steps,

        J=0,
    )

    state = result["states"][-1]

    # Store on CPU so cache does not depend on GPU/device.
    torch.save(
        state.detach().cpu(),
        cache_path,
    )

    print(
        f"[THERMAL] Saved thermal state:\n"
        f"          {cache_path}",
        flush=True,
    )

    return state


# ============================================================
# SO cache path
# ============================================================

def gamma_thermal_tag():
    """Filename tag if the thermal state used another damping ('' if not)."""
    return "" if gamma_thermal == gamma else f"gth{gamma_thermal:g}_"


def get_SO_cache_path(
    temp1,
    N_particles,
    gamma,
    VP,
    T_ramp_TP,
    t_delay_temp1,
    grid_size,
    box_length,
    cache_dir,
):
    """
    Construct filename for the self-organized preparation.

    Notice that temp2 is deliberately NOT part of the filename:
    the same SO initial state can therefore be used for many
    different temperature quenches.
    """

    cache_dir = Path(cache_dir)

    cache_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    return cache_dir / (
        f"SO_"
        f"{pump_tag()}"
        f"{loss_tag() if args.loss_in_SO else ''}"
        f"{kcut_tag()}"
        f"{gamma_thermal_tag()}"
        f"T{temp1:g}_"
        f"N{N_particles}_"
        f"gamma{gamma:g}_"
        f"VP{VP:g}_"
        f"Tramp{T_ramp_TP * 1e3:g}ms_"
        f"tSO{t_delay_temp1 * 1e3:g}ms_"
        f"grid{grid_size * 1e6:g}um_"
        f"box{box_length * 1e6:g}um.pt"
    )


# ============================================================
# Helper for caching arrays/tensors
# ============================================================

def cpu_copy(x):
    """
    Make something safe for torch.save without leaving
    GPU tensors in the cache.
    """

    if x is None:
        return None

    if torch.is_tensor(x):
        return x.detach().cpu()

    return np.asarray(x)


# ============================================================
# Temperature quench:
#
#       thermal state
#            |
#            v
#        SO at T1
#            |
#         T1 -> T2
#
# ============================================================

def qTemp_SO(
    enable_temperature,
    gamma,

    temp1=75,
    temp2=30,

    t_delay_temp1=22e-3,

    final_time=50e-3,

    thermalization_time=50e-3,

    N_particles=int(20e3),

    init_state=None,
):

    # ========================================================
    # Build SO-cache filename
    # ========================================================

    SO_cache_path = get_SO_cache_path(
        temp1=temp1,
        N_particles=N_particles,
        gamma=gamma,
        VP=VP,
        T_ramp_TP=T_ramp_TP,
        t_delay_temp1=t_delay_temp1,
        grid_size=grid_size,
        box_length=box_length,
        cache_dir=args.SO_cache_dir,
    )

    print(
        f"[SO] Cache path:\n"
        f"     {SO_cache_path}",
        flush=True,
    )


    # ========================================================
    # Box stays constant during the temperature quench
    # ========================================================

    trap_dyn = Trap(
            omegax=lambda t: omega_of_t(t, box_length, final_length, T_ramp_trap, t_delay=0),
            omegay=lambda t: omega_of_t(t, box_length, final_length, T_ramp_trap, t_delay=0),
        )
    if box_trap:
        print('Using BoxTrap')
        trap_dyn = BoxTrap(box_length=lambda t: L_of_t(t, box_length, 
            final_length, T_ramp_trap, t_delay_trap_ramp=0), 
        wall_height=wall_height)


    # ========================================================
    # Cavity for first part:
    #
    #     VP : 0 -> VP
    #
    # ========================================================

    cavity1 = make_cavity(lattice_ramp_)

    cavity_monitor1 = CavityMonitor(
        cavity1
    )


    # ========================================================
    # Decide where initial SO state comes from
    #
    # Priority:
    #
    #   1. explicit init_state
    #   2. --preload_SO cache
    #   3. thermal state -> propagate SO
    #
    # ========================================================

    res1 = None
    state = None


    # ========================================================
    # CASE 1:
    # Explicitly supplied self-organized state
    # ========================================================

    if init_state is not None:

        print(
            "[SO] Using explicitly supplied init_state.",
            flush=True,
        )

        print(
            "[SO] Skipping thermalization.",
            flush=True,
        )

        print(
            "[SO] Skipping first propagate_bilayer_sgpe.",
            flush=True,
        )

        state = init_state

        # Minimal res1 for compatibility with downstream code.
        res1 = {
            "states": [state],
            "alpha": np.array([]),
            "times": np.array([]),
        }


    # ========================================================
    # CASE 2:
    # Load cached SO state
    #
    # This skips BOTH:
    #   thermalization
    #   first propagate_bilayer_sgpe
    # ========================================================

    elif args.preload_SO and SO_cache_path.exists():

        print(
            f"[SO] Loading cached self-organized state:\n"
            f"     {SO_cache_path}",
            flush=True,
        )

        print(
            "[SO] Skipping thermalization.",
            flush=True,
        )

        print(
            "[SO] Skipping first propagate_bilayer_sgpe.",
            flush=True,
        )

        cached_SO = torch.load(
            SO_cache_path,
            map_location="cpu",
            weights_only=False,
        )

        state = cached_SO["state"]

        alpha1 = cached_SO.get(
            "alpha",
            np.array([]),
        )

        times1 = cached_SO.get(
            "times",
            np.array([]),
        )

        # Minimal reconstruction of result1.
        res1 = {
            "states": [state],
            "alpha": (
                alpha1
                if alpha1 is not None
                else np.array([])
            ),
            "times": (
                times1
                if times1 is not None
                else np.array([])
            ),
            # Present only in caches written by script6.
            "N": cached_SO.get("N", None),
            "order": cached_SO.get("order", None),
            "Delta_tilde": cached_SO.get("Delta_tilde", None),
            "gamma1_t": cached_SO.get("gamma1_t", None),
        }

        if live is not None:
            live.add_trace(
                res1["times"],
                res1["alpha"],
                t_offset=-t_delay_temp1,
            )

        print(
            "[SO] Cached SO state loaded.",
            flush=True,
        )


    # ========================================================
    # CASE 3:
    # Need to prepare SO state from thermal state
    # ========================================================

    else:

        if args.preload_SO and not SO_cache_path.exists():

            print(
                "[SO] --preload_SO requested, "
                "but no matching cache exists.",
                flush=True,
            )

            print(
                "[SO] Preparing SO state and saving it "
                "for the next run.",
                flush=True,
            )


        # ----------------------------------------------------
        # Get thermal state
        # ----------------------------------------------------

        print_mem(
            "before thermal"
        )

        if enable_temperature:

            # Cavity object is only being supplied to the
            # thermal routine in the same way as your previous
            # implementation.
            thermal_cavity = DispersiveCavity(
                lattice_depth=lattice_ramp_,
                cavity_detuning=detuning,
                **config["potentials"]["cavity"],
            )

            thermal_cavity_monitor = CavityMonitor(
                thermal_cavity
            )

            state_thermal = get_or_make_thermal_state(
                temperature=temp1,

                N_particles=N_particles,

                gamma=gamma_thermal,

                thermalization_time=thermalization_time,

                grid_size=grid_size,
                box_length=box_length,

                trap=trap_initial_,

                cavity_monitor=thermal_cavity_monitor,

                seed=seed,
                N_grid=N_grid,

                imaginary_steps=imaginary_steps,

                cache_dir=args.thermal_cache_dir,
            )

        else:

            state_thermal = get_BEC(
                0,
                500,
                N_grid=N_grid,
                trap=trap_initial_,
                N_particles=N_particles,
                grid_size=grid_size,
            )[1]


        print_mem(
            "after thermal"
        )


        # ----------------------------------------------------
        # Construct bilayer from thermal state
        # ----------------------------------------------------

        bilayer, pots1, pots2, P1, P2 = make_bilayer(
            state_thermal,
            state_thermal,
            seed,
            trap=trap_initial_,
            N_grid=N_grid,
            N_particles=N_particles,

            grid_size=grid_size,
        )


        # ----------------------------------------------------
        # Chemical potential for first evolution
        # ----------------------------------------------------

        mu1 = estimate_mu(
            bilayer.layer1,
            [
                trap_initial_,
                contact,
            ],
        )


        # ----------------------------------------------------
        # First propagation:
        #
        #       self-organization at T1
        #
        # ----------------------------------------------------

        print(
            "[SO] Running first propagate_bilayer_sgpe...",
            flush=True,
        )

        res1 = propagate_sgpe_loss(
            bilayer.layer1,
            final_time=t_delay_temp1,
            time_step=dt,
            temperature=(temp1 if enable_temperature else 0),
            gamma=(gamma if enable_temperature else 0),
            chemical_potential=mu1,
            potentials=[
                trap_initial_,
                contact,
                cavity1,
            ],
            projector=P1,
            K3_2D=(K3_2D if args.loss_in_SO else 0.0),
            gamma1=(gamma1 if args.loss_in_SO else 0.0),
            light_cavity=(cavity1 if gamma1_auto and args.loss_in_SO else None),
            scatter_loss_fraction=scatter_loss_fraction,
            monitor_cavity=live_tap(cavity1, t_offset=-t_delay_temp1,
                                    box_length_of_t=lambda t: box_length),
            monitor_every=monitor_every,
        )

        live_stage_done("the SO stage")


        # ----------------------------------------------------
        # Final SO state
        # ----------------------------------------------------

        state = res1["states"][-1]


        # ====================================================
        # ALWAYS save the SO preparation after it was generated
        #
        # Only final state is stored, not every intermediate
        # GPE state.
        #
        # alpha + times are kept so we can reconstruct a
        # minimal res1 on later runs.
        # ====================================================

        SO_data = {
            "state": cpu_copy(state),

            "alpha": cpu_copy(
                res1.get("alpha", None)
            ),

            "times": cpu_copy(
                res1.get("times", None)
            ),

            # Useful metadata
            "temperature1": temp1,
            "N_particles": N_particles,
            "gamma": gamma,
            "VP": VP,

            "T_ramp_TP": T_ramp_TP,
            "t_delay_temp1": t_delay_temp1,

            "grid_size": grid_size,
            "box_length": box_length,

            "thermalization_time": thermalization_time,

            "seed": seed,

            # script6 additions
            "N": res1.get("N", None),
            "order": res1.get("order", None),
            "Delta_tilde": res1.get("Delta_tilde", None),
            "gamma1_t": res1.get("gamma1_t", None),
            "K3": args.K3 if args.loss_in_SO else 0.0,
            "l_z": args.l_z,
            "gamma1": args.gamma1 if args.loss_in_SO else 0.0,
            "scatter_loss_fraction": scatter_loss_fraction,
            "a_s": a_s,
            "N_grid": N_grid,
            "cavity_detuning": cavity_detuning,
            "atomic_detuning": atomic_detuning,
            "wall_height": wall_height,
        }


        torch.save(
            SO_data,
            SO_cache_path,
        )


        print(
            f"[SO] Saved final SO state + alpha + times:\n"
            f"     {SO_cache_path}",
            flush=True,
        )

        print_mem(
            "after SO preparation"
        )


    # ========================================================
    # At this point `state` is always the state immediately
    # before the T1 -> T2 quench.
    # ========================================================

    if state is None:
        raise RuntimeError(
            "Failed to prepare/load the self-organized state."
        )


    # ========================================================
    # Second propagation:
    #
    #         T1 -> T2
    #
    # Lattice is now fixed at VP.
    # ========================================================

    if args.VP_end is None:
        lattice_static_ = lambda t: lattice_static(
            t,
            VP=VP,
        )
    else:
        T_VP = args.T_VP_ramp or (final_time - t_delay_temp1)
        lattice_static_ = lambda t: lattice_linear(
            t, VP=VP, VP_end=args.VP_end, T_ramp=T_VP,
        )
        print(f"[QUENCH] VP ramp {VP:g} -> {args.VP_end:g} over "
              f"{T_VP*1e3:g} ms", flush=True)


    cavity2 = make_cavity(lattice_static_)


    cavity_monitor2 = CavityMonitor(
        cavity2
    )


    # --------------------------------------------------------
    # Rebuild bilayer from final SO state
    # --------------------------------------------------------

    bilayer, pots1, pots2, P1, P2 = make_bilayer(
        state,
        state,

        seed,

        trap=trap_dyn,
        N_grid=N_grid,

        N_particles=N_particles,

        grid_size=grid_size,
    )


    # --------------------------------------------------------
    # Chemical potential for second evolution
    #
    # This preserves the behavior of your original script.
    # --------------------------------------------------------

    mu2 = estimate_mu(
        bilayer.layer1,
        [
            trap_dyn,
            contact2,
        ],
    )


    print(
        f"[QUENCH] Starting T = {temp1:g} -> {temp2:g}, "
        f"gamma = {gamma_quench:g}",
        flush=True,
    )

    print_mem(
        "before temperature quench"
    )


    res2 = propagate_sgpe_loss(
        bilayer.layer1,
        final_time=final_time - t_delay_temp1,
        time_step=dt,
        temperature=(temp2 if enable_temperature else 0),
        gamma=(gamma_quench if enable_temperature else 0),
        chemical_potential=mu2,
        potentials=[
            trap_dyn,
            contact2,
            cavity2,
        ],
        projector=P1,
        K3_2D=K3_2D,
        gamma1=gamma1,
        light_cavity=(cavity2 if gamma1_auto else None),
        scatter_loss_fraction=scatter_loss_fraction,
        monitor_cavity=live_tap(
            cavity2, t_offset=0.0,
            box_length_of_t=lambda t: L_of_t(
                t, box_length, final_length, T_ramp_trap,
                t_delay_trap_ramp=0)),
        monitor_every=monitor_every,
    )

    live_stage_done("the quench")

    print(
        f"[LOSS] After the quench: mean gamma1 = {res2['gamma1_t'].mean():.3g} 1/s, "
        f"final N = {res2['N'][-1]:.1f}",
        flush=True,
    )


    print_mem(
        "after temperature quench"
    )


    return (
        res1,
        res2,
        cavity_monitor1,
        cavity_monitor2,
    )


# ============================================================
# Run
# ============================================================



res1, res2, cm1, cm2 = qTemp_SO(
    enable_temperature=enable_temperature,
    gamma=gamma,
    temp1=temperature1,
    temp2=temperature2,
    t_delay_temp1=t_delay_temp1,
    final_time=final_time,
    thermalization_time=thermalization_time,
    N_particles=N_particles1,
    init_state=init_state,
)


# ============================================================
# Save full quench
# ============================================================

save_path = save_quench_run(
    output_dir=args.output_dir,

    temperature=temperature2,

    result1=res1,
    result2=res2,

    cavity_monitor1=cm1,
    cavity_monitor2=cm2,

    N_particles1=N_particles1,
    N_particles2=N_particles2,

    gamma=gamma,

    dt=dt,

    thermalization_time=thermalization_time,

    grid_size=grid_size,

    final_time1=t_delay_temp1,
    final_time2=final_time - t_delay_temp1,

    J=J,

    detuning=detuning,
    N_grid=N_grid,
    VP=VP,

    a_s=a_s,

    prefix=(f"Temp_Quench_{pump_tag()}{loss_tag()}"
            + (f"VPend{args.VP_end:g}_" if args.VP_end is not None else "")
            + kcut_tag()
            + gamma_thermal_tag()
            + (f"gq{gamma_quench:g}_" if args.gamma_quench is not None else "")
            + f"T1_{temperature1:g}_"),

    extra_attrs=dict(
        pump_scheme=pump_scheme,
        legacy_cavity=use_legacy_cavity,
        pump_angle_deg=args.pump_angle_deg,
        cavity_angle_deg=args.cavity_angle_deg,
        pump_pol_in_deg=(
            np.nan if args.pump_pol_in_deg is None else args.pump_pol_in_deg
        ),
        pump_pol_out_deg=(
            np.nan if args.pump_pol_out_deg is None else args.pump_pol_out_deg
        ),
        cavity_modes=(
            "out_of_plane" if use_legacy_cavity
            else ",".join(make_cavity(0.0).modes)
        ),
        vector_shift_ratio=args.vector_shift_ratio,
        temperature1=temperature1,
        seed=seed,
        VP_end=(np.nan if args.VP_end is None else args.VP_end),
        k_cut=(np.nan if args.k_cut is None else args.k_cut),
        gamma_quench=gamma_quench,  # damping after the quench (gamma: prep)
        gamma_thermal=gamma_thermal,  # damping of the thermalization stage
        k_cut_default=0.7 * _k_nyq,
        T_VP_ramp=(np.nan if args.VP_end is None
                   else (args.T_VP_ramp or (final_time - t_delay_temp1))),
        K3=args.K3,
        l_z=args.l_z,
        K3_2D=K3_2D,
        gamma1=float(res2["gamma1_t"].mean()),  # time average after the quench
        gamma1_mode="auto" if gamma1_auto else "fixed",
        scatter_loss_fraction=scatter_loss_fraction,
        loss_in_SO=bool(args.loss_in_SO),
        a_s2=a_s2,
        box_length=box_length,
        final_length=final_length,
        T_ramp_trap=T_ramp_trap,
        cavity_detuning=cavity_detuning,
        atomic_detuning=atomic_detuning,
        wall_height=wall_height,
        temperature_unit_nK=5.5815,  # hbar^2/(m_Rb87 (1 um)^2 kB)
        script="script6",
    ),
)


# ============================================================
# Per-step monitors (new in script6): N(t), Theta(t), Delta_tilde(t)
# ============================================================

import h5py

with h5py.File(save_path, "a") as h5file:
    monitor = h5file.create_group("monitor")
    for stage, res in (("pump_ramp", res1), ("post_quench", res2)):
        for key in ("N", "order", "Delta_tilde", "gamma1_t"):
            value = res.get(key, None)
            if value is None:
                continue
            value = np.asarray(value)
            if value.size == 0:
                continue
            monitor.create_dataset(
                f"{key}_{stage}",
                data=value,
                compression="gzip",
                compression_opts=4,
                shuffle=True,
            )
    monitor.attrs["N"] = "physical atom number after every time step"
    monitor.attrs["order"] = "Theta = sum |psi|^2 f dx dy (scales with N/N0)"
    monitor.attrs["Delta_tilde"] = "shifted cavity detuning (Hz), Delta_c - U0 N <cos^2>"
    monitor.attrs["gamma1_t"] = "density-averaged one-body loss rate (1/s)"


print(
    f"[DONE] Saved quench run to:\n"
    f"       {save_path}",
    flush=True,
)