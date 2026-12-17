"""
Single-layer number-conserving SGPE with physical atom-loss channels.

This reproduces, step by step, what `bilayer_v5.propagate_bilayer_sgpe` does for
layer 1 with J = 0 and evolve_layer2 = False (the configuration used by
aging/script5.py). With K3_2D = 0 and gamma1 = 0 it gives bit-identical results
for the same torch seed.

On top of that, after every step a local loss step is applied:

    dn/dt = -K3_2D n^3 - gamma1 n          (n = physical 2D density, m^-2)

solved exactly over one step:

    n -> n * exp(-gamma1 dt) / sqrt(1 + 2 K3_2D n^2 dt)

The thermal damping/noise remain number-conserving (tangent-projected, then
renormalized), but the renormalization target follows the atom number left
after the losses. So N(t) changes only through the loss channels.

The wavefunction is kept normalized to N(t)/N0, where N0 = gas.N_particles.
All TorchGPE potentials (Contact, DispersiveCavity, CrossPolarizedCavity)
multiply |psi|^2 by N0, so they automatically see the physical density
N(t)|psi_normalized|^2. The noise amplitude also stays correct, since it
refers to psi_phys = sqrt(N0) psi.

Three-body rate for a quasi-2D gas with a harmonic-oscillator axial ground
state of width l_z:   K3_2D = K3 / (sqrt(3) * pi * l_z^2).
"""

from __future__ import annotations

import math

import numpy as np
import torch
from tqdm.auto import trange

from torchgpe_v2.bec2D.bilayer_v5 import (
    _prepare_potentials,
    _evaluate_total_potential,
)


def three_body_2d_coefficient(K3, l_z):
    """K3 (m^6/s) -> K3_2D (m^4/s) for a Gaussian axial profile of width l_z (m)."""
    return K3 / (math.sqrt(3.0) * math.pi * l_z**2)


@torch.no_grad()
def propagate_sgpe_loss(
    gas,
    final_time,
    time_step,
    temperature,
    gamma,
    chemical_potential=0.0,
    potentials=None,
    projector=None,
    K3_2D=0.0,
    gamma1=0.0,
    monitor_cavity=None,
    monitor_every=10,
    leave_progress_bar=False,
):
    """
    Args:
        gas: Gas with normalize_on_assignment=False (as built by thermal.make_bilayer).
        final_time, time_step: SI seconds.
        temperature: dimensionless (units of hbar*gas.adim_pulse/kB).
        gamma: SGPE damping.
        chemical_potential: kept for signature compatibility. It cancels in the
            tangent-projected damping, so it has no effect.
        potentials: TorchGPE potentials.
        projector: momentum-space projector (same as bilayer_v5).
        K3_2D: 2D three-body loss coefficient (m^4/s).
        gamma1: one-body loss rate (1/s).
        monitor_cavity: cavity potential; alpha, Theta, Delta_tilde recorded every step.
        monitor_every: store psi every this many steps.

    Returns dict with keys
        gas, times, alpha, states  (same meaning as bilayer_v5)
        N          : physical atom number after every step
        order      : Theta(t) = sum |psi|^2 f dx dy (complex, per cavity mode)
        Delta_tilde: dispersively shifted cavity detuning (Hz)
    """
    potentials = [] if potentials is None else potentials

    gamma = float(gamma)
    temperature = float(temperature)
    chemical_potential = float(chemical_potential)
    K3_2D = float(K3_2D)
    gamma1 = float(gamma1)

    if final_time <= 0 or time_step <= 0:
        raise ValueError("final_time and time_step must be positive.")
    if gamma < 0 or temperature < 0 or K3_2D < 0 or gamma1 < 0:
        raise ValueError("gamma, temperature, K3_2D, gamma1 must be non-negative.")
    if getattr(gas, "normalize_on_assignment", False):
        raise ValueError("gas must have normalize_on_assignment=False, "
                         "otherwise every assignment undoes the losses.")

    psi = gas.psi.clone()
    N0 = float(gas.N_particles)

    n_steps = max(1, int(round(float(final_time) / float(time_step))))
    dt_SI = float(final_time) / n_steps
    dt = dt_SI * float(gas.adim_pulse)

    dx = float(gas.dx)
    dy = float(gas.dy)
    cell_area = dx * dy
    l0 = float(gas.adim_length)

    device = psi.device
    real_dtype = psi.real.dtype
    complex_dtype = psi.dtype
    nx, ny = psi.shape

    prepared = _prepare_potentials(gas, potentials)
    static_linear, dynamic_linear, static_nonlinear, dynamic_nonlinear = prepared

    def update_internal_time_dependence(pots, time_SI):
        for p in pots:
            if hasattr(p, "update_time"):
                p.update_time(time_SI)

    kx = 2 * torch.pi * torch.fft.fftfreq(nx, d=dx, device=device, dtype=real_dtype)
    ky = 2 * torch.pi * torch.fft.fftfreq(ny, d=dy, device=device, dtype=real_dtype)
    KX, KY = torch.meshgrid(kx, ky, indexing="ij")
    kinetic = 0.5 * (KX**2 + KY**2)
    kinetic_half = torch.exp(-0.5j * kinetic * dt)

    if projector is not None:
        projector = projector.to(device=device, dtype=complex_dtype)

    def kinetic_half_step(p):
        return torch.fft.ifftn(kinetic_half * torch.fft.fftn(p))

    def project(field):
        if projector is None:
            return field
        return torch.fft.ifftn(torch.fft.fftn(field) * projector)

    def inner(a, b):
        return torch.sum(torch.conj(a) * b) * cell_area

    def tangent_project(p, field):
        norm = inner(p, p).real.clamp_min(1e-30)
        return field - p * inner(p, field) / norm

    def kinetic_action(p):
        return torch.fft.ifftn(kinetic * torch.fft.fftn(p))

    def potential_step(p, time_SI):
        gas.psi = p
        total = static_linear.clone()
        for pot in dynamic_linear:
            total = total + pot.get_potential(*gas.coordinates, time_SI)
        update_internal_time_dependence(static_nonlinear, time_SI)
        for pot in static_nonlinear:
            total = total + pot.potential_function(*gas.coordinates, p)
        for pot in dynamic_nonlinear:
            total = total + pot.potential_function(*gas.coordinates, p, time_SI)
        return p * torch.exp(-1j * total * dt)

    def dissipative_drift(p, time_SI):
        if gamma == 0:
            return torch.zeros_like(p)
        gas.psi = p
        update_internal_time_dependence(static_nonlinear, time_SI)
        update_internal_time_dependence(dynamic_nonlinear, time_SI)
        local = _evaluate_total_potential(gas, time_SI, prepared).real
        Kpsi = kinetic_action(p) + local * p - chemical_potential * p
        return project(-gamma * tangent_project(p, Kpsi))

    def complex_normal():
        re = torch.randn((nx, ny), device=device, dtype=real_dtype)
        im = torch.randn((nx, ny), device=device, dtype=real_dtype)
        return (re + 1j * im).to(complex_dtype) / math.sqrt(2)

    def stochastic_increment(p):
        if gamma == 0 or temperature == 0:
            return torch.zeros_like(p)
        amplitude = math.sqrt(2.0 * gamma * temperature * dt / (N0 * cell_area))
        return tangent_project(p, project(amplitude * complex_normal()))

    def norm_of(p):
        return torch.sum(torch.abs(p) ** 2) * cell_area

    def normalize(p, target):
        return p * torch.sqrt(target / norm_of(p).real.clamp_min(1e-30))

    loss_on = K3_2D > 0 or gamma1 > 0
    one_body_factor = math.exp(-0.5 * gamma1 * dt_SI)
    # physical 2D density (m^-2) = density_scale * |psi|^2
    density_scale = N0 / l0**2

    def loss_step(p):
        factor = one_body_factor
        if K3_2D > 0:
            n = density_scale * torch.abs(p) ** 2
            factor = factor * (1.0 + 2.0 * K3_2D * n**2 * dt_SI) ** (-0.25)
        return p * factor

    norm_target = norm_of(psi)

    states, times, alphas = [], [], []
    N_t, order_t, Dtilde_t = [], [], []

    for step in trange(n_steps, leave=leave_progress_bar, desc="SGPE + loss"):
        time_SI = step * dt_SI
        time_mid_SI = time_SI + 0.5 * dt_SI

        # 1. Hamiltonian split step (midpoint time)
        psi = kinetic_half_step(psi)
        psi = potential_step(psi, time_mid_SI)
        psi = kinetic_half_step(psi)

        # 2. number-conserving damping
        if gamma != 0:
            psi = psi + dissipative_drift(psi, time_mid_SI) * dt

        # 3. number-conserving noise
        if gamma != 0 and temperature != 0:
            psi = psi + stochastic_increment(psi)

        # 4. remove numerical norm drift of steps 2-3
        if gamma != 0 or temperature != 0:
            psi = normalize(psi, norm_target)

        # 5. physical losses: the only thing allowed to change N
        if loss_on:
            psi = loss_step(psi)
            norm_target = norm_of(psi)

        gas.psi = psi

        if not bool(torch.isfinite(psi).all()):
            raise RuntimeError(f"SGPE became non-finite at step {step}, t={time_SI:.6e} s.")

        # 6. monitoring
        if monitor_cavity is not None:
            if step % monitor_every == 0:
                states.append(psi.detach().cpu().clone())

            t_now = (step + 1) * dt_SI
            alpha_now = monitor_cavity.get_alpha(gas.psi, time=t_now)
            times.append(t_now)
            alphas.append(alpha_now.detach().cpu())

            order_t.append((monitor_cavity.get_order(gas.psi) * cell_area).detach().cpu())
            Dtilde_t.append(float(monitor_cavity._cavity_detuning_tilde) / (2 * np.pi))

        N_t.append(float(norm_of(psi).real) * N0)

        if step % 1000 == 0:
            print(f"[SGPE+loss] step {step}/{n_steps}, t={time_SI*1e3:.2f} ms, "
                  f"N={N_t[-1]:.1f}", flush=True)

    for pot in potentials:
        if hasattr(pot, "on_propagation_end"):
            pot.on_propagation_end()

    return {
        "gas": gas,
        "times": torch.tensor(times, dtype=torch.float64),
        "alpha": torch.stack(alphas) if alphas else torch.empty(0, dtype=torch.complex128),
        "states": states,
        "N": np.asarray(N_t),
        "order": torch.stack(order_t).numpy() if order_t else np.array([]),
        "Delta_tilde": np.asarray(Dtilde_t),
    }
