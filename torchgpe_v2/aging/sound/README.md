# Sound vs vortices after a pump quench, read from the cavity light

This folder holds the run scripts and the analysis behind one question: **after a quench, how much of a 2D superfluid's relaxation is carried by sound waves and how much by vortices, and can the cavity light tell the two apart?** Every number in the results table below can be regenerated from these scripts and the stored runs.

The simulation code itself is `../script7.py`, the stochastic Gross–Pitaevskii (SGPE) pump-quench script. This folder only wraps it with fixed parameters and analyses its output.

---

## 1. The idea

**Physics background.** A quench throws a 2D Bose gas far from equilibrium. It then relaxes, or "coarsens", towards long-range phase order through two channels:

- **Sound (phonons / phase waves).** Smooth, compressible flow. In the non-thermal fixed-point (NTFP) picture, waves alone can drive coarsening with ℓ ∝ t^{1/2} and no defects at all.
- **Vortices.** Topological defects, i.e. incompressible flow. Coarsening proceeds by vortex–antivortex annihilation and vortices leaving through the edge. The classical picture (Bray) is ℓ ∝ (t/ln t)^{1/2}, i.e. z ≈ 2 with logarithmic corrections.

Both pictures have support. Experiments image the gas destructively, one time point per cloud, and have not tuned the quench energy from a regime with no vortices to one full of them while tracking both channels in the same system. A recent Hadzibabic-group paper names "disentangling the roles of waves and vortices during coarsening" as an open problem.

**Our platform.** A 2D ⁸⁷Rb gas sits in a box inside an optical cavity and is pumped from the side (lin⊥lin). Above a threshold pump strength the atoms self-organize into a checkerboard and scatter pump light into the cavity, so the intracavity photon number |α|² is large.

The quench works as follows:

1. Ramp the pump deep (VP_high). The gas fragments into weakly coupled lattice sites whose phases randomize.
2. Ramp the pump down to VP_low within a time T_ramp_down. The sites reconnect and the random phases leave sound and vortices behind.
3. Hold, and watch the cavity light continuously.

The probe is **non-destructive and continuous**: the same cloud is observed before, during and after the quench. That is the main advantage over imaging.

**What the light shows (simulations in this folder):**

| Signal in the light | Carried by | Script |
|---|---|---|
| Ringing of the shot-averaged light, phase-locked to the quench (0.55 kHz at 8 µm) | sound | `ramp_scan.py`, `crossover.py` |
| Shot-to-shot spread of the light **after dividing each shot by its own pre-quench light** | vortex number: about +0.07–0.10 % of the light per vortex | `selfnorm.py` |
| Single steps in the light (−1 photon per exit, −2 per pair annihilation) | individual vortex events: only resolvable in the 8 µm box | `steps_ev2.py`, `steps24_trig.py` |
| Photons after a weak pump "kick", with the pump below threshold | phase coherence g1² at r ≈ 1.6–4 µm | `readout_calib.py` |

**Knobs:**

- **VP_high** (quench energy): 12 → 50 E_r goes from wave-dominated (≈ 0 free vortices) to defect-rich (≈ 17 vortices).
- **T_ramp_down** (quench speed).
- **VP_low**: above threshold the cavity order is kept (protocol A); below threshold it is switched off (protocol B).
- **Temperature.**

**Not done yet** (see section 6):

- Use the non-destructive probe more fully: correlate early and late times **within one shot**. Two examples are early ringing vs later vortex decay, and two-time correlations of the vortex signal. Destructive imaging cannot measure either.
- Test what makes coarsening faster with cavity order on (cavity lattice or cavity dissipation).

---

## 2. The simulated experiment

### 2.1 Fixed physics (identical in every run)

| Quantity | Value | Where set |
|---|---|---|
| Atom | ⁸⁷Rb, 2D | script7 |
| Interactions | `--a_s 500` a₀ at the code's 1 µm reference thickness with `--l_z 200e-9` (≡ real Rb with 200 nm axial oscillator length) | script7 defaults |
| Trap | hard box, tanh walls 0.5 µm wide, `--wall_height 1000` | `BoxTrap` in `../thermal.py` |
| Pump | lin⊥lin scheme, pump at 90°, cavity at 0° (`CrossPolarizedCavity`) | script7 defaults |
| Cavity coupling g₀ | 2π × 1.95 MHz (hard-coded) | `make_cavity` in script7 |
| Cavity field decay κ | 2π × 150 kHz (hard-coded) | `make_cavity` |
| Pump–cavity detuning Δc | `--cavity_detuning=-0.05e6`, i.e. −2π × 50 kHz | wrappers |
| Pump–atom detuning Δa | `--atomic_detuning` = 90 GHz × (L/8 µm)² (scaled with N, see 2.2) | wrappers |
| Losses | three-body K₃ = 5.8e-42 m⁶/s; photon-scattering loss from pump + cavity light (`--gamma1 auto`) | script7 defaults |
| SGPE damping | γ = 0.1 during thermalization only (`--gamma 0.1 --gamma_high 0 --gamma_hold 0`). From the pump ramp-up on the evolution is closed (projected GPE plus losses): the gas relaxes on its own, no bath. | wrappers |
| Thermalization | 10 ms (`--thermalization_time` default) | |
| Time step | 1 µs; light |α|² and atom number stored every step | |
| Momentum cutoff | k_cut = 20 µm⁻¹ (above √2 k_L = 11.4 µm⁻¹) | |
| Detection | 7 % of the photons leaving the cavity: **131.9 counts per ms per intracavity photon** (= 2κ × 0.07) | `--detection` |
| Temperature unit | `--temperature 1` = 5.58 nK, so 10 / 15 / 20 / 25 → 56 / 84 / 112 / 140 nK | |

### 2.2 Box sizes

The 8 µm box is the reference: 10 000 atoms, Δa = 90 GHz.

Larger boxes keep the same 2D density, N ∝ L². To keep N·η² fixed, Δa is also scaled ∝ L², so that the bare distance from the self-organization threshold matches the 8 µm box.

| Box L | N | Δa | Grid side / points (dx ≈ 0.1 µm) |
|---|---|---|---|
| 8 µm | 10 000 | 90 GHz | 10 µm / 100 |
| 16 µm | 40 000 | 360 GHz | 20 µm / 200 |
| 24 µm | 90 000 | 810 GHz | 28 µm / 280 |

⚠ This scaling is not exactly equivalent. The 24 µm box gives about 600 photons, 31× the 8 µm light instead of 9×. Its organization is deeper and its random light line sits at 7.8 kHz instead of 4 kHz. Compare boxes qualitatively only.

### 2.3 Pump sequence

```
pump  0 ──(T_ramp_up 5 ms, smooth)──> VP_high ──(t_high 1 ms)──> ──(T_ramp_down, linear)──> VP_low ──(hold t_hold)──>
                                                                 ^ t = 0 of all "post_quench" data
```

- During the hold the pump rises slowly as VP_low · exp(3.8 s⁻¹ · t) (`--VP_hold_rate 3.8`). This follows the threshold as atoms are lost; 3.8 was tuned at T = 20 and used unchanged at other T.
- VP is in recoil energies E_r.
- The threshold at 24 µm lies between VP_low 6 and 8. At VP_low 4 and 6 the light is 0 and 0.9 photons, i.e. below or at threshold.

### 2.4 Protocols and data sets

**Protocol A: cavity order kept** (VP_low 8 or 12). Record the light for 25 ms.

**Protocol B: cavity order switched off** (VP_low 1.5, below threshold), with kick readouts of the phase coherence on the same gas. Settings:

- `--readout_every 4e-3 --readout_kick 0.2`
- defaults: `--readout_VP 1.5`, a 10 µs pulse, a 0.5 ms readout, photons counted 0.2–0.48 ms after the pulse, no damping during the readout.

How the readout works:

- The kick imprints a phase 0.2·cos(kx)cos(ky), which sends a fraction kick²/4 of the atoms to momentum √2 k_L.
- Those atoms fly over the rest at 8.3 µm/ms.
- The light at delay τ measures the phase coherence over a distance of 8.3 µm/ms × τ.
- `--readout_kick 0` is the matched control.

All runs are at T = 20 (112 nK) unless noted. Runs are stored under `$SGPE_RUNS`, default `/home/atomarray1/sgpe_runs`.

| Family | Box | Varied | Seeds | Frames stored | Output folder |
|---|---|---|---|---|---|
| 8 µm ramp × T scan | 8 | ramp 0.6 / 1.8 / 5.4 ms × T 10 / 15 / 20 / 25; VP_high 50, VP_low 8 | 1001–1150 (≈150 per condition) | no (`--no_states`) | `tempscan/out/T{T}/s*` (ramp 1.8), `tempscan/out_r/R{ramp}/T{T}/s*` |
| 8 µm frames | 8 | T 20, ramp 1.8 | 40 | every 0.1 ms | `tempscan/states/T20/s*` |
| 24 µm crossover (A) | 24 | VP_high 12 / 20 / 30 / 50, ramp 1.8; plus VP_high 50 at ramp 0.6 | 1001–1040 | seeds ≤ 1015, every 0.1 ms | `boxscan/out/L24/R{ramp}[_V{VP_high}]/T20/s*` |
| 16 µm | 16 | VP_high 50, ramp 1.8 | 1001–1040 | seeds ≤ 1015 | `boxscan/out/L16/R1.8/T20/s*` |
| VP_low scan | 24 | VP_low 4 / 6 / 12 (8 is the crossover set) | 1001–1010 | every 0.25 ms | `boxscan/out/L24/R1.8_Vl{VP_low}/T20/s*` |
| Readout (B) | 24 | VP_high 12 / 20 / 30 / 50, kick 0.2 every 4 ms | 1001–1020 | every 0.5 ms | `readout/out/L24_V{VP_high}_k0.2_e4/s*` |
| Readout pilot | 24 | kick 0.4 every 1 ms vs kick 0 | 1001 | every 0.5 ms | `readout/out/L24_V*_k0.4_e1`, `_k0_e1` |

In the 24 µm runs vortices are counted with `--mask_fraction 0.85`. In the 8 µm runs the default is 0.65.

The cache (`--cache_dir`) stores the thermal state and the state at the end of the VP_high hold, keyed by T, seed, VP_high and box. Runs that differ only in ramp time or VP_low therefore start directly at the quench.

### 2.5 HDF5 contents used here

| Dataset | Meaning |
|---|---|
| `cavity/alpha_post_quench` | Complex cavity field α every 1 µs from t = 0 (start of the ramp-down); \|α\|² = intracavity photons |
| `cavity/alpha_pump_ramp` | The same before the quench; its last 0.5–1 ms is each shot's **self-reference** |
| `monitor/N_post_quench` | Atom number every 1 µs |
| `monitor/vortices_post_quench`, `state_times_post_quench` | Vortex count (smoothed σ = 0.39 µm, centred square of mask_fraction × L) every `--save_every` ms |
| `states/post_quench` | ψ(x, y) frames (if stored) |
| `readout/time`, `photons_expected`, `photons_single_shot` | Protocol B: mean detected counts per readout, and one Poisson draw |

---

## 3. How to run

```bash
cd runs
./make_jobs.sh box     | xargs -P 4  -L 1 ./runbox_line.sh   # 24 µm crossover + 16 µm (GPU)
./make_jobs.sh vplow   | xargs -P 4  -L 1 ./runbox_line.sh   # VP_low scan (GPU)
./make_jobs.sh readout | xargs -P 4  -L 1 ./runreadout.sh    # protocol B (GPU)
./make_jobs.sh 8um     | xargs -P 16 -L 1 ./run8.sh          # 8 µm scan (CPU, ~1800 runs)
```

- `run8.sh SEED T RAMP [states]`: the 8 µm runs.
- `[VPH=..] [VPL=..] runbox.sh SEED T L RAMP [script7 args]`: the larger boxes. It skips runs whose output already exists.
- `runreadout.sh SEED VP_HIGH KICK [L] [EVERY_MS]`: protocol B.
- `make_jobs.sh` prints exactly the job lines that produced the existing data.

Paths come from `runs/env.sh` and `analysis/paths.py`. Override them with `SGPE_RUNS`, `ACCORDION_REPO` and `SGPE_PY`; the conda env is `torchfix`.

On the GPU, one 24 µm or 16 µm run with a cached thermal state takes about 1.5 min (`boxscan/timing24.txt`). The 8 µm runs are on CPU, one thread each.

---

## 4. Post-processing

All scripts are in `analysis/`. Run them with the `torchfix` python from any directory. They read from `$SGPE_RUNS` and write their `.npz`/`.npy` outputs next to the data.

### 4.1 Definitions used throughout

- **Times.** t is counted from the start of the ramp-down. Most analyses use τ = t − T_ramp_down, the time since the ramp ended.
- **Ground-truth vortex number.**
  - Smooth ψ with a Gaussian of σ = 0.39 µm, which removes the lattice-scale phase texture.
  - Count plaquette windings (`live_vortex.smooth`, `winding`).
  - The in-run counter uses the centred mask. `box_frames.py` recounts over the whole box minus 0.6 µm at the edge.
- **Sound vs vortex energy** (`box_frames.py`, `vortex_vs_sound.py`).
  - Take the coarse-grained field, w = √n v = Im(ψ* ∇ψ)/|ψ|.
  - Split it in k-space (Helmholtz decomposition) into a curl-free part, the compressible energy E_c (sound), and a divergence-free part, the incompressible energy E_i (vortices).
  - Energies are in nK per atom, with ħ²/(2m µm²) = 2.79 nK.
- **Coherence.**
  - g1(r) of the phase field ψ/|ψ| in the box interior (1 µm from the walls).
  - The analyses report g1 at 4 µm or averaged over r = 1.6–4 µm, and ℓ, the distance where g1 drops to 1/e.
- **Self-referencing** (`selfnorm.py`).
  - For each shot, take the light in 0.5 ms windows divided by N², and the pre-quench light (last 0.5 ms before the quench) divided by N².
  - At each τ, regress the relative light level across shots on the relative pre-quench level and keep the residual. This removes the 95–99 % of the spread inherited from the state before the quench.
  - Then correlate the residual with the true vortex number.
- **Phase-locked ringing (sound).**
  - Low-pass the shot-averaged light at 2.5 kHz and divide by its 4 ms running mean.
  - Either take the rms in a window (`crossover.py`) or fit A·e^{−τ/τ_d}·cos(2πfτ+φ) + slow background (`ramp_scan.py`).
  - Noise floor: the same statistic on shot residuals with random signs, i.e. what a finite number of shots gives with no phase-locked part.
- **Coarsening exponent.** Fit n_v ∝ τ^{−α} to the shot-mean vortex number for τ = 2–20 ms on log–log axes; bootstrap over shots.
- **Steps.**
  - Subtract the ensemble-mean light from each shot.
  - Step = mean over 0.2–1.2 ms after a true loss event minus the mean over 1.2–0.2 ms before.
  - Use isolated events only.
  - Compare against the same statistic at random times. "Detected" means below the 1st percentile of the random-time values, i.e. 1 % false positives.
  - `steps_ev2.py` (8 µm) also simulates 7 % Poisson photon counting.

### 4.2 Scripts and what they reproduce

| Script | Input | Output | Result |
|---|---|---|---|
| `vortex_vs_sound.py` | 8 µm frames | `tempscan/vvs.npz` | E_i, E_c, quantum pressure, light, n_v per frame |
| `vvs_fit.py` | `vvs.npz` | printed | Across shots at each time: light = c + a·E_i + b·E_c. Pooled 2.5–15 ms: a ≈ 1.9, b ≈ 2.2 photons per nK/atom; how many photons of the early light excess are attributable to vortices vs sound |
| `vvs_spec.py` | `vvs.npz` + frames | printed | Spectra of the light per time window (random line near 4 kHz vs the white photon-counting floor at 7 %); correlation of its band power with E_c, E_i |
| `vvs_amp.py` | `vvs.npz` + frames | printed | Light level regressed on E_i, E_c and the 4 kHz line power: the level follows E_i (partial r ≈ 0.5–0.7), not E_c; 4 kHz line decays at the same rate with or without vortices |
| `ramp_scan.py` | 8 µm ramp × T scan | `tempscan/ramp_scan.npz` | Ringing 0.55 kHz, damping 4–5 ms (ramp 1.8) and 6–8 ms (ramp 5.4) with no clear T dependence between 56 and 140 nK; the fits at ramp 0.6 ms are unstable. Also the spread of the light level and its vortex-explained part |
| `cond_ring.py` | same | printed | Shots with more vortices ring less (13.8 vs 10.1 %, 29.3 vs 16.2 %) with the same damping: one quench energy is split between sound and vortices |
| `steps_ev2.py "<glob>" RAMP` | 8 µm runs | printed | 8 µm, τ > 7 ms, counted at 7 %: exits −1.0 photon, 43 % detected at 1 % false positives; pairs −2.0 photons, 6/6 detected |
| `box_frames.py L R [glob] [out] [step]` | frames | `boxscan/frames_L{L}_R{R}.npz` | Ground truth per frame: n_v, E_i, E_c, ℓ, g1(r) |
| `crossover.py` | 24 µm crossover set (calls `box_frames.py`) | `boxscan/crossover.npy` + table | The crossover table in section 5 |
| `selfnorm.py` | 24 µm crossover set | printed | Self-referenced residual vs n_v: r = 0.6–0.84 within a condition; pooled var = 0.023 + 0.0058·n_v (%²), R² = 0.76 |
| `coarsening_alpha.py` | VP_low scan + crossover + readout | `boxscan/alpha.npy` | α with and without cavity order |
| `readout_calib.py` | readout runs (calls `box_frames.py`) | `readout/frB_V*.npz`, `readout_rows.npy` | counts = 68·g1² + 3.2, R² = 0.93 |
| `steps24_trig.py [COND] [TMIN] [L]` | 16 / 24 µm runs | `boxscan/steps24/trig_*.png/.npz` | Single-vortex steps **not** resolvable at 16 and 24 µm |
| `steps24_examples.py [COND] [L]` | same | `boxscan/steps24/ex_*.png` | Example shots: light residual with the true vortex count overlaid |

---

## 5. Results so far

These are at T = 112 nK and come from 10–41 seeds per condition.

**Crossover in the 24 µm box** (protocol A, VP_low 8, 1.8 ms ramp; averages over τ = 1–6 ms):

| VP_high | n_v | E_i | E_c (nK/atom) | g1(4 µm) | ringing, 2–6 ms (%) | raw shot-to-shot spread at 3 ms (%) |
|---|---|---|---|---|---|---|
| 12 | 0.1 | 0.04 | 0.43 | 0.71 | 0.38 | 0.31 |
| 20 | 2.0 | 0.20 | 0.91 | 0.32 | **0.75** | 0.32 |
| 30 | 8.5 | 0.50 | 0.72 | 0.40 | 0.14 | 0.83 |
| 50 | 16.8 | 0.82 | 0.97 | 0.24 | 0.11 | 1.24 |
| 50, 0.6 ms ramp | 25.6 | 0.90 | 1.40 | 0.19 | 0.21 | 1.39 |

The ringing (sound) peaks where free vortices are still few. The spread grows with the vortex number above VP_high 30. The spread in this table is the raw one; most of it is inherited from the pre-quench state, and the vortex part is isolated by self-referencing (`selfnorm.py`).

**Coarsening with and without cavity order** (VP_high 50, n_v ∝ τ^{−α}, τ = 2–20 ms):

| VP_low | Regime | α |
|---|---|---|
| 12 | ordered | 1.17 ± 0.10 |
| 8 | ordered | 0.96 ± 0.05 |
| 6 | near threshold | 0.42 ± 0.03 |
| 4 | below threshold | 0.19 ± 0.01 |
| 1.5 | below threshold | 0.22 ± 0.01 |

**Coherence readout and counting noise.**

- The kick at 0.2 rad every 4 ms leaves the gas like the kick-0 control does. At 0.4 rad every 1 ms the kicks create vortices.
- Counting the vortex number from the light at 24 µm (~600 photons, 7 % detection) gives about ±4.5/√(T/ms) vortices, i.e. ±2 over a 5 ms window.

**Single events.** Individual vortex losses can be seen in the light at 8 µm but not at 16–24 µm.

| Box | Step per vortex lost | Step per pair | Noise (1 ms average) | Detected at 1 % false positives |
|---|---|---|---|---|
| 8 µm | −1.0 photon | −2.0 | — | 43 % of exits / 6 of 6 pairs |
| 16 µm | −0.67 ± 0.17 | −0.91 ± 0.25 | 0.84 | 6–7 % |
| 24 µm | +0.09 ± 0.15 | −0.32 ± 0.21 | 0.91 | 0–6 % |

At 24 µm the noise is the gas's own fluctuations, not photon shot noise. There the vortex number is read **statistically**, through the self-referenced spread.

---

## 6. Caveats and next steps

- **Statistics and temperature.** One temperature (112 nK) in the large boxes, 10–41 seeds per condition. `--VP_hold_rate 3.8` was tuned at T = 20; other temperatures probably need their own value.
- **Box scaling.** The scaling is not equivalent: 31× the light instead of 9×, and a different random-line frequency (2.2).
- **Resolution.** The healing length (≈ 0.08 µm) is below dx = 0.1 µm, so vortex cores and the Porod k⁻³ tail are not resolved. Energies are coarse-grained at σ = 0.39 µm.
- **No BKT reference.** T/T_BKT is not calibrated; a rough estimate is T_BKT ≈ 0.7 µK for the bare box. "Wave-dominated" and "defect-rich" are defined by the free-vortex count.
- **Mechanism of faster coarsening.** Why coarsening is faster with cavity order on is untested: the cavity lattice potential, or cavity-mediated dissipation? To separate them, vary κ or Δc at fixed lattice depth.
- **Sign of the steps.** The sign of the light step at a vortex loss is understood by the group. It is not derived here.
- **Ringing mode.** The ringing frequency showed no clean 1/L dependence between 16 and 24 µm, so assigning it to the lowest box mode is provisional.
- **Next analysis (uses the non-destructive probe directly).** Within-shot correlations: early ringing amplitude vs later vortex-decay rate of the same shot, and two-time correlations ⟨δn_v(t₁) δn_v(t₂)⟩ of the self-referenced residual. Check both against the true n_v. The existing 24 µm data are enough to start.
