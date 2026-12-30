# Sound vs vortices after a pump quench, read from the cavity light

This folder holds the run scripts and the analysis behind one question: **after a quench, how much of a 2D superfluid's relaxation is carried by sound waves and how much by vortices, and can the cavity light tell the two apart?** Every number below can be regenerated from these scripts and the stored runs.

The simulation code itself is `../script7.py`, the stochastic Gross–Pitaevskii (SGPE) pump-quench script. This folder only wraps it with fixed parameters and analyses its output.

> **Status (2026-12-30).** Two claims of the first version of this README were wrong and are corrected here:
> 1. The 0.55 kHz ringing of the light is **not sound** (section 5.4). Its nature is open.
> 2. The kick readout does **not** measure the equal-time coherence |G|² in every regime (section 5.6). It reads the vortex-dominated coherence faithfully (within ±20 %). In wave-dominated gases it follows only the slow trend: it is blind to smooth flows, and the kicked atoms also dephase in the gas's density fluctuations.
>
> The vortex readout through the self-referenced spread **survives** with lab-accessible references only (section 5.5).

---

## 1. The idea

**Physics background.** A quench throws a 2D Bose gas far from equilibrium. It then relaxes, or "coarsens", towards long-range phase order through two channels:

- **Sound (phonons / phase waves).** Smooth, compressible flow. In the non-thermal fixed-point (NTFP) picture, waves alone can drive coarsening with ℓ ∝ t^{1/2} and no defects at all.
- **Vortices.** Topological defects, i.e. incompressible flow. Coarsening proceeds by vortex–antivortex annihilation and vortices leaving through the edge. The classical picture (Bray) is ℓ ∝ (t/ln t)^{1/2}, i.e. z ≈ 2 with logarithmic corrections.

Both pictures have support. Experiments image the gas destructively, one time point per cloud, and have not tuned the quench energy from a regime with no vortices to one full of them while tracking both channels in the same system. A recent Hadzibabic-group paper names "disentangling the roles of waves and vortices during coarsening" as an open problem.

**Our platform.** A 2D ⁸⁷Rb gas sits in a box inside an optical cavity and is pumped from the side (lin⊥lin). Above a threshold pump strength the atoms self-organize into a checkerboard and scatter pump light into the cavity, so the intracavity photon number |α|² is large.

The quench works as follows:

1. Ramp the pump deep (VP_high). The gas fragments into weakly coupled lattice sites whose phases randomize. Whether they really randomize depends on VP_high (section 5.6.1).
2. Ramp the pump down to VP_low within a time T_ramp_down. The sites reconnect and the random phases leave sound and vortices behind.
3. Hold, and watch the cavity light continuously.

The probe is **non-destructive and continuous**: the same cloud is observed before, during and after the quench. That is the main advantage over imaging.

**What the light shows (simulations in this folder):**

| Signal in the light | Carried by | Script |
|---|---|---|
| Shot-to-shot spread of the light **after referencing each shot to its own pre-quench light** (and to its final atom number when N scatters) | vortex number: about +0.07–0.10 % of the light per vortex | `selfnorm.py`, `selfnorm_lab.py`, `selfnorm_cv.py` |
| Photons after one weak pump "kick" with the pump below threshold (protocol B) | two-point phase coherence at r ≈ 1.7–4 µm, **as seen by atoms flying through the gas** (section 5.6): faithful for the vortex part, only the slow trend of the wave part | `wave_readout.py` |
| Single steps in the light (−1 photon per exit, −2 per pair annihilation) | individual vortex events: only resolvable in the 8 µm box | `steps_ev2.py`, `steps24_trig.py` |
| Ringing of the shot-averaged light, phase-locked to the quench (0.55 kHz at 8 µm) | **not sound**; an atom–light mode of the organized state, nature open (5.4) | `ringfit.py`, `ringfreq.py` |

**Knobs:**

- **VP_high** (quench energy): 12 → 50 E_r goes from no vortices at all (phase partly scrambled, g1 0.62) to ≈ 265 vortices at the deep lattice and ≈ 60 at the ramp end.
- **T_ramp_down** (quench speed).
- **VP_low**: above threshold the cavity order is kept (protocol A); below threshold it is switched off (protocol B).
- **Temperature.**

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
| Pump–cavity detuning Δc | `--cavity_detuning=-0.05e6`, i.e. −2π × 50 kHz (−35 and −70 kHz in the 5.4 scan) | wrappers |
| Pump–atom detuning Δa | `--atomic_detuning` = 90 GHz × (L/8 µm)² (scaled with N, see 2.2) | wrappers |
| Losses | three-body K₃ = 5.8e-42 m⁶/s; photon-scattering loss from pump + cavity light (`--gamma1 auto`) | script7 defaults |
| SGPE damping | γ = 0.1 during thermalization only (`--gamma 0.1 --gamma_high 0 --gamma_hold 0`). From the pump ramp-up on the evolution is closed (projected GPE plus losses): the gas relaxes on its own, no bath. The kick readout is also closed (`--readout_gamma 0`). | wrappers |
| Thermalization | 10 ms (`--thermalization_time` default) | |
| Time step | 1 µs; light |α|² and atom number stored every step | |
| Momentum cutoff | k_cut = 20 µm⁻¹ (above √2 k_L = 11.4 µm⁻¹) | |
| Detection | 7 % of the photons leaving the cavity: **131.9 counts per ms per intracavity photon** (= 2κ × 0.07) | `--detection` |
| Temperature unit | `--temperature 1` = 5.58 nK, so 10 / 15 / 20 / 25 → 56 / 84 / 112 / 140 nK | |

Useful derived numbers in the 24 µm box: 2D density n ≈ 152 µm⁻², μ ≈ 112 nK, c = √(μ/m) ≈ 3.3 µm/ms, ħ/m = 0.731 µm²/ms. The kicked atoms (momentum √2 k_L) move at **v = 8.32 µm/ms**.

### 2.2 Box sizes

The 8 µm box is the reference: 10 000 atoms, Δa = 90 GHz.

Larger boxes keep the same 2D density, N ∝ L². To keep N·η² fixed, Δa is also scaled ∝ L², so that the bare distance from the self-organization threshold matches the 8 µm box.

| Box L | N | Δa | Grid side / points (dx ≈ 0.1 µm) |
|---|---|---|---|
| 8 µm | 10 000 | 90 GHz | 10 µm / 100 |
| 16 µm | 40 000 | 360 GHz | 20 µm / 200 |
| 24 µm | 90 000 | 810 GHz | 28 µm / 280 |

⚠ This scaling is not exactly equivalent. The 24 µm box gives about 600 photons, 31× the 8 µm light instead of 9×. Its organization is deeper and its random light line sits at 8–9 kHz instead of 4 kHz. Compare boxes qualitatively only.

### 2.3 Pump sequence

```
pump  0 ──(T_ramp_up 5 ms, smooth)──> VP_high ──(t_high 1 ms)──> ──(T_ramp_down, linear)──> VP_low ──(hold t_hold)──>
                                                                 ^ t = 0 of all "post_quench" data
```

- During the hold of protocol A the pump rises slowly as VP_low · exp(3.8 s⁻¹ · t) (`--VP_hold_rate 3.8`). This follows the threshold as atoms are lost; 3.8 was tuned at T = 20 and used unchanged at other T. The protocol-B wave runs (2.4) keep the pump constant at VP_low (default `--VP_hold_rate 0`).
- VP is in recoil energies E_r.
- The threshold at 24 µm lies between VP_low 6 and 8. At VP_low 4 and 6 the light is 0 and 0.9 photons, i.e. below or at threshold.

### 2.4 Protocols and data sets

**Protocol A: cavity order kept** (VP_low 8 or 12). Record the light for 25 ms.

**Protocol B: cavity order switched off** (VP_low 1.5, below threshold). The gas evolves without cavity order. Its phase coherence is read with a kick:

- At kick time τ (after the ramp end) a 10 µs pump pulse imprints the phase `kick`·cos(kx)cos(ky). This sends a fraction ≈ kick²/4 of the atoms to the four momenta (±k_L, ±k_L).
- These atoms fly over the rest along the diagonals at 8.32 µm/ms. The density grating between kicked and unkicked atoms scatters pump light into the cavity (pump `--readout_VP`, default 1.5 = VP_low). The grating builds up as sin²(ωs) and is modulated at 15.8 kHz.
- Photons are counted 0.2–0.48 ms after the kick, i.e. over flight distances **r = 1.66–3.99 µm**.
- `--readout_kick 0` is the matched control.

script7 options for this: `--readout_every`, `--readout_kick`, `--readout_VP`, `--readout_time`, `--readout_window`, `--readout_gamma`, and (added for this study) **`--readout_start`** (first readout this long after the ramp end, default 0) and **`--readout_n`** (number of readouts; default: as many as fit in `--t_hold`). The old protocol-B data (kick every 4 ms) are reproduced bit for bit with the defaults.

**The twin method (ground truth for one kick).** The GPU runs are deterministic. A kicked run and its kick-free "twin" use the same seed, the same cached pre-quench state and the same `--save_every`, so they agree **bit for bit** up to the kick (checked: difference 0.0). The twin stores ψ every 0.1 ms for 10 ms. Its frame at τ is therefore the exact state the kick hit.

Each wave run carries one kick, and the run ends right after it. A kicked gas is never read twice.

All runs are at T = 20 (112 nK) unless noted. Runs are stored under `$SGPE_RUNS`, default `/home/atomarray1/sgpe_runs`.

| Family | Box | Varied | Seeds | Frames stored | Output folder |
|---|---|---|---|---|---|
| 8 µm ramp × T scan | 8 | ramp 0.6 / 1.8 / 5.4 ms × T 10 / 15 / 20 / 25; VP_high 50, VP_low 8 | 1001–1150 (≈150 per condition) | no (`--no_states`) | `tempscan/out/T{T}/s*` (ramp 1.8), `tempscan/out_r/R{ramp}/T{T}/s*` |
| 8 µm frames | 8 | T 20, ramp 1.8 | 40 | every 0.1 ms | `tempscan/states/T20/s*` |
| 8 µm VP_low × Δc | 8 | VP_low 8 / 10 / 12 / 16 × Δc −35 / −50 / −70 kHz (7 combinations) | 1001–1030 | no | `tempscan/out_x/R1.8_Vl{VP_low}_Dc{Δc}/T20/s*` |
| 24 µm crossover (A) | 24 | VP_high 12 / 20 / 30 / 50, ramp 1.8; plus VP_high 50 at ramp 0.6 | 1001–1040 | seeds ≤ 1015, every 0.1 ms | `boxscan/out/L24/R{ramp}[_V{VP_high}]/T20/s*` |
| 24 µm N spread (A) | 24 | VP_high 50, N drawn per seed with 3 % rms, Δa nominal | 1001–1040 | no | `boxscan/out/L24/R1.8_Ns0.03/T20/s*` |
| 16 µm | 16 | VP_high 50, ramp 1.8 | 1001–1040 | seeds ≤ 1015 | `boxscan/out/L16/R1.8/T20/s*` |
| VP_low scan | 24 | VP_low 4 / 6 / 12 (8 is the crossover set) | 1001–1010 | every 0.25 ms | `boxscan/out/L24/R1.8_Vl{VP_low}/T20/s*` |
| Readout, repeated (B) | 24 | VP_high 12 / 20 / 30 / 50, kick 0.2 every 4 ms | 1001–1020 | every 0.5 ms | `readout/out/L24_V{VP_high}_k0.2_e4/s*` |
| **Wave twins (B)** | 24 | VP_high 1.6 (unquenched reference) / 12 / 20 / 30 / 50 | 1001–1020 (1.6: 1001–1003) | every 0.1 ms, 10 ms | `wave/L24_V{V}/truth/s*` |
| **Wave readout (B)** | 24 | one kick 0.2 at τ = 0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8 ms; kick-0 controls at τ 0 / 2 / 8 | 1001–1020 (controls 1001–1005) | no | `wave/L24_V{V}/k{kick}_t{τ}/s*` |
| Kick-strength scan | 24 | kick 0.1 / 0.2 / 0.3 / 0.4 / 0.6 / 0.8 at τ 0.5 and 2; VP_high 1.6 / 12 / 20 / 50 | 1001–1005 (1.6: 1001–1003) | no | same pattern |
| Readout-pump scan | 24 | `--readout_VP` 0.3 / 0.75 (1.5 = kick scan), kick 0.6 | 1001–1005 | no | `wave/L24_V{V}/k0.6_t{τ}_rvp{VP}/s*` |
| Atom-number scan | 24 | unquenched gas, N 77 000 / 82 000 / 85 000 / 89 000, readout pump 0.3 and 1.5 | 1001–1003 | twins only | `wave/L24_V1.6_N{N}/...` |
| Readout diagnostic | 24 | one kick 0.6 at τ 2 ms, readout pump 0.3 (VP_high 1.6 / 12 / 20 / 50, 2 seeds) and 1.5 (1 seed) | 1001–1002 | **every 20 µs** through the readout | `wave/diag/V{V}_s*`, `wave/diag15/V{V}_s*` |

In the 24 µm runs vortices are counted with `--mask_fraction 0.85`. In the 8 µm runs the default is 0.65.

The cache (`--cache_dir`) stores the thermal state and the state at the end of the VP_high hold. It is keyed by T, seed, VP_high, box, Δc and `--save_every`, so runs that differ only in ramp time, VP_low or readout settings start directly at the quench.

### 2.5 HDF5 contents used here

| Dataset | Meaning |
|---|---|
| `cavity/alpha_post_quench` | Complex cavity field α every 1 µs from t = 0 (start of the ramp-down); \|α\|² = intracavity photons |
| `cavity/alpha_pump_ramp` | The same before the quench; its last 0.5–1 ms is each shot's **self-reference** |
| `monitor/N_post_quench` | Atom number every 1 µs |
| `monitor/order_post_quench` | Θ = ∫\|ψ\|² cos(kx)cos(ky) (normalised), the cavity-mode density overlap, every 1 µs |
| `monitor/Delta_tilde_post_quench` | Dispersively shifted cavity detuning every 1 µs |
| `monitor/vortices_post_quench`, `state_times_post_quench` | Vortex count (smoothed σ = 0.39 µm, centred square of mask_fraction × L) every `--save_every` ms |
| `states/post_quench` | ψ(x, y) frames (if stored) |
| `readout/time`, `photons_expected`, `photons_single_shot` | Protocol B: mean detected counts per readout (window 0.2–0.48 ms), and one Poisson draw |

---

## 3. How to run

```bash
cd runs
./make_jobs.sh box     | xargs -P 4  -L 1 ./runbox_line.sh   # 24 µm crossover + 16 µm (GPU)
./make_jobs.sh vplow   | xargs -P 4  -L 1 ./runbox_line.sh   # VP_low scan (GPU)
./make_jobs.sh nspread | xargs -P 4  -L 1 ./runbox_line.sh   # 3 % atom-number spread (GPU)
./make_jobs.sh readout | xargs -P 4  -L 1 ./runreadout.sh    # protocol B, repeated kicks (GPU)
./make_jobs.sh 8um     | xargs -P 16 -L 1 ./run8.sh          # 8 µm scan (CPU, ~1800 runs)
./make_jobs.sh x8      | xargs -P 16 -L 1 ./run8_line.sh     # 8 µm VP_low × Δc scan (CPU)
for f in wave kick kick16 rvp N; do ./make_jobs.sh $f; done \
                       | xargs -P 4  -L 1 ./runwave_line.sh  # wave response: twins + one-kick readouts (GPU)
./make_jobs.sh diag    | xargs -P 4  -L 1 ./rundiag.sh       # readout diagnostic, ~1 GB per run (GPU)
```

- `[VPL=..] [DC=..] run8.sh SEED T RAMP [states]`: the 8 µm runs.
- `[VPH=..] [VPL=..] [NSPREAD=..] runbox.sh SEED T L RAMP [script7 args]`: the larger boxes. It skips runs whose output already exists.
- `runreadout.sh SEED VP_HIGH KICK [L] [EVERY_MS]`: protocol B with repeated kicks.
- `[NAT=..] [RVP=..] runwave.sh SEED VP_HIGH TAU_MS|truth KICK [L]`: protocol B with **one** kick at τ (or the kick-free twin). `NAT` overrides the atom number (Δa stays nominal); `RVP` sets the readout pump.
- `rundiag.sh SEED VP_HIGH READOUT_VP`: one kick with frames every 20 µs. Its `--save_every 0.02` changes the cache key, so these runs are **not** bit-identical to the 0.1 ms twins; the analysis uses each run's own frame at the kick.
- `make_jobs.sh` prints exactly the job lines that produced the existing data (job lists of the newer families are in `runs/jobs/`).

Paths come from `runs/env.sh` and `analysis/paths.py`. Override them with `SGPE_RUNS`, `ACCORDION_REPO` and `SGPE_PY`; the conda env is `torchfix`.

⚠ Do not edit a wrapper while a batch is running it. bash reads scripts incrementally, and an edit in the middle of a batch corrupts the commands of the runs still starting.

On the GPU, one 24 µm run with a cached thermal state takes about 1.5 min (`boxscan/timing24.txt`). With 4 runs in parallel, a twin costs ≈ 11 s and a one-kick readout ≈ 7 s of wall time. The 8 µm runs are on CPU, one thread each.

---

## 4. Post-processing

All scripts are in `analysis/`. Run them with the `torchfix` python from any directory. They read from `$SGPE_RUNS` and write their `.npz`/`.npy` outputs next to the data. The printed summaries quoted in section 5 are stored in `$SGPE_RUNS/summaries/` and `$SGPE_RUNS/wave/*.txt`.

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
- **Wave / vortex split of the coherence along the kick diagonals** (`wave_overlap.wave_vortex_split`; the ground truth of the wave study).
  - Overlap G(d) = Σ_x ψ*(x+d) ψ(x) / N, averaged over the four diagonals d = r(±1, ±1)/√2.
  - Velocity v = Im(ψ*∇ψ)/ρ inside the gas, Helmholtz-split on the grid: the curl-free part is ∇θ_w (the **wave phase**); the rest e^{iθ_v} = (ψ/|ψ|) e^{−iθ_w} is the **vortex phase**.
  - Density-weighted phase correlations C_full, C_wave, C_vort along the diagonals, and the density overlap D. Then |G|² ≈ |D|²·|C_wave|²·|C_vort|² (checked: the vortex factor is 0.96–0.97 in the vortex-free gas).
  - All are averaged over the readout window r = 1.66–3.99 µm.
- **Readout faithfulness R** (`wave_readout.py`).
  - Background b: each shot's own light in the counting window **without** the kick, taken from its twin. It agrees with the kick-0 controls to 0.000 counts. It is 2–7 counts at τ = 0 (residual order left by the ramp) and below 0.2 counts for τ ≥ 1.5 ms.
  - Calibration a: ⟨(counts − b)/|G|²⟩ in the **unquenched** gas (VP_high 1.6) at the same kick and readout pump.
  - R = (counts − b)/(a·|G|²). R = 1 means the light reads the equal-time |G|² of the twin frame at the kick.
  - The measured coherence is |C|²_meas = (counts − b)/(a·⟨|D|²⟩), with ⟨|D|²⟩ = 0.675 (set by the box; it varies by ±5 % between gases).
- **Self-referencing** (`selfnorm.py`, `selfnorm_lab.py`, `selfnorm_cv.py`).
  - For each shot, take the light in 0.5 ms windows and the pre-quench light (last 0.5 ms before the quench). `selfnorm.py` divides both by N(t)² from the simulation; the lab variants use the light alone, or the atom number from one final image.
  - At each τ, regress the relative light level across shots on the reference quantities and keep the residual. `selfnorm_cv.py` does this leave-one-out (each shot predicted from the others) to exclude overfitting.
  - Then correlate the residual with the true vortex number.
- **Phase-locked ringing.**
  - Low-pass the shot-averaged light at 2.5 kHz and divide by its 4 ms running mean.
  - Either take the rms in a window (`crossover.py`) or fit A·e^{−τ/τ_d}·cos(2πfτ+φ) + slow background (`ramp_scan.py`, `ringfit.py`, bootstrap over shots).
  - Noise floor: the same statistic on shot residuals with random signs, i.e. what a finite number of shots gives with no phase-locked part.
- **Coarsening exponent.** Fit n_v ∝ τ^{−α} to the shot-mean vortex number for τ = 2–20 ms on log–log axes; bootstrap over shots.
- **Steps.**
  - Subtract the ensemble-mean light from each shot.
  - Step = mean over 0.2–1.2 ms after a true loss event minus the mean over 1.2–0.2 ms before.
  - Use isolated events only.
  - Compare against the same statistic at random times. "Detected" means below the 1st percentile of the random-time values, i.e. 1 % false positives.
  - `steps_ev2.py` (8 µm) also simulates 7 % Poisson photon counting.

### 4.2 Scripts and what they reproduce

**Protocol A: light, vortices, energies**

| Script | Input | Output | Result |
|---|---|---|---|
| `vortex_vs_sound.py` | 8 µm frames | `tempscan/vvs.npz` | E_i, E_c, quantum pressure, light, n_v per frame |
| `vvs_fit.py` | `vvs.npz` | printed | Across shots at each time: light = c + a·E_i + b·E_c. Pooled 2.5–15 ms: a ≈ 1.9, b ≈ 2.2 photons per nK/atom |
| `vvs_spec.py` | `vvs.npz` + frames | printed | Spectra of the light per time window (random line near 4 kHz vs the white photon-counting floor at 7 %); correlation of its band power with E_c, E_i |
| `vvs_amp.py` | `vvs.npz` + frames | printed | Light level regressed on E_i, E_c and the 4 kHz line power: the level follows E_i (partial r ≈ 0.5–0.7), not E_c |
| `ramp_scan.py` | 8 µm ramp × T scan | `tempscan/ramp_scan.npz` | Ringing 0.55 kHz, damping 4–5 ms (ramp 1.8) and 6–8 ms (ramp 5.4); the fits at ramp 0.6 ms are unstable. Also the spread of the light level and its vortex-explained part |
| `cond_ring.py` | same | printed | Shots with more vortices ring less (13.8 vs 10.1 %, 29.3 vs 16.2 %). ⚠ It was read as "one quench energy split between sound and vortices"; that reading is **withdrawn** because the ringing is not sound (5.4). |
| `ringfit.py ["label\|glob\|ramp" ...]` | any protocol-A set | printed | Ringing frequency with bootstrap error (5.4) |
| `ringfreq.py` | standard sets | printed | Phase-locked peak and random-line peak per condition (5.4) |
| `steps_ev2.py "<glob>" RAMP` | 8 µm runs | printed | 8 µm, τ > 7 ms, counted at 7 %: exits −1.0 photon, 43 % detected at 1 % false positives; pairs −2.0 photons, 6/6 detected |
| `box_frames.py L R [glob] [out] [step]` | frames | `boxscan/frames_L{L}_R{R}.npz` | Ground truth per frame: n_v, E_i, E_c, ℓ, g1(r) |
| `crossover.py` | 24 µm crossover set (calls `box_frames.py`) | `boxscan/crossover.npy` + table | The crossover table in 5.1 |
| `prequench_g1.py [n_seeds]` | 24 µm crossover frames | printed | g1 and vortices through the whole sequence (5.6.1) |
| `selfnorm.py` | 24 µm crossover set | printed | Self-referenced residual vs n_v with the simulated N(t): r = 0.6–0.84 within a condition; pooled var = 0.023 + 0.0058·n_v (%²), R² = 0.76 |
| `selfnorm_lab.py [COND:RAMP ...]` | crossover set, `1.8_Ns0.03:1.8` | printed | The same with lab references only (5.5) |
| `selfnorm_cv.py COND:RAMP ...` | same | printed | Leave-one-out regression on pre-quench light, its square, its slope and the final N (5.5) |
| `coarsening_alpha.py` | VP_low scan + crossover + readout | `boxscan/alpha.npy` | α with and without cavity order |
| `steps24_trig.py [COND] [TMIN] [L]` | 16 / 24 µm runs | `boxscan/steps24/trig_*.png/.npz` | Single-vortex steps **not** resolvable at 16 and 24 µm |
| `steps24_examples.py [COND] [L]` | same | `boxscan/steps24/ex_*.png` | Example shots: light residual with the true vortex count overlaid |

**Protocol B: wave response and its readout**

| Script | Input | Output | Result |
|---|---|---|---|
| `readout_calib.py` | repeated-kick runs (calls `box_frames.py`) | `readout/frB_V*.npz`, `readout_rows.npy` | counts = 68·g1² + 3.2, R² = 0.93 across conditions (older readout; superseded by `wave_readout.py`) |
| `wave_overlap.py` | (library) | | `diag_overlap`, `wave_vortex_split`, `two_time_overlap`, `kick_velocity`; two rejected readout models (`kicked_overlap`, `freeflight_overlap`) |
| `wave_truth.py [V ...]` | wave twins | `wave/truth_L24_V{V}.npz`, `wave/truth_summary.txt` | |G|², |D|², |C|² full / wave / vortex vs τ (5.6.2) |
| `lightcone.py V [nseeds]` | wave twins | `wave/lightcone_V{V}.npz/.txt` | Time of the wave-coherence minimum vs r (5.6.2) |
| `wave_readout.py` | wave readouts + twins | `wave/readout_table.npz`, `wave/readout_summary.txt` | Background, calibration, R and |C|²_meas vs truth per VP_high and τ; kick-strength scan (5.6.3) |
| `rvp_scan.py` | readout-pump and atom-number scans | `wave/rvp_summary.txt` | R vs readout pump; calibration vs N (5.6.4) |
| `readout_diag.py` (`DIAG_DIR=...`) | diagnostic runs | `wave/diag*/diag.npz`, `diag_summary.txt` | Cavity response, kicked fraction, coherence of kicked vs unkicked atoms, mean-field path-phase model (5.6.4) |
| `readout_comoving.py [NSEED]` | wave readouts + twins | `wave/comoving_summary.txt` | R against a flow-removed ("co-moving") coherence (5.6.4) |

---

## 5. Results

These are at T = 112 nK and come from 5–150 seeds per condition (given with each result).

### 5.1 Crossover in the 24 µm box (protocol A)

VP_low 8, 1.8 ms ramp; averages over τ = 1–6 ms; 40–41 seeds per row.

| VP_high | n_v | E_i | E_c (nK/atom) | g1(4 µm) | phase-locked light rms, 2–6 ms (%) | raw shot-to-shot spread at 3 ms (%) |
|---|---|---|---|---|---|---|
| 12 | 0.1 | 0.04 | 0.43 | 0.71 | 0.38 | 0.31 |
| 20 | 2.0 | 0.20 | 0.91 | 0.32 | 0.75 | 0.32 |
| 30 | 8.5 | 0.50 | 0.72 | 0.40 | 0.14 | 0.83 |
| 50 | 16.8 | 0.82 | 0.97 | 0.24 | 0.11 | 1.24 |
| 50, 0.6 ms ramp | 25.6 | 0.90 | 1.40 | 0.19 | 0.21 | 1.39 |

- The spread grows with the vortex number above VP_high 30. The spread in this table is the raw one; most of it is inherited from the pre-quench state, and the vortex part is isolated by self-referencing (5.5).
- The "phase-locked light rms" column is a band-passed (0.15–2.5 kHz) rms of the shot-averaged light. It was labelled "ringing (sound)" before. It is **not** a sound measurement: at 24 µm there is no clean ringing line (5.4).

### 5.2 Coarsening with and without cavity order

VP_high 50, n_v ∝ τ^{−α}, τ = 2–20 ms.

| VP_low | Regime | α |
|---|---|---|
| 12 | ordered | 1.17 ± 0.10 |
| 8 | ordered | 0.96 ± 0.05 |
| 6 | near threshold | 0.42 ± 0.03 |
| 4 | below threshold | 0.19 ± 0.01 |
| 1.5 | below threshold | 0.22 ± 0.01 |

### 5.3 Single events

Individual vortex losses can be seen in the light at 8 µm but not at 16–24 µm.

| Box | Step per vortex lost | Step per pair | Noise (1 ms average) | Detected at 1 % false positives |
|---|---|---|---|---|
| 8 µm | −1.0 photon | −2.0 | — | 43 % of exits / 6 of 6 pairs |
| 16 µm | −0.67 ± 0.17 | −0.91 ± 0.25 | 0.84 | 6–7 % |
| 24 µm | +0.09 ± 0.15 | −0.32 ± 0.21 | 0.91 | 0–6 % |

At 24 µm the noise is the gas's own fluctuations, not photon shot noise. There the vortex number is read **statistically**, through the self-referenced spread (5.5). Counting the vortex number from the light at 24 µm (~600 photons, 7 % detection) gives about ±4.5/√(T/ms) vortices, i.e. ±2 over a 5 ms window.

### 5.4 The 0.55 kHz ringing is not sound

Earlier versions read the phase-locked ringing of the light as the lowest box sound mode. Four tests contradict that (`ringfit.py`, `ringfreq.py`; summaries in `summaries/ringfit*.txt`, `ringfreq.txt`):

1. **No 1/L scaling.** 8 µm: f = 0.550 ± 0.003 kHz (150 shots; 0.548 ± 0.002 at the 5.4 ms ramp). At 16 and 24 µm there is no clean line: the damped-sine fit runs to its lower bound (0.08 kHz) or gives 0.28 ± 0.04 kHz at 1.4 % amplitude.
2. **Not in the sound energy.** In the 8 µm frames the light (0.535 kHz) and the cavity order parameter (0.538 kHz) ring, but the coarse-grained compressible energy E_c has no 0.55 kHz component.
3. **It moves with VP_low and needs the gas to be organized.** 8 µm, 30 shots each:

   | VP_low | Δc (kHz) | light, τ 2–6 ms (photons) | f (kHz) | amplitude (% of light) |
   |---|---|---|---|---|
   | 8 | −35 | 28.0 | 0.547 ± 0.008 | 7.3 |
   | 8 | −50 | 20.8 | 0.550 ± 0.003 (150 shots) | 11.8 |
   | 8 | −70 | 10.9 | 0.550 ± 0.006 | 24.7 |
   | 10 | −50 | 85.1 | (0.51 ± 0.12) | 0.7 |
   | 12 | −35 / −50 / −70 | 145 (at −50) | (0.47–0.49) | 0.2–0.7 |
   | 16 | −50 | 257 | — | 1.2 (fit at bound) |

   At VP_low 8 the frequency does not change while the light changes by 2.6×, so it is not simply the amplitude mode of the light field. At VP_low ≥ 10 the ringing is gone.
4. **The random line is on-site vibration.** The random (not phase-locked) line in the light moves from 2–4.5 kHz at 8 µm to 7.5–12 kHz in deeper organization (`ringfreq.py`). This is consistent with atoms vibrating in single lattice sites, not with sound.

**Consequences.** The ringing is a mode of the organized atom–light system near threshold; what it is remains open. The crossover column in 5.1 and the energy-split reading of `cond_ring.py` are not sound measurements. Sound has to be measured another way: in protocol B, through the coherence (5.6).

### 5.5 The vortex readout with lab-accessible references only

`selfnorm.py` divides each shot's light by N(t)² from the simulation, which a lab does not have. `selfnorm_lab.py` and `selfnorm_cv.py` redo the analysis with what a lab has: the light itself, and the atom number from one final image (N_f). Correlation of the residual with the true n_v, averaged over τ = 3–20 ms (summaries in `summaries/selfnorm_*.txt`):

| Data set | simulated N(t)² | light only | final N | leave-one-out: pre-quench light + N_f |
|---|---|---|---|---|
| crossover, VP_high 50 (N spread 0.04 %), 41 shots | +0.70 | +0.70 | +0.71 | +0.58 |
| crossover, VP_high 30, 40 shots | +0.74 | +0.71 | +0.71 | |
| N spread 3 % (Δa nominal), VP_high 50, 40 shots | +0.18 | +0.43 | +0.24 | **+0.64** (+0.74 / +0.75 at τ 3 / 8 ms) |

- Without atom-number scatter, the light alone works as well as the simulated N(t).
- With a realistic 3 % shot-to-shot N scatter and a fixed Δa, the threshold distance varies from shot to shot, so the light is not ∝ N². Dividing by N² then **fails** (+0.18), whether N comes from the simulation or from a final image.
- A cross-validated regression on the pre-quench light and N_f recovers r = +0.64. Its residual rms is 0.30 %, the same as without N scatter (0.28 %). The pooled residual variance still grows with n_v.

So the vortex readout survives, provided each shot's pre-quench light and final atom number are both recorded.

### 5.6 The wave-response measurement (protocol B)

#### 5.6.1 Does the quench scramble the phase?

`prequench_g1.py`, 8 seeds per VP_high (24 µm, protocol A frames). g1 is averaged over r = 1.6–4 µm.

| VP_high | g1, thermal | g1, end of VP_high hold | vortices at VP_high | g1 at ramp end | vortices at ramp end | E_c at VP_high (nK/atom) |
|---|---|---|---|---|---|---|
| 12 | 0.97 | 0.62 | 0 | 0.78 | 0 | 0.80 |
| 20 | 0.97 | 0.04 | 8.6 | 0.75 | 3.9 | 2.76 |
| 30 | 0.97 | 0.12 | 91 | 0.33 | 21 | 2.58 |
| 50 | 0.97 | 0.01 | 265 | 0.10 | 60 | 4.61 |

VP_high 12 partly scrambles the phase **without creating a single vortex**: it is a pure wave quench. From VP_high 20 on, the phase is fully scrambled at the deep lattice.

#### 5.6.2 Ground truth: waves and vortices in the coherence

Kick-free twins, protocol B, 20 seeds each (`wave_truth.py`; `wave/truth_summary.txt`). Window r = 1.66–3.99 µm.

| VP_high | n_v (τ 0 → 8 ms) | \|C_vort\|² (τ 0 → 8) | \|C_wave\|² at τ = 0, 0.5, 1, 1.5, 2, 3, 4, 6, 8 ms |
|---|---|---|---|
| 12 | 0 | 0.97 (flat) | 0.63, 0.44, 0.53, 0.61, 0.71, 0.74, 0.54, 0.81, 0.72 |
| 20 | 4.2 → 3.9 | 0.72 → 0.74 | 0.69, 0.45, 0.24, 0.23, 0.28, 0.52, 0.47, 0.47, 0.43 |
| 30 | 21 → 19 | 0.25 → 0.28 | 0.50, 0.57, 0.53, 0.49, 0.51, 0.58, 0.69, 0.70, 0.74 |
| 50 | 56 → 38 | 0.032 → 0.080 | 0.40, 0.43, 0.47, 0.49, 0.52, 0.56, 0.59, 0.63, 0.68 |

- |D|² = 0.63–0.71, set by the box geometry.
- **Wave share of the coherence recovery.** Change of ln|C|² from τ = 0 to 8 ms:
  - VP_high 12: waves +0.14, vortices +0.005.
  - VP_high 20: waves **−0.48** (the wave coherence first collapses, see the dip at τ 1–2 ms), vortices +0.03.
  - VP_high 30: waves +0.38 (73 %), vortices +0.14.
  - VP_high 50: waves +0.53 (36 %), vortices +0.92.
- **Profiles.** The vortex factor is exponential in r with a slope ∝ n_v (0.15, 0.65, 2.0 µm⁻¹ at VP_high 20, 30, 50). The wave factor is Gaussian in r at VP_high 12 and 20 but exponential at 30 and 50, so the profile shape alone cannot separate the channels at high quench energy.
- **No light cone at VP_high 12.** `lightcone.py` finds the wave-coherence minimum at τ = 0.49–0.59 ms for every r from 0.4 to 8 µm. A front at 2c would need 0.07 → 1.2 ms. At VP_high 20 the minimum drifts from 1.13 ms (r 0.4 µm) to 1.66 ms (r 5 µm), i.e. 8.8 µm/ms with a 1.1 ms offset: a slow drift, not a clean front.

#### 5.6.3 What the kick readout measures

`wave_readout.py`. Kick 0.2, readout pump 1.5, 20 seeds per point; the summary is in `wave/readout_summary.txt`. Calibration in the unquenched gas: a = 123 counts per |G|², rms 2.0 % over 6 shots.

| τ (ms) | VP_high 12: R | \|C\|²_meas / true | VP_high 20: R | \|C\|²_meas / true | VP_high 30: R | \|C\|²_meas / true | VP_high 50: R | \|C\|²_meas / true |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.95 | 0.57 / 0.58 | 0.73 | 0.34 / 0.48 | 0.81 | 0.10 / 0.12 | 0.89 | 0.012 / 0.013 |
| 0.5 | 1.47 | 0.60 / 0.38 | 0.90 | 0.31 / 0.34 | 0.95 | 0.15 / 0.15 | 0.95 | 0.016 / 0.017 |
| 1 | 1.29 | 0.62 / 0.46 | 1.73 | 0.28 / 0.16 | 1.04 | 0.16 / 0.15 | 0.92 | 0.022 / 0.023 |
| 1.5 | 0.94 | 0.56 / 0.57 | 1.86 | 0.28 / 0.14 | 1.02 | 0.15 / 0.14 | 0.97 | 0.025 / 0.024 |
| 2 | 0.83 | 0.60 / 0.68 | 1.20 | 0.25 / 0.20 | 1.05 | 0.15 / 0.14 | 1.09 | 0.031 / 0.027 |
| 3 | 0.84 | 0.64 / 0.71 | 0.85 | 0.34 / 0.37 | 1.02 | 0.17 / 0.15 | 1.11 | 0.038 / 0.033 |
| 4 | 1.24 | 0.63 / 0.48 | 0.91 | 0.34 / 0.34 | 0.96 | 0.19 / 0.19 | 1.13 | 0.044 / 0.038 |
| 6 | 0.95 | 0.75 / 0.77 | 1.37 | 0.42 / 0.29 | 1.18 | 0.23 / 0.19 | 1.12 | 0.057 / 0.048 |
| 8 | 1.00 | 0.71 / 0.68 | 1.32 | 0.42 / 0.30 | 1.11 | 0.25 / 0.22 | 1.19 | 0.070 / 0.058 |

The standard error of R is ≤ 0.02 at VP_high 12 (≤ 0.10 at τ 0.5), 0.01–0.10 at 20, 0.03–0.05 at 30 (0.17 at τ 0) and 0.04–0.10 at 50. The deviations from 1 are systematic and reproducible, not noise.

- **Vortex-dominated gases (VP_high 30, 50): faithful.** R = 0.9–1.2, and the measured coherence follows the truth over a factor 6 (0.012 → 0.070 at VP_high 50). Per-shot correlation of counts with |G|²: 0.73 (VP_high 30), 0.90 (VP_high 50); 0.92 over all quenched shots.
- **Wave-dominated gases (VP_high 12, 20): only the slow trend.** The light does not follow the fast dips of the equal-time coherence (VP_high 12 at τ 0.5 and 4; VP_high 20 at τ 1–2). The measured curves are smooth: 0.57 → 0.75 at VP_high 12, and 0.34 → 0.25 (τ 2) → 0.42 at VP_high 20. Per-shot correlation within a condition is only 0.4 (VP_high 12) and 0.3 (VP_high 20).
- **τ = 0** is biased low: the residual order light (b = 2–7 counts) interferes with the kick signal. Use τ ≥ 1 ms.
- **Kick strength** (τ 0.5 and 2, 5 seeds; calibration per kick from the unquenched gas): a stronger kick cuts the random scatter of R (VP_high 12, τ 0.5: rms 0.90 at kick 0.1 → 0.04–0.05 at kick 0.6–0.8) but not the systematic: R(VP_high 12, τ 0.5) = 1.34–1.47 at every kick, R(τ 2) = 0.83–0.87. At strong kicks VP_high 50 reads slightly high (1.15–1.27). The calibration per kick² falls from 3360 (kick 0.1) to 1060 (kick 0.8): the readout saturates, so each kick needs its own calibration.
- **Kick-0 controls** (5 seeds at τ 0, 2, 8 per VP_high) agree with the twins' own light to 0.000 counts. The kick adds no light by itself and the twin method holds.

#### 5.6.4 Why the readout deviates: three effects, each checked

The diagnostic runs (`readout_diag.py`, frames every 20 µs) split each frame in k-space into the unkicked part ψ₀ (|k| < 4 µm⁻¹) and the four kicked parts ψ_q (|k − q| < 4 µm⁻¹). Kick 0.6 at τ 2 ms.

| | readout pump 0.3: VP_high 1.6 / 12 / 20 / 50 | readout pump 1.5: VP_high 1.6 / 12 / 20 / 50 |
|---|---|---|
| photons per Θ² (cavity response) | 469 / 484 / 507 / 568 | 2412 / 2475 / 2558 / 2849 |
| kicked fraction N_q | 0.044 / 0.043 / 0.040 / 0.041 | 0.040 / 0.041 / 0.041 / 0.043 |
| equal-time \|G\| of the kick frame (same filter) | 0.83 / 0.77 / 0.39 / 0.17 | 0.83 / 0.77 / 0.39 / 0.17 |
| two-time overlap ⟨ψ₀(s) \| ψ₀(0) shifted by vs⟩ | 0.82 / 0.72 / 0.39 / 0.17 | 0.82 / 0.71 / 0.38 / 0.16 |
| measured coherence of kicked vs unkicked atoms | 0.76 / 0.59 / 0.22 / 0.14 | 0.63 / 0.51 / 0.28 / 0.10 |

(pump 0.3: mean of 2 seeds; pump 1.5: 1 seed; window s = 0.2–0.48 ms.)

1. **The cavity side is not the problem.** Photons per Θ² rise by 3–18 % with quench energy, as the dispersive shift of the cavity shrinks. The kicked fraction varies by less than ±10 %. The deficit sits in the **coherence** between kicked and unkicked atoms.
2. **The unkicked gas barely changes during the flight.** The two-time overlap equals the equal-time |G| to within 0–8 %. The loss is in the kicked atoms, which stop being a shifted copy of the gas (fidelity 0.57–0.70 in the unquenched gas, 0.33–0.51 in quenched gases).
3. **Mean-field dephasing along the flight path.** A fast atom picks up the phase −c ∫ n(path, t)/n̄ dt, with c = 2gn̄/ħ (Hartree plus exchange). The model uses the frames' own density, low-pass filtered. The best-fit c per case is 27–40 rad/ms (> 40 for the unquenched gas at pump 1.5), against an independent estimate of 2μ/ħ ≈ 29 rad/ms (μ ≈ 112 nK). A single c = 32 rad/ms reproduces the measured coherence within ±15 % in 6 of 8 cases; the outliers are VP_high 20 at pump 0.3 (model +30 %) and the unquenched gas at pump 1.5 (+12 %, absorbed by the calibration). The phase the gas accumulates globally (23 rad/ms at pump 0.3, 37.6 at pump 1.5) contains the pump-lattice offset and is **not** the coupling. The density fluctuations that cause this dephasing are themselves waves, so this term depends on the wave content.
4. **Blindness to smooth flow (Galilean).** A kicked atom keeps the local flow velocity u of the gas it left. In its co-moving frame, its phase relative to the gas it lands in is m v² s/2ħ, independent of u. The light is therefore blind to flows that are smooth over the flight distance (long-wavelength phonon velocity fields). The equal-time |G(d)| is not blind to them: each pair picks up m u·d/ħ. Test (`readout_comoving.py`, 8 seeds): replace |G|² by a coherence with the local flow (smoothed over σ) removed. At σ = 0.5–1 µm, the τ-structure of R (sd of ln R over τ = 0.5–8 ms) drops from 0.20 to 0.08 (VP_high 12) and from 0.28 to 0.13–0.14 (VP_high 20). It stays at 0.08–0.15 at VP_high 30 and 50. So the fast "dips" in the wave coherence at VP_high 12 and 20 are mostly smooth flow, which the light does not see. The remaining overall level (≈ 0.5–0.8) is consistent with the mean-field dephasing (3).
5. **The readout pump.** At pump 0.3 and 0.75, quenched gases read low: R = 0.49–0.99, mostly 0.5–0.8 (`rvp_scan.py`). This is the dephasing (3) without compensation. At pump 1.5 the larger cavity response and kicked fraction of the quenched gases offset most of it, so R ≈ 1 in the vortex-dominated gases. The calibration does not depend on the atom number: 140–151 counts per |G|² at pump 0.3 and 534–571 at pump 1.5, for N = 77 000–89 000.

Models tested and rejected along the way: a two-time correlation without mean field, coarse-grained |G| (σ 0.2–1 µm), free flight of the kicked atoms, direction-incoherent averaging over the four diagonals, and time-averaging the truth over the counting window (rms ln R only 0.28 → 0.25).

#### 5.6.5 What this means for the experiment

- **Vortices.** The kick readout measures the vortex part of the coherence faithfully (VP_high 30–50, R = 0.9–1.2) and non-destructively, on the same platform that reads n_v through the self-referenced spread (5.5).
- **Waves.** The light reads a well-defined but different quantity: the coherence seen by atoms flying through the gas. It is blind to smooth flow and reduced by density fluctuations along the path. It reproduces the slow recovery of the wave coherence (VP_high 12: 0.57 → 0.75 over 8 ms) but not its fast oscillations. To test wave physics, compare the measured curve with the same readout simulated (this folder does that), not with |G|².
- **Recommended settings.**
  - One kick per shot, kick 0.6 (random scatter ≈ 4 % at VP_high 12).
  - Readout pump = VP_low = 1.5 E_r.
  - Counting window 0.2–0.48 ms.
  - τ ≥ 1 ms.
  - Calibrate with an unquenched gas (VP_high ≈ 1.6) at the same kick and pump; its scatter is 1–2 %.
  - Subtract the kick-0 background measured at the same τ.

---

## 6. Caveats and next steps

- **Statistics and temperature.** One temperature (112 nK) in the large boxes; 5–41 seeds per condition in the 24 µm box. `--VP_hold_rate 3.8` was tuned at T = 20; other temperatures probably need their own value.
- **Box scaling.** The scaling is not equivalent: 31× the light instead of 9×, and a different random-line frequency (2.2).
- **Resolution.** The healing length (≈ 0.08 µm) is below dx = 0.1 µm, so vortex cores and the Porod k⁻³ tail are not resolved. Energies are coarse-grained at σ = 0.39 µm.
- **No BKT reference.** T/T_BKT is not calibrated; a rough estimate is T_BKT ≈ 0.7 µK for the bare box. "Wave-dominated" and "defect-rich" are defined by the free-vortex count.
- **Ringing mode.** What the 0.55 kHz ringing is remains open (5.4). It is not sound.
- **Readout model.** The mean-field path model is semi-quantitative: one coupling fits 6 of 8 diagnostic cases to ±15 % (VP_high 20 at pump 0.3: +30 %). The diagnostic covers one kick time (τ 2 ms) and 1–2 seeds per case. The gain at pump 1.5 (cavity response and kicked fraction) is measured, not modelled.
- **Separating waves from vortices from the light alone.** Not achieved at high quench energy: the readout measures |C_wave|²·|C_vort|² there, and the r-profile shapes coincide (5.6.2). The vortex number has to come from the self-referenced spread (protocol A), a different shot.
- **Mechanism of faster coarsening.** Why coarsening is faster with cavity order on is untested: the cavity lattice potential, or cavity-mediated dissipation? To separate them, vary κ or Δc at fixed lattice depth.
- **Sign of the steps.** The sign of the light step at a vortex loss is understood by the group. It is not derived here.
- **Next analyses (use the non-destructive probe directly).**
  - Within-shot correlations: early readout or light features vs the later vortex decay of the same shot.
  - Two-time correlations ⟨δn_v(t₁) δn_v(t₂)⟩ of the self-referenced residual.
  - Check both against the true n_v. The existing 24 µm data are enough to start.
