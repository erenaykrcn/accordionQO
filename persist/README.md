# Last vortex event and persistence vs cavity dissipation

Does the cavity dissipation rate κ speed up or slow down vortex relaxation after a pump quench, and can this be read from the cavity light alone?

This folder holds the simulations, the analysis and the results as of 2027-01-01. Nothing here needs files outside this repository.

## Results so far

200 seeds per condition, 10 ms hold. Times are in ms from the start of the quench ramp, which itself takes 1.8 ms.

| Condition | κ/2π (kHz) | Pump VP_high/VP_low (Er) | Mean photons after 6 ms | Last light step, mean ± s.e. (SD) | True last vortex event, mean (SD) | θ true | θ light step |
|---|---|---|---|---|---|---|---|
| k160 | 160 | 50 / 8 | 6.4 | 6.67 ± 0.15 (2.16) | 5.10 (2.96) | 1.16 ± 0.12 | 0.74 ± 0.15 |
| **k150 (reference)** | 150 | 50 / 8 | 19.1 | 5.57 ± 0.12 (1.65) | 4.83 (2.60) | 1.33 ± 0.14 | 1.78 ± 0.14 |
| k130 | 130 | 50 / 8 | 43.5 | 5.23 ± 0.10 (1.39) | 4.58 (2.39) | 1.70 ± 0.17 | 2.05 ± 0.15 |
| k100 | 100 | 50 / 8 | 77.3 | 4.43 ± 0.07 (0.94) | 4.68 (2.06) | 1.92 ± 0.16 | 2.78 ± 0.19 |
| m100 | 100 | 40.38 / 6.46 | 22.9 | 3.83 ± 0.05 (0.57) | 4.78 (2.75) | 1.14 ± 0.13 | 5.75 ± 0.33 |
| m180 | 180 | 57.62 / 9.22 | 15.6 | 7.46 ± 0.12 (1.68) | 4.68 (2.54) | 1.68 ± 0.16 | 0.49 ± 0.26 |

- θ: persistence P(t) ∝ t^−θ, where P(t) is the fraction of runs whose last event comes later than t. Fitted from 3 to 8 ms, errors from bootstrap over runs.
- "True" means the vortex count of the simulation. "Light" means the cavity photon number only.
- k100 and m100 have an accepted light step in only 94 % and 76 % of the runs. Their mean covers those runs only.

What this shows:

1. **The mean time of the true last vortex event does not change measurably with κ.** All differences from k150 are below 0.3 ms, with errors of 0.23–0.28 ms.
2. **At fixed pump, the true θ rises as κ falls**, from 1.16 (k160) to 1.92 (k100), a 3.8σ difference.
3. **This looks like an effect of lattice depth, not of dissipation itself.** With the pump rescaled to keep the depth, κ = 100 kHz gives θ = 1.14. m180 is 1.7σ above k150, which may be noise.
4. **The light steps in these 10 ms runs do not measure vortex times reliably.** They shift strongly with κ although the vortices do not. The cause is a slow drift of the light (see "Traps").
5. **A longer hold helps.** In 250 earlier runs with a 25 ms hold, the last light step has a rank correlation of 0.82 with the true last event (0.60 in k150), and its persistence curve follows the true one closely after about 6 ms. Fitted from 6 to 18 ms, the light gives θ = 1.35 ± 0.19 and the true events θ = 1.37 ± 0.18. This window was chosen after seeing the curves, so it needs a check on new runs.

Figures: `results/persistence_loglog.png` (log-log with error bars and fits), `results/persistence.png`, `results/last_event.png`, `results/examples.png`.

## Conditions

All runs use `torchgpe_v2/aging/script7.py` with this command (k150), and change only κ and, for m100 and m180, the pump:

```
python script7.py --N_particles 10000 --temperature 20 --box_length 8e-6 --grid_size 10e-6 --N_grid 100 \
  --VP_high 50 --T_ramp_up 5e-3 --t_high 1e-3 --T_ramp_down 1.8e-3 --VP_low 8 --VP_hold_rate 3.5 \
  --t_hold 10e-3 --gamma 0.1 --gamma_high 0 --gamma_hold 0 --cavity_detuning=-0.05e6
```

These settings were tuned by hand so that single vortex losses show as steps in the light. Keep them unless you mean to change them.

- **k160, k150, k130, k100:** same pump, different κ. This also changes the lattice depth.
- **m100, m180:** the cavity-induced lattice scales as VP/(Δ̃² + κ²), with Δ̃ ≈ −206 kHz the dispersively shifted detuning. The pump is rescaled to keep this ratio equal to k150.
- **m180 only:** `--scatter_loss_fraction 0.8677` cancels the larger photon-scattering loss of its stronger pump. m100 is not corrected and ends with 7409 atoms instead of 7056.
- **κ ≥ 200 kHz with pump 50/8 gives no light.** The reference sits just above the self-organization threshold (see `runs/pilot`).

`--cavity_decay` (κ/2π in Hz, default 150e3) was added to `script7.py` for this study. The run scripts need a version of `script7.py` that has it.

## Folder layout

| Path | Content |
|---|---|
| `scripts/` | Everything needed to run and analyse |
| `runs/main/COND/sSEED/*.hdf5` | The study: 6 conditions × seeds 4001–4200 |
| `runs/long/sSEED/*.hdf5` | 250 earlier runs at κ = 150 kHz: 25 ms hold, `--VP_hold_rate 3.8`, otherwise the same command |
| `runs/pilot/` | κ pilot with seeds 3001–3006 (`p75` = κ 75 kHz at pump 50/8; `m75`, `m300` = rescaled pump), plus seed 1010 on GPU (`pilot150`) and CPU (`pilotcpu`) |
| `runs/reference/` | The original notebook run (seed 1010) used to check that the batch reproduces it |
| `runs/logs.tar.gz` | Simulation logs |
| `results/` | Tables (`.txt`), figures and per-run times (`.pkl`) |

`runs/` is about 1.6 GB and is listed in `.gitignore`, so **a fresh git clone does not contain it**. Copy it separately, or regenerate `runs/main` as described below. `runs/long` has no script here. Regenerate it with `T_HOLD=25e-3 RATE=3.8` and `run1.sh`, seeds 1001–1250.

The intermediate thermal and VP_high states (12 GB) were not kept. They are recreated automatically in `cache/`, which can be deleted at any time.

### Inside an HDF5 file

| Dataset | Meaning |
|---|---|
| `cavity/alpha_post_quench` | Complex cavity field every 1 µs from the start of the quench ramp. Light = \|α\|² |
| `monitor/vortices_post_quench` | Vortices + antivortices in the central 65 % of the box, every 0.1 ms |
| `monitor/state_times_post_quench` | Times of those counts, in s |
| `monitor/N_post_quench`, `order_…`, `Delta_tilde_…` | Atom number, order parameter, shifted detuning (Hz), every 1 µs |
| `states/post_quench` | Wavefunction at the end of the run only |
| `*_pump_ramp` | The same quantities before the quench |

All input parameters are stored as file attributes.

## How to run

Python 3.11 with torch, numpy, scipy, h5py, matplotlib, psutil and tqdm. The study used the conda environment `torchfix` (torch 2.15.0, numpy 2.4.6, scipy 1.17.1, h5py 3.16.0, matplotlib 3.11.2).

```
export PERSIST_PY=/path/to/envs/torchfix/bin/python      # default: python
cd persist/scripts

./analyse_all.sh                 # all tables and figures, about 30 s; overwrites results/
./run_all.sh 20 4001 4200        # simulations: 20 in parallel, seeds 4001-4200; finished runs are skipped
./run1.sh k150 150e3 50 8 4201   # one run: COND KAPPA VP_HIGH VP_LOW SEED
$PERSIST_PY status.py            # finished runs per condition
```

One run takes about 20 s on one CPU core. The 1200 runs took a little over an hour with 20 in parallel on 24 cores. To leave the stored data untouched, redirect the output:

```
PERSIST_RUNS=/some/runs ./run_all.sh 20 5001 5200
PERSIST_RUNS=/some/runs PERSIST_RESULTS=/some/results ./analyse_all.sh
```

Runs are deterministic for a given seed. On the original machine, this folder reproduced every table and two re-run simulations exactly.

### Scripts

| Script | Purpose |
|---|---|
| `env.sh`, `paths.py` | Folders and settings, all overridable by environment variables |
| `run1.sh`, `run_all.sh` | One simulation; the six conditions |
| `detect.py` | Light cleaning and step fit, shared by the other scripts |
| `analyse.py` | Last-step and last-event table, tests against k150, `last_event.png`, `examples.png` |
| `null_check.py COND` | Are late steps real? Checks vortex-free runs and removes the common drift |
| `persist_kappa.py COND` | Persistence for 11 light criteria and the truth. `COND = long` uses `runs/long` |
| `persist_plot.py` | θ comparison, `persistence.png` and `persistence_loglog.png` |
| `persist_light.py` | Light version of the κ comparison (same pump), with the true curves behind it: `persistence_light.png`, `persist_light.txt`. In the 10 ms runs it exaggerates the κ dependence of θ |
| `pilot_check.py COND …` | Summary of pilot runs; `pilot150` is compared with the reference run |

## Method

**Light step** (same fit as the plateau cell of `examples/Quench.ipynb`):

1. Subtract the two oscillations of the light (350–1500 Hz and 3–7 kHz).
2. Fit flat plateaus with jumps from 2.36 ms to 99 % of the run. Plateaus last at least 1 ms, and each extra jump costs 15 × the noise variance.
3. Merge jumps smaller than 1.5 photons, smallest first.
4. The last remaining **downward** jump is the last light step, because a vortex loss lowers the light.

A step can therefore only be found between about 3.4 ms and 1 ms before the end of the fit.

**True last event:** last decrease of the vortex count after a 1.1 ms median filter, which removes short flickers at the edge of the counting region.

**Persistence:** uses `run_persistence`, `survival` and `fit_power_law` from `torchgpe_v2/aging/persist_.py`. Criteria compared:

- the last step, with and without the common drift removed
- the time the light settles within 3σ of its final level, for several filters
- the first time it reaches the final level

The docstring of `persist_kappa.py` defines each one.

## Traps

- **Drift looks like steps.** The average light falls slowly during the hold (k150: 21.2 to 18.8 photons between 4–5 and 9.5–10.5 ms), and the plateau fit turns that slope into steps. In k150, 48 % of the vortex-free runs still show a step after 4.5 ms; in m180, 99 %. Always look at vortex-free runs.
- **Subtracting the mean light of the other runs** lowers this to 1 % in k150, but then only 31 % of the runs keep a step of at least 1.5 photons.
- **A plausible θ is not proof.** In k150, one filter (`reachfl`) gives a θ close to the truth with a run-by-run correlation of only about 0.1. Check the correlation with the true times as well (`rho(true)` in the tables).
- **Filters that wait for the final level** follow drift and residual oscillation. In the 25 ms runs their rank correlation with the truth is 0.15–0.47, against 0.82 for the last step.
- **θ depends on the fit window**, and over 3–8 ms an exponential describes the 10 ms data at least as well as a power law. Do not claim a power law from these runs.
- **The photon threshold is not neutral between conditions**, because the light level changes with κ. `analyse.txt` also lists 2.5 photons and a threshold scaled with the light (`scal`).

## Limits of the model

The cavity field follows the atoms instantly (adiabatic elimination). κ therefore acts only through the lattice depth, the light level and the photon-scattering loss. Effects of a delayed cavity field, such as cavity cooling or friction, cannot appear in these simulations.

The step results use noiseless light. Only the criterion `med1_7pc` includes photon counting noise at 7 % detection.

## Suggested next step (not done)

Repeat the conditions with a 25 ms hold and fit from about 6 to 18 ms:

```
T_HOLD=25e-3 PERSIST_RUNS=$PWD/../runs/hold25 ./run_all.sh 20 4001 4200
PERSIST_RUNS=$PWD/../runs/hold25 PERSIST_RESULTS=$PWD/../results_hold25 ./analyse_all.sh
```

Before trusting that analysis, adapt the settings chosen for 11.8 ms runs:

- `F0 = 0.2` in `detect.py` is a fraction of the run, so the fit in `analyse.py` and `null_check.py` would start at 5.4 ms. `persist_kappa.py` always starts at 2.36 ms.
- The fit window `W` in `persist_plot.py` is 3–8 ms.
- The time axis in `analyse.py` ends at 11.8 ms.
