# Simulation-Based Optimization of Cardiac MRI Pulse Sequences for Myocardial Edema Detection

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![TensorFlow 2.15](https://img.shields.io/badge/tensorflow-2.15.1-orange.svg)](https://www.tensorflow.org/)
[![CMRsim 0.31](https://img.shields.io/badge/CMRsim-0.31-green.svg)](https://github.com/mrphysics-bonn/cmrsim)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

This repository contains a numerical MRI simulation workflow for studying
myocardial edema contrast in a synthetic cardiac phantom. It uses CMRsim for
Bloch magnetization evolution, models an adiabatic T2STIR preparation and a
single-shot bSSFP readout, and compares simulated tissue signals.

The workflow is intended for method development and hypothesis generation.
The phantom and resulting images are not patient data, scanner measurements,
or clinically validated predictions.

## Contents

- [Executive summary and key results](#executive-summary-and-key-results)
- [Project workflow](#project-workflow)
- [Model and sequence summary](#model-and-sequence-summary)
- [Key timing equations](#key-timing-equations)
- [Selected results](#selected-results)
- [Installation and execution](#installation-and-execution)
- [Phase 7 optimization experiments](#phase-7-optimization-experiments)
- [Limitations](#limitations)
- [Repository layout](#repository-layout)
- [References](#references)
- [Selected Research Figures](#selected-research-figures)

## Executive summary and key results

The table compares the saved Phase 6 64-line baselines with the selected
Phase 7 candidate. Signals are mean reconstructed magnitudes in arbitrary
simulation units. The candidate is a different preparation/readout setting,
not a like-for-like TEprep comparison.

| Metric | T2p baseline | Nominal T2STIR | Selected T2STIR candidate |
| --- | ---: | ---: | ---: |
| TEprep (ms) | 60 | 60 | 40 |
| Phase lines / N | 64 / 32 | 64 / 32 | 64 / 32 |
| bSSFP flip angle | 60° | 60° | 80° |
| Center sample time/target (ms) | 110.50 | 126.76 | 173.03 |
| Normal myocardium mean | 1.038 | 0.483 | 0.677 |
| Edema mean | 1.478 | 0.965 | 1.277 |
| Fat mean | 1.191 | 0.073 | 0.087 |
| Edema-normal difference, ΔS | 0.441 | 0.481 | 0.600 |
| Edema/normal ratio | 1.425 | 1.996 | 1.887 |

The selected candidate maximizes the tested candidate-sweep objective; it is
not a global optimum. Its 80° flip angle and 40 ms TEprep differ from the
nominal 60°/60 ms Phase 6 baseline.

## Project workflow

| Phase | Purpose | Main implementation |
| --- | --- | --- |
| 2 | Generate a 2D cardiac phantom and particle inputs. | [`src/phantom/`](src/phantom/) |
| 3 | Inspect CMRsim and validate relaxation, RF rotation, and gradient phase. | [`src/simulation/`](src/simulation/) |
| 4 | Simulate mBIR-4 T2STIR/T2p preparation, spoiler, and recovery timing. | [`src/T2STIR/`](src/T2STIR/) |
| 5 | Run LFA catalysis, balanced bSSFP readout, and image reconstruction. | [`src/bSSFP/`](src/bSSFP/) |
| 6 | Connect preparation and readout, calculate tissue metrics, and optionally add noise. | [`src/full_sequence_pipeline.py`](src/full_sequence_pipeline.py) |
| 7 | Evaluate TEprep, TI, flip angle, LFA, hardware sensitivity, and tissue robustness. | [`src/optimization/`](src/optimization/) |

Phase 2 creates spatial maps and `cmrsim_particle_inputs.npz`. Phase 4 consumes
those particles and saves magnetization states as NPZ files. Phase 5 loads a
zero-wait prepared state, derives the appropriate T2STIR fill delay from its
readout configuration, then performs the bSSFP readout and reconstruction.
Phase 6 orchestrates preparation and readout in one Python pipeline, with a
prepared-particle NPZ as the handoff; it does not simulate both stages as one
continuous Bloch operator call.

## Model and sequence summary

### Synthetic phantom

The phantom is a 256 × 256 grid over a 200 × 200 mm field of view. Its modeled
tissues are LV blood, normal myocardium, edema, and fat. The current particle
input contains 18,599 particles; background pixels are excluded from the
particle list. M0 is normalized to 1.

| Region | Grid pixels | Area (%) | T1 (ms) | T2 (ms) | M0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Background | 46,937 | 71.62 | — | — | 0 |
| LV blood | 6,936 | 10.58 | 2076 | 121 | 1 |
| Normal myocardium | 7,690 | 11.73 | 1139 | 52 | 1 |
| Edema | 1,034 | 1.58 | 1434 | 75 | 1 |
| Fat | 2,939 | 4.48 | 449 | 53 | 1 |

This is a geometric test phantom, not a patient segmentation. Tissue values
come from different literature sources and include provisional assumptions;
see [`src/phantom/README_Phase_2_Cardiac_Phantom.md`](src/phantom/README_Phase_2_Cardiac_Phantom.md).

### Phase 4 T2STIR preparation

The current preparation settings preserve the explicit pulse durations and FM
sweep used for the mBIR-4 sequence:

- rAHP, AFP, and AHP durations: 2.56 ms, 5.12 ms, and 2.56 ms.
- Total frequency sweep: 4.88 kHz, or ±2.44 kHz.
- Pulse envelopes use tan/tanh modulation with 1:2:1 interpulse timing.
- Engineering defaults: `xi=3.0`, `tan(kappa)=5.0`, and maximum B1=0.025 mT.
- Default TEprep=60 ms; spoiler gradient Gx=20 mT/m for 5 ms.

The analytical preparation model is $M_z = \pm M_0 e^{-\mathrm{TE}_{\mathrm{prep}}/T_2}$.
The negative sign denotes T2STIR inversion; the positive sign denotes T2p.
Actual finite-pulse simulations may differ from this idealized expression.

### Phase 5 bSSFP readout

The default readout uses a 60° bSSFP flip angle, TR=2.6 ms, TE=1.3 ms,
R=10 LFA pulses with angles `k * 60° / 10` for k=1…10, a 64 × 128
phase/readout matrix, and linear phase encoding with N=32 lines before center.
The RF pulse is a 0.1 ms trapezoid, and RF phase alternates between 0° and
180°. Reconstruction uses a centered, size-normalized 2D inverse FFT and
produces complex and magnitude images.

The readout model balances the modeled Gx and Gy areas per TR to numerical
precision. Gz is zero. Centric ordering, partial Fourier, parallel imaging,
and coil sensitivity are not implemented.

## Key timing equations

For T2STIR, the analytical fat-null time after preparation is
$\mathrm{TI}_{\mathrm{fat}} = T_{1,\mathrm{fat}} \ln(1 + e^{-\mathrm{TE}_{\mathrm{prep}}/T_{2,\mathrm{fat}}})$.
With the current fat values and TEprep=60 ms, this gives TI_fat≈125.46 ms.

The nominal fill delay is
$\mathrm{TI}_{\mathrm{fill}} = \mathrm{TI}_{\mathrm{fat}} - (R+N)\mathrm{TR}$.
For R=10, N=22, and TR=2.6 ms, TI_fill≈42.26 ms. For the Phase 5 default
N=32, TI_fill≈16.26 ms. Phase 4 and Phase 5 have different N defaults, so
verify that the selected readout settings match the timing used for a run.

The center ADC sample occurs at TE within the TR, so it can be offset from
the nominal TI_fat target. The Phase 7 TI sweep explicitly accounts for this
readout TE when setting its fill delay.

## Selected results

For the saved Phase 6 64-line readout at TEprep=60 ms, the reconstructed ROI
mean magnitudes are in arbitrary simulation units:

| Tissue | T2STIR-bSSFP | T2p-bSSFP |
| --- | ---: | ---: |
| LV blood | 1.700 | 2.091 |
| Normal myocardium | 0.483 | 1.038 |
| Edema | 0.965 | 1.478 |
| Fat | 0.073 | 1.191 |

The edema-to-normal mean ratio is approximately 2.00 for T2STIR and 1.42 for
T2p in this saved comparison. These reconstruction units depend on the
simulation and normalization conventions and are not directly comparable to
absolute clinical signal measurements.

Phase 7's saved candidate configuration selects TEprep=40 ms, a target
center-sample TI of approximately 173.03 ms, and an 80° flip angle for its
candidate comparison. That candidate has a simulated edema-normal difference
of approximately 0.600 a.u. and contrast ratio of 1.887. It is the selected
case among the tested sweeps, not a global optimization over all possible
sequence settings.

## Installation and execution

Use Python 3.11 for the pinned CMRsim/TensorFlow environment. From the
repository root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Generate the Phase 2 phantom outputs by running the cells in
[`src/phantom/Phase_2_Cardiac_MRI_Digital_Phantom_Updated.ipynb`](src/phantom/Phase_2_Cardiac_MRI_Digital_Phantom_Updated.ipynb).
Then run the Phase 6 pipeline:

```powershell
.\.venv\Scripts\python.exe .\src\full_sequence_pipeline.py
```

To run the Phase 4 validation tests:

```powershell
.\.venv\Scripts\python.exe .\src\T2STIR\tests\test_adiabatic_pulses.py
.\.venv\Scripts\python.exe .\src\T2STIR\tests\test_mbir4_prep.py
.\.venv\Scripts\python.exe .\src\T2STIR\tests\test_spoiler.py
.\.venv\Scripts\python.exe .\src\T2STIR\tests\test_t2stir_full_prep.py
```

Run the Phase 5, 6, and 7 unit tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest src.bSSFP.tests.test_readout
.\.venv\Scripts\python.exe -m unittest src.test_full_sequence_pipeline
.\.venv\Scripts\python.exe -m unittest src.optimization.tests.test_noise_model
```

For simulator setup and the Phase 2–4 validation scripts, see
[`src/simulation/README.md`](src/simulation/README.md).

## Phase 7 optimization experiments

Run all four focused experiments sequentially:

```powershell
.\.venv\Scripts\python.exe -m src.optimization.run_experiments
```

The experiments cover:

1. TEprep sweeps for T2STIR-bSSFP and T2p-bSSFP, with 44-line comparisons and
   an additional 64-line T2STIR sweep.
2. Simulated TI and flip-angle tuning, including the center-sample TE offset.
3. LFA catalysis ablation at R=0 versus R=10.
4. TI, B1 scaling, B0 off-resonance, and tissue T1/T2 robustness.

CSV/JSON metrics and NPZ readout results are written to `results/data/`;
figures are written to `results/figures/`. The experiment-specific parameters,
noise model, and outputs are documented in
[`src/optimization/README.md`](src/optimization/README.md).

Noise for the Phase 7 experiments is generated as independent complex
Gaussian k-space noise before the inverse FFT. The target standard deviation
is 0.05 a.u. per real/imaginary image component, and the corresponding
k-space component standard deviation is scaled by the square root of the
number of pixels. CNR uses the measured standard deviation of background
magnitude pixels. This is a simulation metric, not scanner-calibrated CNR.

### Experiment A: TEprep and preparation-mode sweep

The following results use 44 phase-encode lines, N=22, R=10, TR=2.6 ms,
TE=1.3 ms, and a 60° bSSFP flip angle. The separate 64-line T2STIR sweep
uses N=32. Signals and CNR are in the simulation's arbitrary units.

| TEprep (ms) | Mode | Normal | Edema | Fat | ΔS | Edema/normal | CNR |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | T2STIR | 1.179 | 1.871 | 0.102 | 0.691 | 1.586 | 5.882 |
| 40 | T2p | 2.241 | 2.874 | 2.212 | 0.633 | 1.282 | 2.432 |
| 45 | T2STIR | 1.080 | 1.765 | 0.098 | 0.685 | 1.634 | 6.188 |
| 45 | T2p | 2.069 | 2.696 | 2.072 | 0.627 | 1.303 | 2.580 |
| 50 | T2STIR | 0.988 | 1.664 | 0.094 | 0.676 | 1.684 | 6.480 |
| 50 | T2p | 1.913 | 2.531 | 1.946 | 0.619 | 1.324 | 2.719 |
| 55 | T2STIR | 0.904 | 1.568 | 0.090 | 0.664 | 1.735 | 6.755 |
| 55 | T2p | 1.770 | 2.378 | 1.831 | 0.607 | 1.343 | 2.848 |
| 60 | T2STIR | 0.827 | 1.478 | 0.086 | 0.651 | 1.788 | 7.013 |
| 60 | T2p | 1.641 | 2.235 | 1.726 | 0.594 | 1.362 | 2.966 |
| 65 | T2STIR | 0.756 | 1.392 | 0.084 | 0.636 | 1.842 | 7.252 |
| 65 | T2p | 1.523 | 2.102 | 1.631 | 0.579 | 1.380 | 3.072 |
| 70 | T2STIR | 0.691 | 1.310 | 0.082 | 0.620 | 1.897 | 7.470 |
| 70 | T2p | 1.416 | 1.978 | 1.544 | 0.562 | 1.397 | 3.167 |

| TEprep (ms) | Lines / N | Normal | Edema | Fat | ΔS | Edema/normal | CNR |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | 64 / 32 | 0.700 | 1.212 | 0.074 | 0.512 | 1.731 | 8.083 |
| 45 | 64 / 32 | 0.639 | 1.146 | 0.073 | 0.507 | 1.793 | 8.385 |
| 50 | 64 / 32 | 0.582 | 1.082 | 0.072 | 0.500 | 1.858 | 8.647 |
| 55 | 64 / 32 | 0.531 | 1.022 | 0.072 | 0.491 | 1.926 | 8.867 |
| 60 | 64 / 32 | 0.483 | 0.965 | 0.073 | 0.481 | 1.996 | 9.043 |

At 44 lines, T2STIR ΔS is larger than T2p ΔS at each tested TEprep in this
simulation. The 44-line 60 ms result gives ΔS=0.651 a.u.; this is not
directly comparable with an absolute signal difference reported in the paper
because the image units depend on the simulation and reconstruction.

### Experiment B: TI and flip-angle sweeps

At TEprep=60 ms, R=10, N=22, 44 lines, and 60° flip angle, the TI sweep
explicitly accounts for the 1.3 ms readout TE in its fill delay.

| Target center TI (ms) | Normal | Edema | Fat | ΔS | Edema/normal | CNR |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 105 | 0.921 | 1.574 | 0.239 | 0.653 | 1.709 | 6.529 |
| 110 | 0.899 | 1.552 | 0.198 | 0.653 | 1.726 | 6.649 |
| 115 | 0.877 | 1.530 | 0.159 | 0.652 | 1.744 | 6.764 |
| 120 | 0.856 | 1.507 | 0.124 | 0.652 | 1.762 | 6.873 |
| 125 | 0.834 | 1.485 | 0.094 | 0.651 | 1.781 | 6.978 |
| 130 | 0.813 | 1.464 | 0.083 | 0.651 | 1.800 | 7.077 |
| 135 | 0.792 | 1.442 | 0.102 | 0.650 | 1.821 | 7.168 |

The 64-line flip-angle sweep uses TEprep=60 ms and N=32. The analytical
fat-null timing is unchanged across these flip-angle cases.

| Flip angle | Normal | Edema | Fat | ΔS | Edema/normal | CNR |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40° | 0.422 | 0.779 | 0.051 | 0.357 | 1.846 | 7.687 |
| 50° | 0.466 | 0.891 | 0.062 | 0.426 | 1.915 | 8.463 |
| 60° | 0.483 | 0.965 | 0.073 | 0.481 | 1.996 | 9.043 |
| 70° | 0.480 | 1.003 | 0.082 | 0.523 | 2.090 | 9.478 |
| 80° | 0.463 | 1.015 | 0.089 | 0.551 | 2.191 | 9.788 |

### Experiment C: LFA catalysis ablation

Both cases use TEprep=60 ms, 64 phase lines, and a 60° readout flip angle.
Background SD is the standard deviation of reconstructed background
magnitude.

| LFA pulses (R) | Normal | Edema | Fat | ΔS | Edema/normal | Background SD | CNR |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.528 | 1.048 | 0.458 | 0.519 | 1.982 | 0.397 | 1.351 |
| 10 | 0.483 | 0.965 | 0.073 | 0.481 | 1.996 | 0.047 | 9.043 |

### Experiment D: Sensitivity and tissue robustness

All rows use the 64-line, TEprep=60 ms baseline unless the case column
specifies a perturbation. Rounded metrics are reported from the saved
`experiment_d_sensitivity.json`.

| Perturbation | Setting | Normal | Edema | Fat | ΔS | Edema/normal | CNR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | nominal | 0.483 | 0.965 | 0.073 | 0.481 | 1.996 | 9.043 |
| TI target offset | −10 ms | 0.509 | 0.992 | 0.087 | 0.483 | 1.949 | 8.875 |
| TI target offset | +10 ms | 0.458 | 0.937 | 0.105 | 0.479 | 2.047 | 9.177 |
| Preparation B1 scale | 0.8× | 0.479 | 0.959 | 0.074 | 0.481 | 2.004 | 9.062 |
| Preparation B1 scale | 1.2× | 0.485 | 0.967 | 0.073 | 0.482 | 1.992 | 9.033 |
| B0 offset | −20 Hz | 0.411 | 0.870 | 0.106 | 0.459 | 2.116 | 8.135 |
| B0 offset | −10 Hz | 0.459 | 0.931 | 0.087 | 0.471 | 2.026 | 8.641 |
| B0 offset | +10 Hz | 0.492 | 0.978 | 0.072 | 0.486 | 1.987 | 8.574 |
| B0 offset | +20 Hz | 0.480 | 0.950 | 0.087 | 0.470 | 1.979 | 8.230 |
| Tissue T1/T2 change | Normal and edema −10% | 0.343 | 0.795 | 0.072 | 0.452 | 2.317 | 9.458 |
| Tissue T1/T2 change | Normal and edema +10% | 0.617 | 1.120 | 0.074 | 0.503 | 1.815 | 8.519 |
| Tissue T1/T2 change | Normal +10%, edema −10% | 0.617 | 0.828 | 0.074 | 0.211 | 1.341 | 4.016 |

Edema remains brighter than normal myocardium in each tested tissue
perturbation, including the narrowing case. These are finite simulated
conditions and do not establish clinical robustness.

## Limitations

- The phantom is synthetic and uses simplified geometry and tissue assumptions.
- The bSSFP readout does not model motion, blood flow, susceptibility, T2*,
  coil sensitivities, acceleration, or partial Fourier.
- B0/B1 and noise studies cover selected simulated conditions only; they are
  not clinical robustness or scanner validation.
- Tissue ROI statistics and CNR are tied to the current phantom, sequence,
  reconstruction, and noise definitions.
- The current bSSFP phase-encoding implementation supports linear ordering;
  centric ordering and N=0 are not implemented.
- Phase 4's default N=22 differs from the Phase 5 default N=32. The effective
  TI_fill must be calculated using the readout settings actually used.

## Repository layout

```text
src/
  phantom/                 Phase 2 phantom and generated inputs
  simulation/              Phase 3 simulator inspection and validation
  T2STIR/                  Phase 4 preparation, timing, and tests
  bSSFP/                   Phase 5 readout, reconstruction, and tests
  phase6_outputs/           Phase 6 saved pipeline results
  optimization/             Phase 7 experiments and documentation
results/
  data/                     CSV, JSON, and NPZ experiment outputs
  figures/                  Research figures linked below
```

## References

1. Zhu Y, Yang D, Zou L, Chen Y, Liu X, Chung YC. T2STIR preparation for
   single-shot cardiovascular magnetic resonance myocardial edema imaging.
   *Journal of Cardiovascular Magnetic Resonance*. 2019;21:72.
   [doi:10.1186/s12968-019-0583-y](https://doi.org/10.1186/s12968-019-0583-y).
2. Jenista ER, Rehwald WG, Chen EL, et al. Motion and flow insensitive
   adiabatic T2-preparation module for cardiac MR imaging at 3 Tesla.
   *Magnetic Resonance in Medicine*. 2013;70(5):1360–1368.
   [doi:10.1002/mrm.24584](https://doi.org/10.1002/mrm.24584).
3. Rakow-Penner R, Daniel B, Yu H, et al. Relaxation times of breast tissue
   at 1.5T and 3T measured using IDEAL. *Journal of Magnetic Resonance
   Imaging*. 2006;23(1):87–91.
   [doi:10.1002/jmri.20469](https://doi.org/10.1002/jmri.20469).

## Selected Research Figures

### 1. Primary Method Comparison: Baseline T2p vs. Nominal and Tuned T2STIR

Reconstructed magnitude images comparing baseline T2p with nominal and
fine-tuned T2STIR-bSSFP.

![Baseline T2p and nominal/tuned T2STIR comparison](results/figures/final_optimized_comparison.png)

### 2. Sequence Timing and Waveform Architecture

Optimized T2STIR preparation waveforms, spoiler gradient, and bSSFP readout
timing.

![Optimized T2STIR preparation, acquired k-space, and sequence timing](results/figures/optimized_sequence.png)

Detailed mBIR-4 RF pulse shapes and spoiler profiles are also available in
[`src/T2STIR/phase4_t2stir_outputs/fig1b_t2stir_waveforms.png`](src/T2STIR/phase4_t2stir_outputs/fig1b_t2stir_waveforms.png).

### 3. TEprep Optimization Sweep

T2STIR-bSSFP and T2p-bSSFP comparisons across TEprep settings, including
edema-normal signal difference, contrast ratio, and CNR.

![TEprep sweep comparing T2STIR-bSSFP and T2p-bSSFP](results/figures/grid_search.png)

### 4. Simulated TI and Flip-Angle Tuning

Simulated fat-null timing and the bSSFP flip-angle trade-off.

![Target TI and bSSFP flip-angle sweeps](results/figures/parameter_tuning.png)

### 5. LFA Catalysis Ablation

Reconstructed images and background variation with and without LFA catalysis.

![LFA catalysis ablation at two pulse counts](results/figures/lfa_ablation.png)

### 6. Hardware Sensitivity and Tissue Robustness

Simulated contrast sensitivity to B1 scaling, B0 offsets, timing, and tissue
relaxation variation.

![TI, B1/B0, and tissue-relaxation sensitivity](results/figures/sensitivity_and_robustness.png)
