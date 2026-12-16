# 2D Myocardial Edema MRI Simulation

A research simulation for exploring myocardial edema MRI preparation and
readout settings on a labeled 2D cardiac phantom. The project connects phantom
generation, T2STIR/T2p preparation, single-shot bSSFP readout, image
reconstruction, and focused parameter experiments.

> **Scope:** These are idealized simulation results, not clinical predictions
> or scanner measurements. See [Limitations](#limitations) before interpreting
> signal or CNR values.

## Pipeline

1. **Phantom** — create a particle-based cardiac phantom with tissue labels.
2. **Preparation** — simulate T2STIR or T2p preparation using the mBIR-4
   waveform, with an optional spoiler.
3. **Readout** — apply the bSSFP LFA train and acquire k-space.
4. **Reconstruction and metrics** — reconstruct the image and calculate
   tissue-wise signal, contrast ratios, and simulated CNR.
5. **Experiments** — evaluate selected parameter sweeps and sensitivity cases.

The configurable end-to-end runner is
[src/full_sequence_pipeline.py](src/full_sequence_pipeline.py). For the
readout API, timing conventions, and configuration details, see
[src/bSSFP/README.md](src/bSSFP/README.md).

## Setup

The pinned dependencies are listed in [requirements.txt](requirements.txt).
With Python 3.11 installed, create and activate an environment in PowerShell:

```powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run the pipeline

Run the default T2STIR preparation and bSSFP readout:

```powershell
.\.venv311\Scripts\python.exe .\src\full_sequence_pipeline.py
```

To select T2p from Python instead:

```powershell
.\.venv311\Scripts\python.exe -c "from src.full_sequence_pipeline import FullSequenceConfig, run_full_sequence; run_full_sequence(FullSequenceConfig(preparation_mode='T2p'))"
```

`FullSequenceConfig` accepts the preparation mode and sequence/readout settings.
T2STIR derives its `TI_fill` from the preparation and bSSFP timing; T2p does
not use the T2STIR fat-nulling wait. The default pipeline saves its images,
readout data, configuration, and tissue report under `src/phase6_outputs/`.
See the [Phase 6 and readout guide](src/bSSFP/README.md) for a Python API
example and details.

## Phase 7 experiments

The focused optimization suite runs four experiments sequentially:

```powershell
.\.venv311\Scripts\python.exe -m src.optimization.run_experiments
```

| Experiment | Focus |
| --- | --- |
| **A — TEprep and preparation mode** | Compare T2STIR and T2p across TEprep settings and selected readout resolutions. |
| **B — TI and flip angle** | Sweep target k-space-center TI and bSSFP flip angle; evaluate a tuned candidate against a baseline. |
| **C — LFA ablation** | Compare readouts with and without the LFA train, including tissue signal and background residuals. |
| **D — sensitivity and robustness** | Explore TI offsets, B1 scaling, off-resonance, and tissue-relaxation variations. |

Experiments are targeted sweeps, not a full Cartesian search across every
parameter. They reuse compatible baseline data where possible. Individual
commands, metric definitions, and noise handling are documented in
[src/optimization/README.md](src/optimization/README.md).

## Selected results

### TEprep and mode comparison

The panels compare edema-normal signal difference, contrast ratio, and
noise-based CNR across the evaluated TEprep values.

![T2STIR and T2p TEprep sweep](results/figures/grid_search.png)

The following figure compares a baseline T2p case with nominal and tuned
T2STIR-bSSFP cases. Compare timing and configuration metadata alongside the
images; the modes do not necessarily use the same post-preparation delay.

![Baseline T2p versus nominal and tuned T2STIR](results/figures/final_optimized_comparison.png)

### Parameter tuning and robustness

![TI and bSSFP flip-angle tuning](results/figures/parameter_tuning.png)

![LFA catalysis ablation](results/figures/lfa_ablation.png)

![TI, B1/B0, and tissue-relaxation sensitivity](results/figures/sensitivity_and_robustness.png)

### Optimized sequence and acquisition

The sequence overview shows preparation waveforms, acquired k-space, and the
timing of `TI_fill`, the LFA train, and the k-space-center ADC sample.

![Optimized T2STIR-bSSFP sequence overview](results/figures/optimized_sequence.png)

Experiment summaries and per-run data are saved under `results/data/`; plots
are saved under `results/figures/`. The latest saved optimized configuration is
in [results/data/optimized_configuration.json](results/data/optimized_configuration.json).

## Metrics and limitations

- **Signal difference** measures the absolute edema-to-normal-myocardium mean
  signal difference; it is not the same objective as CNR.
- **Contrast ratios** report tissue mean signal relative to normal myocardium.
- **CNR** is simulated using an assumed Gaussian noise model. Phase 7 records
  its noise settings and estimates noise from background magnitude pixels;
  results depend on that model, ROI, and random seed.
- The phantom uses idealized tissue properties and normalized magnetization.
  The model does not represent patient variability, coil sensitivity, motion,
  or all scanner effects.
- Resolution changes affect sampling and tissue-to-pixel mapping. Interpret
  resolution comparisons with their FOV, matrix, and ROI definitions.
- The T2STIR/T2p comparison should be read with each mode's timing in mind:
  T2STIR uses calculated `TI_fill`, while the standard T2p baseline has no
  T2STIR fill delay.

## Repository map

```text
src/
  phantom/       Phase 2 phantom generation
  T2STIR/        Preparation waveforms, timing, and simulation
  bSSFP/         Readout, reconstruction, and comparisons
  optimization/  Phase 7 experiments and metrics
  full_sequence_pipeline.py
results/
  data/          Experiment CSV/JSON summaries and saved simulation data
  figures/       Experiment plots
```
