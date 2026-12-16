# Phase 7: Optimization and Robustness Experiments

Phase 7 runs focused simulations on the Phase 2 phantom to compare preparation
and readout settings. The experiments use the Phase 4 preparation and Phase 5
bSSFP readout; they are separate studies, not a single Cartesian parameter
grid. Generated tables and figures are saved in the repository-level
`results/data/` and `results/figures/` directories.

These are synthetic-phantom results for method development, not scanner
measurements or clinical predictions.

## Requirements

Run commands from the repository root. The Phase 2 files
`src/phantom/phase2_phantom_outputs/cmrsim_particle_inputs.npz` and
`cardiac_2d_phantom.npz` must exist, and the project's Python dependencies must
be installed in `.venv`.

## Running the experiments

Run the complete A–D suite sequentially:

```powershell
.\.venv\Scripts\python.exe -m src.optimization.run_experiments
```

Or run a single experiment:

```powershell
.\.venv\Scripts\python.exe -m src.optimization.experiment_a
.\.venv\Scripts\python.exe -m src.optimization.experiment_b
.\.venv\Scripts\python.exe -m src.optimization.experiment_c
.\.venv\Scripts\python.exe -m src.optimization.experiment_d
```

Experiment B uses Experiment A's TEprep results to select a candidate. If the
Experiment A JSON results are missing, B runs A first. The scripts reuse
matching cached readouts where possible; rerunning them may replace generated
files in `results/data/` and `results/figures/`.

The optimization readout batches up to 20,000 particles (the current phantom
has 18,599); preparation batches are capped at 8,192 to limit CPU memory use.
These settings do not change the Phase 2–6 defaults.

To regenerate the final comparison image or the optimized timing/waveform
figure after the experiment outputs exist:

```powershell
.\.venv\Scripts\python.exe -m src.optimization.run_combined_optimized
.\.venv\Scripts\python.exe -m src.optimization.plot_optimized_sequence
```

## Experiments

| Experiment | What it evaluates | Main sweep |
| --- | --- | --- |
| **A — TEprep and preparation mode** | T2STIR-bSSFP versus T2p-bSSFP; also compares T2STIR readout matrices. Reports edema–normal signal difference, edema/normal contrast ratio, fat/normal ratio, and CNR. | TEprep 40–70 ms in 5 ms steps at 44 phase lines for T2STIR and T2p; additional T2STIR cases at 64 lines for TEprep 40–60 ms. |
| **B — TI and flip angle** | Sweeps the requested fat-null time and bSSFP flip angle, then evaluates a candidate using the best valid 64-line T2STIR TEprep from A. | At TEprep=60 ms: target TI 105–135 ms in 5 ms steps with 44 lines; flip angle 40°–80° in 10° steps with 64 lines. Candidate TI is swept at ±5, ±10, and ±15 ms around the selected TEprep's analytical TI; the candidate flip sweep uses 40°–80°. |
| **C — LFA catalysis ablation** | Compares reconstructed images, tissue signals, and background magnitude variation with and without the LFA train. | TEprep=60 ms, 64 phase lines; R=0 versus R=10. |
| **D — sensitivity and tissue robustness** | Evaluates changes to TI, preparation B1, B0 off-resonance, and tissue relaxation values. | At TEprep=60 ms and 64 lines: TI offsets −10/0/+10 ms; B1 preparation scale 0.8/1.0/1.2; B0 offsets −20/−10/0/+10/+20 Hz; nominal tissue values, both myocardium/edema T1/T2 values −10% or +10%, and a narrowing case (normal +10%, edema −10%). |

Experiment B sets its fill delay to
`TI_fill = TI_target - (R + N) * TR - TE`, so the requested TI targets the
center ADC sample, including the readout's TE offset. This sweep-specific
convention does not alter the regular Phase 5 timing formula.

## Noise and metrics

The experiments add independent complex Gaussian noise in k-space before the
size-normalized 2D inverse FFT. The target standard deviation is 0.05 a.u. per
real/imaginary image component, converted to k-space as
`sigma_k = sigma_image * sqrt(number_of_pixels)`. The default random seed is
42. Magnitude is computed after reconstruction.

CNR is the absolute difference between noisy edema and normal-myocardium mean
magnitudes divided by the **measured standard deviation of background
magnitude pixels**. If fewer than two background pixels are available, the
normal-myocardium ROI is used to estimate noise. Results record the target
image-component sigma, k-space sigma, measured noise standard deviation, ROI,
and seed. This is a simulation metric, not a scanner-calibrated clinical CNR.

## Outputs

| Output | Description |
| --- | --- |
| `results/data/grid_search.csv`, `experiment_a_te_prep.json` | Experiment A metrics and settings. |
| `results/data/experiment_b_*.csv`, `experiment_b_*.json` | Experiment B baseline and candidate TI/flip sweeps. |
| `results/data/optimized_configuration.json` | Selected candidate and its readout, timing, tissue metrics, and noise settings. |
| `results/data/experiment_c_lfa_ablation.csv`, `experiment_c_lfa_ablation.json` | Experiment C metrics. |
| `results/data/experiment_d_sensitivity.csv`, `experiment_d_sensitivity.json` | Experiment D sensitivity and tissue-robustness metrics. |
| `results/data/*.npz` | Prepared particle states, readout results, and noisy images for individual cases. |
| `results/figures/grid_search.png` | TEprep and preparation-mode comparison. |
| `results/figures/parameter_tuning.png` | TI and flip-angle sweeps. |
| `results/figures/lfa_ablation.png` | R=0 versus R=10 comparison. |
| `results/figures/sensitivity_and_robustness.png` | TI, B1/B0, and tissue-value sensitivity. |
| `results/figures/final_optimized_comparison.png` | Baseline, nominal, and selected T2STIR image comparison. |
| `results/figures/optimized_sequence.png` | Optimized preparation, acquired k-space, and timing overview. |

The current saved `optimized_configuration.json` selects TEprep=40 ms,
target TI≈173.03 ms, and an 80° flip angle for its candidate comparison. That
is the selected result under the tested candidate sweeps and metrics; it is
not a global optimization over every sequence parameter or a clinical
recommendation.

## Figure gallery

![TEprep sweep across T2STIR-bSSFP and T2p-bSSFP](../../results/figures/grid_search.png)

![Simulated TI and flip-angle tuning](../../results/figures/parameter_tuning.png)

![LFA catalysis ablation](../../results/figures/lfa_ablation.png)

![Hardware and tissue robustness](../../results/figures/sensitivity_and_robustness.png)

![Final T2p and T2STIR comparison](../../results/figures/final_optimized_comparison.png)

![Optimized sequence timing and waveforms](../../results/figures/optimized_sequence.png)
