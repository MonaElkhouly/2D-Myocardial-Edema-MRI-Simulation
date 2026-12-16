# Phase 5 — T2STIR and T2p bSSFP readouts

This package simulates the same bSSFP readout from the prepared particle states
in `src/T2STIR/phase4_t2stir_outputs/t2stir_prepared_baseline.npz` and
`src/T2STIR/phase4_t2stir_outputs/t2p_prepared_baseline.npz`. The T2STIR file
contains the state immediately after preparation, before `TI_fill`. The bSSFP
runner calculates and simulates `TI_fill` from the selected readout settings
before the LFA train. The T2p baseline intentionally has no post-preparation
wait; its `ti_fill_ms` metadata is not applied as a delay.

## Editable settings

Readout-specific parameters are in `src/bSSFP/config.py`, including the RF
flip angle and phase cycle, LFA ramp, readout matrix, FOV, RF pulse duration,
and gradient ramp.

The shared timing values are in `src/T2STIR/config.py`:

- `DEFAULT_R_LFA`
- `DEFAULT_N_LINES_BEFORE_CENTER`
- `DEFAULT_TR_BSSFP_MS`
- `DEFAULT_TE_BSSFP_MS`

The defaults use 10 LFA pulses, 32 lines before center, 60-degree bSSFP
excitation, TR/TE of 2.6/1.3 ms, and linear phase encoding. The 64-line
phase-encoding dimension is chosen so its center is reached after 32 lines.
The output is 128 readout samples by 64 phase-encoding lines. The 200 x 200 mm
phantom FOV is retained, resulting in unequal pixel sizes.

The LFA flip angles are initialized as a linear ramp from 6 to 60 degrees.
This is an implementation assumption based on the paper's description of
linear flip-angle catalysis; confirm the exact pulse schedule before interpreting
results as an exact reproduction.

Changing the LFA count, pre-center line count, or TR automatically recalculates
T2STIR's required `TI_fill`; it must be non-negative. No T2STIR preparation
rerun is needed when changing only these bSSFP timing settings. If the T2STIR
preparation itself changes, regenerate its zero-wait baseline. T2p uses its
saved wait duration without imposing the T2STIR fat-null timing rule.

## Run

From the repository root:

```powershell
.\.venv311\Scripts\python.exe -m src.bSSFP.run_t2stir_bssfp
```

The script runs both prepared states with identical readout settings and writes:

- `src/bSSFP/phase5_bssfp_outputs/t2stir_bssfp_readout.npz`
- `src/bSSFP/phase5_bssfp_outputs/t2p_bssfp_readout.npz`
- `src/bSSFP/phase5_bssfp_outputs/t2stir_bssfp_overview.png`
- `src/bSSFP/phase5_bssfp_outputs/t2stir_bssfp_timing.png`
- `src/bSSFP/phase5_bssfp_outputs/t2stir_vs_t2p_bssfp_comparison.png`

To compare T2STIR resolution at 44, 64, and 76 phase-encode lines, run:

```powershell
.\.venv311\Scripts\python.exe -m src.bSSFP.compare_phase_encode_lines
```

This saves one NPZ per line count and
`src/bSSFP/phase5_bssfp_outputs/t2stir_bssfp_line_count_comparison.png`.
It also saves
`src/bSSFP/phase5_bssfp_outputs/t2stir_bssfp_line_count_contrast.png`,
comparing edema, fat, and blood mean-signal ratios against normal myocardium.
These are signal ratios, not CNR, because this simulation has no noise model.
Each run recalculates `TI_fill` to keep the T2STIR k-space-center timing fixed.
The comparison figure normalizes displayed signal by pixel area so intensity
changes from voxel size do not dominate the resolution comparison; saved NPZ
images remain unchanged.

The NPZ contains raw k-space, reconstructed complex and magnitude images,
the downsampled tissue-label map, k-space coordinates, and timing/settings
metadata. The overview figure includes the phantom labels, reconstructed image,
k-space magnitude, and mean magnitude by tissue.

## Timing convention and limitations

The readout uses finite-duration RF pulses, balanced readout/phase-encoding
gradients, ADC sampling, and CMRsim's particle signal accumulator. For each
prepared state, the k-space-center sample occurs at
`wait_duration + (n_lfa_pulses + n_lines_before_center) * TR + TE`.
The T2STIR timing equation does not include the ADC TE offset, so its default
center sample is 1.3 ms later than nominal `TI_fat`. That `TI_fat`
reference does not indicate a T2p fat-null target. The comparison figure uses
the same magnitude scale for both images and compares mean signal by tissue.
Because T2STIR applies calculated `TI_fill` and the T2p baseline has no wait,
image differences reflect both preparation contrast and elapsed-time effects;
this is not a timing-matched isolation of the preparation modules.

## Phase 6 — End-to-end T2STIR/T2p-bSSFP pipeline

Run the full Phase 2 phantom through the selected preparation, bSSFP readout,
image reconstruction, and tissue-wise signal reporting with one command from
the repository root:

```powershell
.\.venv311\Scripts\python.exe .\src\full_sequence_pipeline.py
```

The runner exposes `FullSequenceConfig` and `run_full_sequence` for repeated
parameterized runs from Python. The bSSFP settings are supplied as a
`BSSFPConfig`. `preparation_mode` accepts `"T2STIR"` (the default) or `"T2p"`.
T2STIR derives `TI_fat` and `TI_fill` from `TEprep`, LFA count, lines before
k-space center, and TR. T2p has no T2STIR fat-nulling wait and does not apply
`TI_fill`. Each mode saves to separate output filenames under
`src/phase6_outputs/`, so a T2p run does not replace T2STIR results. Set
`output_dir=None` to run a configuration without retaining output files, which
is useful for Phase 7 parameter sweeps.

Example: change phase-encode resolution without editing `TI_fill`:

```python
from dataclasses import replace

from src.bSSFP.config import DEFAULT_CONFIG
from src.full_sequence_pipeline import FullSequenceConfig, run_full_sequence

readout = replace(
    DEFAULT_CONFIG,
    n_phase_encode_lines=76,
    n_lines_before_center=38,
)
result = run_full_sequence(
    FullSequenceConfig(bssfp_config=readout, output_dir=None)
)
print(result.config.ti_fill_ms, result.cnr_edema_normal)
```

Changing `n_lfa_pulses` also requires a matching `lfa_flip_angles_deg` schedule.

Select T2p preparation with:

```python
result = run_full_sequence(
    FullSequenceConfig(preparation_mode="T2p", output_dir=None)
)
```

The pipeline reports edema/normal and fat/normal signal ratios and a simulated
edema/normal CNR. CNR uses independent Gaussian noise added to the complex
image; its sigma and seed are configurable and are assumptions, not measured
scanner noise. Signals use normalized `M0=1` and omit coil sensitivity, motion,
and patient data, so they are relative simulation results, not clinical
predictions.

This is an idealized simulation: it does not yet include coil sensitivity,
noise, cardiac motion, or spatially varying B0/B1. The output image has only
64 phase-encoding lines and anisotropic pixels. Verify the signal and
reconstruction conventions before treating the image as a quantitative result.
