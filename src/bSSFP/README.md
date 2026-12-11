# Phase 5 — T2STIR and T2p bSSFP readouts

This package simulates the same bSSFP readout from the prepared particle states
in `src/T2STIR/phase4_t2stir_outputs/t2stir_prepared_tifill.npz` and
`src/T2STIR/phase4_t2stir_outputs/t2p_prepared_baseline.npz`. The T2STIR file
already contains its post-preparation `TI_fill` wait; the readout does not
apply that wait again. The T2p baseline intentionally has no post-preparation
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

The defaults use 10 LFA pulses, 22 lines before center, 60-degree bSSFP
excitation, TR/TE of 2.6/1.3 ms, and linear phase encoding. The 44-line
phase-encoding dimension is chosen so its center is reached after 22 lines.
The first-version output is 128 readout samples by 44 phase-encoding lines.
The 200 x 200 mm phantom FOV is retained, resulting in unequal pixel sizes.

The LFA flip angles are initialized as a linear ramp from 6 to 60 degrees.
This is an implementation assumption based on the paper's description of
linear flip-angle catalysis; confirm the exact pulse schedule before interpreting
results as an exact reproduction.

Changing the LFA count, pre-center line count, or TR changes T2STIR's required
`TI_fill`. Regenerate the T2STIR prepared NPZ with matching timing before
running it; the loader rejects inconsistent T2STIR timing metadata. T2p uses
the saved wait duration without imposing the T2STIR fat-null timing rule.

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
center sample is 1.3 ms later than the stored nominal `TI_fat`. That `TI_fat`
reference does not indicate a T2p fat-null target. The comparison figure uses
the same magnitude scale for both images and compares mean signal by tissue.
Because the saved post-preparation waits differ, image differences reflect
both preparation contrast and elapsed-time effects; this is not a timing-matched
isolation of the preparation modules.

This is an idealized simulation: it does not yet include coil sensitivity,
noise, cardiac motion, or spatially varying B0/B1. The output image has only
44 phase-encoding lines and anisotropic pixels. Verify the signal and
reconstruction conventions before treating the image as a quantitative result.
