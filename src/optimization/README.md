# Phase 7 focused optimization experiments

Run the four independent experiments sequentially from the repository root:

```powershell
.\.venv\Scripts\python.exe -m src.optimization.run_experiments
```

Individual entry points:

```powershell
.\.venv\Scripts\python.exe -m src.optimization.experiment_a
.\.venv\Scripts\python.exe -m src.optimization.experiment_b
.\.venv\Scripts\python.exe -m src.optimization.experiment_c
.\.venv\Scripts\python.exe -m src.optimization.experiment_d
```

The experiments use the full phantom and reuse existing baseline readouts and
prepared states when their sequence settings match. They are deliberately
modular; they do not form a Cartesian parameter grid. The optimization-only
readout config batches up to 20,000 particles (the current phantom has 18,599)
to reduce repeated CPU operator calls; preparation batches are capped at 8,192
to limit peak memory. Phase 2-6 defaults are unchanged.

## Noise and CNR

Noise is added as independent complex Gaussian samples in k-space before the
repository's size-normalized 2D IFFT. The configured target is
`0.05 a.u.` standard deviation per real/imaginary image component, converted to
the corresponding k-space component standard deviation using
`sigma_k = sigma_image * sqrt(number_of_pixels)`. Magnitude is calculated only
after reconstruction. CNR uses the measured standard deviation of background
magnitude pixels (falling back to the normal-myocardium ROI only if there are
fewer than two background pixels), not the input complex-component sigma.
Outputs record the target sigma, actual k-space sigma, measured noise SD, ROI,
and RNG seed.

## Outputs

Experiment A writes `grid_search.csv`, `experiment_a_te_prep.json`, and
`grid_search.png`. Experiment B writes the requested TEprep=60 ms TI and flip-angle CSV/JSON
summaries and `parameter_tuning.png`. It then selects the best valid 64-line
T2STIR TEprep from Experiment A, repeats a focused TI sweep around that TEprep's
analytical TI, and runs its candidate flip-angle sweep. The combined measured
candidate and the TE60/Eq. (2)/60-degree baseline are written to
`optimized_configuration.json`; these supplemental candidate sweeps are also
saved as CSV/JSON. Experiments C and D write their own CSV/JSON summaries and
figures.
All summaries and figures are placed in `results/data` and `results/figures`.

The TI sweep compensates the readout TE explicitly:
`TI_fill = target_center_TI - (R + N) * TR - TE`. This makes each requested
sweep value the actual k-space-center sampling time. The 64-line, R=10
baseline Eq. (2) TI_fill convention remains unchanged elsewhere.

For the preparation CLI, run:

```powershell
.\.venv\Scripts\python.exe .\src\T2STIR\run_phantom_t2stir.py --te-prep 60 --n-lines 22 --r-lfa 10 --tr-bssfp 2.6
```

`--n-lines` is the number of phase-encode lines before k-space center.
