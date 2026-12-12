# T2STIR sequence optimization

Run the full T2STIR preparation and bSSFP readout grid search from the
repository root:

```powershell
.\.venv\Scripts\python.exe .\src\optimization\grid_search.py
```

The script evaluates the configured TEprep grid, computes TI_fat and TI_fill
from the sequence timing plan, and selects the configuration with the largest
absolute edema/normal-myocardium mean-signal difference. Fat suppression is
reported as the reconstructed fat-to-normal signal ratio.

For the CNR evaluation, independent Gaussian noise is added to the real and
imaginary components of each complex reconstructed image before calculating
magnitude. The default component standard deviation is 0.05 a.u. with seed 42;
this is an adjustable simulation assumption, not measured scanner noise. CNR
uses the noisy edema and normal ROI mean magnitudes divided by that component
standard deviation. The seed is fixed so repeated runs are reproducible.

All TEprep values use the same 44-line bSSFP readout (22 lines before
k-space center). The default 64-line readout makes TI_fill negative at
TEprep=70 ms, so the existing feasible 44-line setting is used consistently
across the grid.

Summary CSV, optimized configuration JSON, per-grid prepared/readout/noise NPZ
files, and the comparison plot are written under `results/data` and
`results/figures`.
