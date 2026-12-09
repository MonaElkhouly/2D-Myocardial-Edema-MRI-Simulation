# Phase 2 — Cardiac MRI Digital Phantom

## 1. Purpose

This folder contains the Phase 2 phantom builder for the project:

**Simulation-Based Optimization of Cardiac MRI Pulse Sequences for Myocardial Edema Detection Using CMRsim**

The notebook creates a simplified 2D short-axis cardiac phantom, assigns tissue relaxation parameters, visualizes the maps, validates the geometry, and exports particle-wise arrays for the Phase 3 CMRsim work.

This is a synthetic digital phantom, not a segmentation of a real patient's MRI.

## 2. Phantom anatomy and regions

| Label | Region | Medical meaning | Included in particle export? |
|---:|---|---|---|
| 0 | Background | Outside the explicitly modeled structures; treated as zero signal | No |
| 1 | LV cavity | Left-ventricular blood pool | Yes |
| 2 | Normal myocardium | Healthy heart muscle | Yes |
| 3 | Edema | Localized edematous region within the myocardial wall | Yes |
| 4 | Epicardial fat | Fat region outside the myocardium | Yes |

The LV cavity is the blood-filled chamber enclosed by the myocardial wall. The edema is represented as a wedge-shaped sector in the outer portion of the myocardial ring. Its inner radial threshold is `1.15` relative to the LV cavity ellipse (`1.0` is the LV cavity boundary), leaving a rim of normal myocardium between the blood pool and edema. The edema and normal myocardium are adjacent, mutually exclusive labels; they do not overlap. Epicardial fat is modeled as a partial crescent outside the myocardium.

The background is intentionally a zero-signal region. It is not being interpreted as a homogeneous lung or mediastinal tissue compartment. Its map values are zero and it is excluded from the particle list.

## 3. Tissue parameters

All T1 and T2 values are in milliseconds.

| Region | T1 (ms) | T2 (ms) | Status / source interpretation |
|---|---:|---:|---|
| LV blood pool | 2076 | 121 | Literature-based 3T starting values from two different studies; not a matched pair |
| Normal myocardium | 1139 | 52 | 3T physical phantom values used in the project |
| Edema | 1434 | 75 | 3T physical phantom values used in the project |
| Epicardial fat | 449 | 53 | Provisional values from the project proposal; source and field strength still require verification |
| Background | 0 | 0 | Zero-signal region, not physical relaxation measurements |

### LV blood-pool references

- **T1:** A 3T study of nine healthy volunteers reported mean pre-contrast blood T1 of **2076 ± 125 ms**. This is a small cohort and should be treated as a starting reference rather than a universal value.
  - Source: *Myocardial and blood T1 quantification in normal volunteers at 3T*.
  - https://pmc.ncbi.nlm.nih.gov/articles/PMC3106825/

- **T2:** A recent 3T blood-pool T2 study reported LV blood-pool T2 of **121 ± 22 ms**.
  - Source: *Field strength dependence, physiologic correlates, and prognostic significance of ventricular blood pool T2 mapping on cardiovascular magnetic resonance imaging*.
  - https://www.journalofcmr.com/article/S1097-6647%2826%2900078-5/fulltext

**Caution:** The LV T1 and T2 numbers come from separate studies, with different acquisition methods and cohorts. They are not guaranteed to form a protocol-matched blood parameter pair. Confirm their suitability against the intended sequence and field strength.

### M0 convention

M0 is set to **1.0 for all modeled tissues** as a normalized simplifying assumption. It is not a measured proton-density value or a physical calibration. The Phase 3 teammate should verify how the installed CMRsim version uses M0 during ADC signal accumulation before interpreting signal amplitudes quantitatively.

## 4. Geometry assumptions

- Grid: 256 × 256 pixels.
- LV cavity: inner ellipse.
- Myocardium: ring between inner and outer ellipses.
- Edema: angular wedge constrained to the outer portion of the myocardial wall; normalized inner radial threshold = 1.15, leaving an inner rim of normal myocardium.
- Fat: partial crescent outside the outer myocardial boundary.
- FOV: currently configured as **200 × 200 mm** as an editable synthetic starting assumption.
- The normalized ellipse dimensions, edema radial threshold (1.15), and sector angles are synthetic design choices, not patient measurements. The radial threshold is measured using the normalized elliptical radius of the LV cavity: 1.0 is its boundary, and 1.15 starts the edema farther outward within the myocardial wall.

The 200 mm FOV is used to convert normalized coordinates into metres for CMRsim. The team should confirm or replace it before interpreting the coordinates as anatomically calibrated.

## 5. How to run

1. Open `Phase_2_Cardiac_MRI_Digital_Phantom_Updated.ipynb`.
2. Ensure NumPy and Matplotlib are installed.
3. Run all cells from top to bottom.
4. Review the geometry, especially the normal-myocardium rim between the LV cavity and edema, as well as the label map and T1/T2/M0 maps.
5. Check the printed validation results.
6. Find the exported files in `phase2_phantom_outputs/`.

Example installation:

```bash
pip install numpy matplotlib notebook
```

## 6. Output files

### `cardiac_2d_phantom.npz`

Contains:
- `X_normalized`, `Y_normalized`: normalized coordinate grids.
- `X_m`, `Y_m`: physical coordinates in metres.
- `tissue_labels`: integer tissue-label map.
- `T1_map_ms`, `T2_map_ms`, `M0_map`: parameter maps.
- Region masks for LV cavity, myocardium, normal myocardium, edema, epicardial fat, and background.
- `FOV_X_MM`, `FOV_Y_MM`: configured field of view.

### Individual map files

- `tissue_labels.npy`
- `T1_map_ms.npy`
- `T2_map_ms.npy`
- `M0_map.npy`

### `cmrsim_particle_inputs.npz`

This is the main Phase 3 handoff file.

| Array key | Shape | Data type | Unit / meaning |
|---|---|---|---|
| `initial_position` | `(N, 3)` | `float32` | Particle positions in metres; z = 0 |
| `magnetization` | `(N, 3)` | `complex64` | Initial state `[M_plus, M_minus, Mz] = [0, 0, 1]` |
| `T1` | `(N,)` | `float32` | T1 in ms |
| `T2` | `(N,)` | `float32` | T2 in ms |
| `M0` | `(N,)` | `float32` | Normalized equilibrium magnetization |
| `tissue_labels` | `(N,)` | `uint8` | Label corresponding to each particle |

Each non-background pixel becomes one particle. Background pixels are excluded. The particle order is consistent across all exported arrays.

The key names and shapes follow the inspected CMRsim 0.31 `GeneralBlochOperator.__call__` interface documented by the Phase 3 teammate. The Phase 3 owner should load the file and verify compatibility in their own environment before full sequence integration.

## 7. Important limitations and handoff checks

Before using the phantom for quantitative sequence optimization, the team should:

1. Confirm the 200 × 200 mm FOV, physical geometry, and edema inner radial threshold (currently 1.15).
2. Verify the epicardial-fat T1/T2 source and field strength.
3. Confirm blood-pool T1/T2 values are appropriate for the intended sequence and acquisition method.
4. Decide whether tissue-specific M0/proton-density values are required.
5. Verify CMRsim's handling of M0 during ADC sampling.
6. Confirm that the chosen CMRsim trajectory setup accepts the 2D phantom embedded in the z = 0 plane.
7. Run a multi-particle relaxation test before integrating T2STIR and bSSFP.

This notebook does **not** yet model cardiac motion, blood flow, partial-volume effects, susceptibility, coil sensitivity, noise, T2STIR preparation, inversion recovery, bSSFP readout, or ADC signal formation.

## 8. Suggested next step

The Phase 3 teammate should load `cmrsim_particle_inputs.npz`, run a small multi-particle test, and verify that particles with the different tissue labels show the expected T1/T2 behavior. After that, the team can integrate the phantom with the actual sequence implementation.
