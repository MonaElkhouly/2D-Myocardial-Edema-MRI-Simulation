# Simulation-Based Optimization of Cardiac MRI Pulse Sequences for Myocardial Edema Detection

This research project builds an end-to-end simulation workflow for studying
how MRI preparation and readout choices affect the visibility of myocardial
edema in a controlled, synthetic cardiac phantom. It uses CMRsim to simulate
magnetization evolution and signal acquisition, then compares T2STIR and T2p
preparation with a single-shot bSSFP readout.

The project is intended for **method development and hypothesis generation**.
Its phantom and simulated images are not patient data, scanner measurements,
or clinically validated predictions.

## Research questions

- How do preparation duration, inversion/fill timing, LFA catalysis, and bSSFP
  readout settings affect simulated edema-to-normal-myocardium contrast?
- How do T2STIR and T2p compare under their respective timing conventions?
- How sensitive are the simulated results to B1 scaling, off-resonance, tissue
  relaxation assumptions, and the noise model?

## Research workflow

The repository is organized as a connected workflow. Some phases are
implemented as notebooks or validation scripts rather than a single command.

| Stage | Work performed | Main location |
| --- | --- | --- |
| **Phase 2: digital phantom** | Build a 2D short-axis phantom with LV blood, normal myocardium, localized edema, epicardial fat, and background; export spatial maps and particle inputs. | [`src/phantom/`](src/phantom/) |
| **Phase 3: simulator integration and validation** | Inspect CMRsim interfaces and validate basic relaxation, RF rotation, gradient phase, and phantom integration behavior. | [`src/simulation/`](src/simulation/) |
| **Phase 4: preparation** | Construct and simulate mBIR-4 T2STIR and T2p preparations, optional spoiler gradients, and post-preparation timing. | [`src/T2STIR/`](src/T2STIR/) |
| **Phase 5: bSSFP readout** | Apply LFA catalysis, acquire single-shot k-space, reconstruct images, and compare readout settings. | [`src/bSSFP/`](src/bSSFP/) |
| **Phase 6: full sequence** | Connect the phantom, preparation, readout, reconstruction, tissue metrics, optional noise, and output saving. | [`src/full_sequence_pipeline.py`](src/full_sequence_pipeline.py) |
| **Phase 7: experiments** | Run focused TEprep/mode, TI/flip-angle, LFA ablation, and sensitivity/robustness experiments. | [`src/optimization/`](src/optimization/) |

### Phantom and tissue assumptions

The phantom is a synthetic 256 x 256 grid with a 200 x 200 mm configured FOV.
It is a geometric test object, not a patient segmentation. Blood, normal
myocardium, edema, and fat have tissue labels and T1/T2 values; the background
is a zero-signal region and is excluded from the particle list. M0 is normalized
to 1 for all modeled tissues.

The tissue parameters do not all come from one matched experiment: the
phantom documentation describes the sources and flags provisional values,
especially for fat. Review
[`src/phantom/README_Phase_2_Cardiac_Phantom.md`](src/phantom/README_Phase_2_Cardiac_Phantom.md)
before interpreting values quantitatively.

## Getting started

### Requirements

The pinned dependencies are in [`requirements.txt`](requirements.txt). The
repository has been developed with Python 3.11, CMRsim 0.31, TensorFlow 2.15.1,
NumPy 1.26.4, and Matplotlib 3.8.4.

Create an environment in PowerShell:

```powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

CMRsim and TensorFlow can be sensitive to Python and platform versions. For
simulator setup, API inspection, units, and validation notes, see
[`src/simulation/README.md`](src/simulation/README.md).

### End-to-end run

First generate the phantom outputs by running all cells in
[`src/phantom/Phase_2_Cardiac_MRI_Digital_Phantom_Updated.ipynb`](src/phantom/Phase_2_Cardiac_MRI_Digital_Phantom_Updated.ipynb).
Then run the default T2STIR-to-bSSFP pipeline:

```powershell
.\.venv311\Scripts\python.exe .\src\full_sequence_pipeline.py
```

To select T2p instead:

```powershell
.\.venv311\Scripts\python.exe -c "from src.full_sequence_pipeline import FullSequenceConfig, run_full_sequence; run_full_sequence(FullSequenceConfig(preparation_mode='T2p'))"
```

The reusable `FullSequenceConfig` API also accepts bSSFP settings and other
simulation inputs. T2STIR derives `TI_fat` and `TI_fill` from its preparation
and readout timing; T2p does not use the T2STIR fat-nulling fill delay. By
default, pipeline outputs are written under `src/phase6_outputs/`. Additional
configuration examples and timing details are in
[`src/bSSFP/README.md`](src/bSSFP/README.md).

### Run the preparation and readout stages separately

After generating the phantom, the preparation script creates T2STIR and T2p
prepared states:

```powershell
.\.venv311\Scripts\python.exe .\src\T2STIR\run_phantom_t2stir.py
```

The Phase 5 runner then reads those states and saves bSSFP comparisons:

```powershell
.\.venv311\Scripts\python.exe -m src.bSSFP.run_t2stir_bssfp
```

See the linked phase-specific READMEs for outputs and settings.

## Phase 7 experiments

Run the four focused experiments sequentially:

```powershell
.\.venv311\Scripts\python.exe -m src.optimization.run_experiments
```

| Experiment | Question |
| --- | --- |
| **A - TEprep and preparation mode** | How do T2STIR and T2p signal difference, contrast ratio, and CNR vary with TEprep and selected readout resolutions? |
| **B - TI and flip angle** | How do target k-space-center TI and bSSFP flip angle affect tissue signals and contrast? |
| **C - LFA ablation** | What changes when the LFA catalysis train is removed? |
| **D - sensitivity and tissue robustness** | How do TI offsets, B1 scaling, off-resonance, and tissue-relaxation variations affect results? |

These are modular, targeted experiments, not a full Cartesian search of every
parameter combination. Compatible prepared states and baseline readouts are
reused. The experiment runner, parameter choices, noise method, and outputs
are described in [`src/optimization/README.md`](src/optimization/README.md).

## Selected research figures

### Sequence comparison and parameter sweeps

The TEprep figure compares T2STIR and T2p results at the evaluated readout
settings. Its panels show edema-normal signal difference, contrast ratio, and
noise-based CNR.

![TEprep sweep comparing T2STIR-bSSFP and T2p-bSSFP](results/figures/grid_search.png)

This image plate compares a baseline T2p case with nominal and tuned
T2STIR-bSSFP cases. Read it together with the recorded settings: the modes
have different preparation behavior and do not necessarily share the same
post-preparation delay.

![Baseline T2p and nominal/tuned T2STIR comparison](results/figures/final_optimized_comparison.png)

### Parameter effects and robustness

![Target TI and bSSFP flip-angle sweeps](results/figures/parameter_tuning.png)

![LFA catalysis ablation at two pulse counts](results/figures/lfa_ablation.png)

![TI, B1/B0, and tissue-relaxation sensitivity](results/figures/sensitivity_and_robustness.png)

### Sequence timing and acquisition

![Optimized T2STIR preparation, acquired k-space, and sequence timing](results/figures/optimized_sequence.png)

Experiment summaries and per-run simulation data are saved under
[`results/data/`](results/data/); figures are under
[`results/figures/`](results/figures/). The saved optimized configuration is
[`results/data/optimized_configuration.json`](results/data/optimized_configuration.json).

## Metrics and interpretation

- **Edema-normal signal difference** is the absolute difference between the
  mean edema and normal-myocardium signals.
- **Contrast ratio** is a tissue mean signal divided by the normal-myocardium
  mean. It is not a noise-normalized metric.
- **CNR** is simulated and depends on the noise generation and estimation
  choices. Phase 7 records the noise settings and estimates noise from
  background magnitude pixels (with the documented fallback when insufficient
  background samples are available). It should not be read as measured
  scanner CNR.
- **Timing matters in mode comparisons.** T2STIR uses calculated `TI_fill`;
  the standard T2p baseline has no T2STIR fill delay. A comparison should
  report actual center-sample timing as well as tissue metrics.
- **Resolution matters.** Changing the readout matrix changes sampling and
  tissue-to-pixel mapping. Interpret comparisons with FOV, matrix size, and
  ROI definitions.

## Limitations and research cautions

- This is a simplified, static 2D phantom with synthetic geometry and selected
  tissue properties. It does not represent patient anatomy or variability.
- The project uses normalized M0 and does not model coil sensitivity, cardiac
  motion, blood flow, or all spatially varying B0/B1 and scanner effects.
- The noise model is synthetic; absolute signal and CNR depend on its
  assumptions and on the chosen ROI and random seed.
- Some tissue-property provenance remains provisional or combines values from
  different sources. The phantom documentation identifies these assumptions.
- The bSSFP LFA schedule and timing conventions are implementation choices
  that should be checked against the intended protocol before claiming exact
  reproduction of a published sequence.

## Validation and tests

The repository contains single-spin and phantom integration checks under
[`src/simulation/`](src/simulation/), pulse/preparation checks under
[`src/T2STIR/tests/`](src/T2STIR/tests/), and readout, pipeline, and noise
tests under the relevant `tests/` directories. These tests validate selected
numerical behavior; passing them does not constitute clinical validation.

## Scientific basis and references

The T2STIR timing and signal model follows equations attributed in the source
to Zhu et al.:

- [Journal of Cardiovascular Magnetic Resonance article (DOI: 10.1186/s12968-019-0583-y)](https://doi.org/10.1186/s12968-019-0583-y)

Tissue-property sources, parameter caveats, and further references are listed
in [`src/phantom/README_Phase_2_Cardiac_Phantom.md`](src/phantom/README_Phase_2_Cardiac_Phantom.md).

## Repository map

```text
src/
  phantom/       Phase 2 phantom notebook and exported input documentation
  simulation/    CMRsim inspection and numerical validation
  T2STIR/        Preparation waveforms, timing, runner, and tests
  bSSFP/         Readout, reconstruction, comparisons, and documentation
  optimization/  Phase 7 experiments, noise model, metrics, and tests
  full_sequence_pipeline.py
results/
  data/          Experiment CSV/JSON summaries and saved simulation data
  figures/       Experiment plots embedded above
```
