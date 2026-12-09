# CMRsim Setup, Source Inspection and Validation

## 1. Environment Setup

### Local Setup (Windows)

Verified environment:

- Python 3.10.11
- CMRsim 0.31
- TensorFlow 2.15.1
- NumPy 1.26.4

Create and activate a virtual environment:

```powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Verify the installation:

```powershell
python -c "import cmrsim, tensorflow as tf, numpy as np; print('CMRsim:', cmrsim.__version__); print('TensorFlow:', tf.__version__); print('NumPy:', np.__version__)"
```

Run the Phase 2 phantom integration test from the repository root:

```powershell
python .\src\simulation\test_phantom_integration.py
```

### Google Colab Setup (GPU)

Colab's default Python version may not be compatible with CMRsim 0.31. Create a Python 3.11 environment:

```python
!pip install -q uv
!uv python install 3.11
!uv venv --python 3.11 /content/cmrsim-env
!uv pip install --python /content/cmrsim-env/bin/python "cmrsim[cuda]==0.31"
```

Set the Matplotlib backend:

```python
%env MPLBACKEND=Agg
```

Run scripts using:

```python
!/content/cmrsim-env/bin/python path/to/script.py
```

GPU availability can be checked using:

```python
import tensorflow as tf

print(tf.config.list_physical_devices('GPU'))
```

The Colab environment was tested with a Tesla T4 GPU. GPU acceleration is optional for small single-spin validation tests.

---

## 2. Inspected CMRsim Components

The following components from the installed CMRsim package were inspected:

- `GeneralBlochOperator`
- `BaseBlochOperator`
- `StaticParticlesTrajectory`

### GeneralBlochOperator

Constructor:

```python
GeneralBlochOperator(
    name,
    gamma,
    time_grid,
    gradient_waveforms=None,
    higher_order_gradient_waveforms=None,
    rf_waveforms=None,
    adc_events=None,
    submodules=(),
    device=None
)
```

The main simulation inputs are:

| Parameter | Description |
|---|---|
| `gamma` | Gyromagnetic ratio |
| `time_grid` | Simulation time points |
| `gradient_waveforms` | Gradient waveforms |
| `rf_waveforms` | RF waveforms |
| `adc_events` | Acquisition events |

The `__call__` method accepts:

```python
operator(
    initial_position,
    magnetization,
    T1,
    T2,
    M0
)
```

Input shapes:

| Input | Shape | Data type |
|---|---|---|
| `initial_position` | `(N, 3)` | `float32` |
| `magnetization` | `(1, N, 3)` or `(N, 3)` | `complex64` |
| `T1` | `(N,)` | `float32` |
| `T2` | `(N,)` | `float32` |
| `M0` | `(N,)` | `float32` |

Here, `N` is the number of simulated particles.

### Magnetization Representation

CMRsim represents magnetization using:

```python
[M_plus, M_minus, Mz]
```

where:

$$
M_+ = M_x + iM_y
$$

$$
M_- = M_x - iM_y
$$

The magnetization tensor therefore contains three components per particle.

---

## 3. Operations Implemented by the Simulator

The inspected Bloch operator performs the following operations:

1. Updates particle positions using the trajectory module.
2. Applies RF excitation when an RF waveform is provided.
3. Calculates phase changes caused by gradient waveforms.
4. Applies phase increments to transverse magnetization.
5. Applies T1 and T2 relaxation.
6. Samples magnetization when ADC events are provided.

### 3.1 RF Excitation

The simulator calculates the flip-angle increment using adjacent RF waveform samples:

$$
\Delta\alpha =
\gamma\Delta t
\frac{B_1(t)+B_1(t+\Delta t)}{2}
$$

The resulting flip angle is applied as a hard-pulse rotation around the y-axis for a positive real RF amplitude.

For initial magnetization:

$$
\mathbf{M}(0) = (0,0,1)
$$

a 90-degree rotation produces:

$$
\mathbf{M} = (1,0,0)
$$

### 3.2 Gradient-Induced Phase

The simulator calculates the phase increment caused by gradients using:

$$
\Delta\phi =
\gamma\Delta t
\frac{
\mathbf{G}(t)\cdot\mathbf{r}(t)
+
\mathbf{G}(t+\Delta t)\cdot\mathbf{r}(t+\Delta t)
}{2}
$$

where:

- $\gamma$: Gyromagnetic ratio
- $\mathbf{G}$: Gradient vector
- $\mathbf{r}$: Particle position
- $\Delta t$: Time interval

This is a trapezoidal approximation of the gradient-induced phase integral.

### 3.3 Phase Increment

The transverse magnetization is rotated by the accumulated phase:

$$
M_+(t+\Delta t)=M_+(t)e^{i\Delta\phi}
$$

$$
M_-(t+\Delta t)=M_-(t)e^{-i\Delta\phi}
$$

The longitudinal component remains unchanged during phase rotation.

### 3.4 T1 and T2 Relaxation

The relaxation implementation calculates:

$$
E_1=e^{-\Delta t/T_1}
$$

$$
E_2=e^{-\Delta t/T_2}
$$

**Transverse relaxation:**

$$
M_{xy}(t+\Delta t)
=
M_{xy}(t)e^{-\Delta t/T_2}
$$

**Longitudinal recovery:**

$$
M_z(t+\Delta t)
=
M_z(t)e^{-\Delta t/T_1}
+
\left(1-e^{-\Delta t/T_1}\right)
$$

The inspected implementation uses an equilibrium longitudinal magnetization of 1. The `M0` argument is not used directly in this relaxation calculation.

### 3.5 ADC Sampling

When ADC events are supplied, the operator samples the magnetization and accumulates the acquired signal.

The role of `M0` in ADC sampling should be considered separately from its role in relaxation.

---

## 4. Constants and Units

| Quantity | Meaning | Unit / convention |
|---|---|---|
| T1 | Longitudinal relaxation time | ms |
| T2 | Transverse relaxation time | ms |
| Position | Particle coordinates | m |
| Gradient waveform | Magnetic field gradient | mT/m (documented) |
| RF waveform | RF magnetic field | µT (documented) |
| Time grid | Simulation time points | ms (used in tests) |
| Gyromagnetic ratio | $\gamma$ | rad/(mT·ms) used in tests |
| Magnetization | Three-component representation | `complex64` |
| M0 | Equilibrium magnetization input | `float32` |

### Proton Gyromagnetic Ratio

The reference value used in the RF and gradient tests was:

$$
\gamma=267.522\ \frac{\mathrm{rad}}{\mathrm{mT}\cdot\mathrm{ms}}
$$

This corresponds to the proton gyromagnetic ratio.

### Unit Convention Caveat

The constructor documentation describes gamma as rad/ms/m, while gradient waveforms are documented in mT/m. The RF waveform documentation specifies `complex64` but does not explicitly state its unit in the constructor.

The numerical RF and gradient tests passed using the value above and the numerical waveform amplitudes supplied in the test scripts.

However, the implementation directly multiplies gamma, time intervals, and waveform values. No explicit conversion between µT and mT is performed in the inspected RF calculation.

Therefore, the physical interpretation of RF waveform amplitudes must be checked carefully before using them in a sequence. A passing numerical calibration test confirms the implementation's numerical behavior under the tested convention, not by itself the physical unit conversion.

---

## 5. Validation Tests

Four single-spin tests were performed using the installed CMRsim package.

All tests passed against their analytical expectations.

### 5.1 T1 Relaxation Test

**File:** `test_relaxation.py`

Initial condition:

$$
M_z(0)=0
$$

Parameters:

- T1 = 1139 ms
- Duration = 100 ms
- M0 = 1

Analytical equation:

$$
M_z(t)=1-e^{-t/T_1}
$$

Expected result:

$$
M_z(100)=1-e^{-100/1139}
$$

**Result: PASS**

The simulated longitudinal recovery agreed with the analytical value within the test tolerance.

### 5.2 T2 Relaxation Test

**File:** `test_relaxation.py`

Initial condition:

$$
M_{xy}(0)=1
$$

Parameters:

- T2 = 52 ms
- Duration = 100 ms

Analytical equation:

$$
M_{xy}(t)=M_{xy}(0)e^{-t/T_2}
$$

Expected result:

$$
|M_{xy}(100)|=e^{-100/52}
$$

**Result: PASS**

The simulated transverse decay agreed with the analytical value within the test tolerance.

### 5.3 RF Calibration Test

**File:** `test_rf_calibration.py`

Initial condition:

$$
\mathbf{M}(0)=(0,0,1)
$$

Parameters:

- Target flip angle = 90 degrees
- Pulse duration = 1 ms
- T1 = 1139 ms
- T2 = 52 ms
- $\gamma=267.522\ \mathrm{rad/(mT\cdot ms)}$

The test applied a rectangular RF waveform and compared the final magnetization with the expected 90-degree rotation, including relaxation during the pulse.

Expected values:

$$
M_x=e^{-1/52}
$$

$$
M_y=0
$$

$$
M_z=1-e^{-1/1139}
$$

Approximate expected results:

- Mx = 0.980965
- My = 0
- Mz = 0.000877

**Result: PASS**

The simulated magnetization agreed with the analytical expectation within the test tolerance.

### 5.4 Gradient-Induced Phase Test

**File:** `test_gradient_phase.py`

Initial condition:

$$
M_+(0)=1
$$

Parameters:

- $G_x=1\ \mathrm{mT/m}$
- $x=0.01\ \mathrm{m}$
- Duration = 1 ms
- T1 = 1139 ms
- T2 = 52 ms
- $\gamma=267.522\ \mathrm{rad/(mT\cdot ms)}$

Analytical phase:

$$
\Delta\phi=\gamma G_x x\Delta t
$$

Expected phase:

$$
\Delta\phi=267.522\times1\times0.01\times1
$$

$$
\Delta\phi=2.67522\ \mathrm{rad}
$$

Expected transverse magnetization:

$$
M_+=e^{-1/52}e^{i(2.67522)}
$$

Expected longitudinal magnetization:

$$
M_z=1-e^{-1/1139}
$$

**Result: PASS**

The simulated phase and magnetization components agreed with the analytical expectations within the test tolerance.

---

## 6. Validation Summary

| Test | Purpose | Result |
|---|---|---|
| T1 relaxation | Verify longitudinal recovery | PASS |
| T2 relaxation | Verify transverse decay | PASS |
| RF calibration | Verify 90-degree RF rotation | PASS |
| Gradient phase | Verify gradient-induced phase | PASS |

All four tests passed.

The tests validate the basic numerical operations of the installed CMRsim Bloch operator for the tested single-spin conditions.

They do not yet validate multi-particle simulations, ADC signal accumulation, or complete pulse sequences.

### Remaining Considerations

- Resolve the physical RF waveform unit convention.
- Inspect the exact role of `M0` in ADC signal sampling.
- Extend validation to multiple particles and spatially varying gradients.
- Verify signal acquisition and ADC accumulation before relying on simulated image data.
