
import numpy as np
import tensorflow as tf
import cmrsim

# --------------------------------------------------
# 1. Parameters
# --------------------------------------------------

GAMMA = 267.522       # rad / (mT * ms)
Gx = 1.0              # mT/m
x_position = 0.01     # m

DURATION = 1.0        # ms
T1_VALUE = 1139.0     # ms
T2_VALUE = 52.0       # ms
M0_VALUE = 1.0

# --------------------------------------------------
# 2. Time grid and gradient waveform
# --------------------------------------------------

time_grid = tf.constant([0.0, DURATION], dtype=tf.float32)

# Constant x-gradient at both time samples.
gradient_waveforms = tf.constant(
    [[[Gx, 0.0, 0.0],
      [Gx, 0.0, 0.0]]],
    dtype=tf.float32
)

# --------------------------------------------------
# 3. Create Bloch operator
# --------------------------------------------------

operator = cmrsim.bloch.GeneralBlochOperator(
    name="gradient_phase_test",
    gamma=GAMMA,
    time_grid=time_grid,
    gradient_waveforms=gradient_waveforms
)

# --------------------------------------------------
# 4. One stationary spin
# --------------------------------------------------

position = tf.constant(
    [[x_position, 0.0, 0.0]],
    dtype=tf.float32
)

T1 = tf.constant([T1_VALUE], dtype=tf.float32)
T2 = tf.constant([T2_VALUE], dtype=tf.float32)
M0 = tf.constant([M0_VALUE], dtype=tf.float32)

# Initial magnetization along +x:
# Mplus = 1, Mminus = 1, Mz = 0.
initial_magnetization = tf.constant(
    [[[1.0 + 0.0j, 1.0 + 0.0j, 0.0 + 0.0j]]],
    dtype=tf.complex64
)

# --------------------------------------------------
# 5. Run simulation
# --------------------------------------------------

result = operator(
    initial_position=position,
    magnetization=initial_magnetization,
    T1=T1,
    T2=T2,
    M0=M0
)

final_magnetization = result[0].numpy().reshape(-1, 3)[0]

Mplus = final_magnetization[0]
Mminus = final_magnetization[1]
Mz = final_magnetization[2].real

# --------------------------------------------------
# 6. Analytical expectation
# --------------------------------------------------

expected_phase = GAMMA * Gx * x_position * DURATION

# Include T2 decay during the gradient interval.
transverse_amplitude = np.exp(-DURATION / T2_VALUE)

expected_Mplus = (
    transverse_amplitude
    * np.exp(1j * expected_phase)
)

expected_Mminus = np.conj(expected_Mplus)

# Longitudinal recovery from initial Mz = 0.
expected_Mz = 1.0 - np.exp(-DURATION / T1_VALUE)

# Recover phase from simulated transverse magnetization.
simulated_phase = np.angle(Mplus)

# --------------------------------------------------
# 7. Print results
# --------------------------------------------------

print("========== GRADIENT PHASE ==========")
print(f"Expected phase:  {expected_phase:.8f} rad")
print(f"Simulated phase: {simulated_phase:.8f} rad")

print("\n========== MAGNETIZATION ==========")
print(f"Simulated Mplus:  {Mplus}")
print(f"Expected Mplus:   {expected_Mplus}")

print(f"Simulated Mminus: {Mminus}")
print(f"Expected Mminus:  {expected_Mminus}")

print(f"\nSimulated Mz: {Mz:.8f}")
print(f"Expected Mz:  {expected_Mz:.8f}")

# --------------------------------------------------
# 8. Validation
# --------------------------------------------------

phase_pass = np.isclose(
    simulated_phase,
    expected_phase,
    atol=1e-5
)

mplus_pass = np.allclose(
    Mplus,
    expected_Mplus,
    atol=1e-5
)

mminus_pass = np.allclose(
    Mminus,
    expected_Mminus,
    atol=1e-5
)

mz_pass = np.isclose(
    Mz,
    expected_Mz,
    atol=1e-5
)

print("\n========== VALIDATION ==========")
print("Gradient phase:", "PASS" if phase_pass else "FAIL")
print("Mplus:", "PASS" if mplus_pass else "FAIL")
print("Mminus:", "PASS" if mminus_pass else "FAIL")
print("Mz:", "PASS" if mz_pass else "FAIL")

overall_pass = all([
    phase_pass,
    mplus_pass,
    mminus_pass,
    mz_pass
])

print("\nOverall gradient test:", "PASS" if overall_pass else "FAIL")
