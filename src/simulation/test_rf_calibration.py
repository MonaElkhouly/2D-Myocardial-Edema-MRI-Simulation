
import numpy as np
import tensorflow as tf
import cmrsim

# --------------------------------------------------
# 1. Parameters
# --------------------------------------------------

GAMMA = 267.522       # rad / (mT * ms)
T1_VALUE = 1139.0    # ms
T2_VALUE = 52.0      # ms
M0_VALUE = 1.0

PULSE_DURATION = 1.0  # ms
TARGET_FLIP = np.pi / 2

# Numerical RF amplitude used in the implementation.
# This corresponds to 0.005880 mT if the RF input
# is interpreted numerically in mT.
B1_NUMERIC = TARGET_FLIP / (GAMMA * PULSE_DURATION)

print(f"RF numeric amplitude: {B1_NUMERIC:.8f}")
print(f"Equivalent physical amplitude: {B1_NUMERIC * 1000:.4f} uT")

# --------------------------------------------------
# 2. Time and waveforms
# --------------------------------------------------

time_grid = tf.constant([0.0, PULSE_DURATION], dtype=tf.float32)

# One repetition, two time samples.
rf_waveforms = tf.constant(
    [[B1_NUMERIC + 0.0j, B1_NUMERIC + 0.0j]],
    dtype=tf.complex64
)

# Zero gradient: no gradient-induced phase.
gradient_waveforms = tf.zeros(
    (1, 2, 3),
    dtype=tf.float32
)

# --------------------------------------------------
# 3. Create Bloch operator
# --------------------------------------------------

operator = cmrsim.bloch.GeneralBlochOperator(
    name="rf_calibration",
    gamma=GAMMA,
    time_grid=time_grid,
    gradient_waveforms=gradient_waveforms,
    rf_waveforms=rf_waveforms
)

# --------------------------------------------------
# 4. One spin at the origin
# --------------------------------------------------

position = tf.zeros((1, 3), dtype=tf.float32)

T1 = tf.constant([T1_VALUE], dtype=tf.float32)
T2 = tf.constant([T2_VALUE], dtype=tf.float32)
M0 = tf.constant([M0_VALUE], dtype=tf.float32)

# Initial magnetization along +z:
# [Mx + iMy, Mx - iMy, Mz]
initial_magnetization = tf.constant(
    [[[0.0 + 0.0j, 0.0 + 0.0j, 1.0 + 0.0j]]],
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

Mx = final_magnetization[0].real
My = final_magnetization[0].imag
Mz = final_magnetization[2].real

# --------------------------------------------------
# 6. Analytical expectation
# --------------------------------------------------

# RF rotates +z to +x.
# Relaxation is applied over the 1 ms pulse interval.
expected_Mx = np.exp(-PULSE_DURATION / T2_VALUE)
expected_My = 0.0
expected_Mz = 1.0 - np.exp(-PULSE_DURATION / T1_VALUE)

print("\n========== RF CALIBRATION ==========")
print(f"Simulated Mx: {Mx:.8f}")
print(f"Simulated My: {My:.8f}")
print(f"Simulated Mz: {Mz:.8f}")

print("\n========== EXPECTED ==========")
print(f"Expected Mx: {expected_Mx:.8f}")
print(f"Expected My: {expected_My:.8f}")
print(f"Expected Mz: {expected_Mz:.8f}")

print("\n========== ERRORS ==========")
print(f"Mx error: {abs(Mx - expected_Mx):.8e}")
print(f"My error: {abs(My - expected_My):.8e}")
print(f"Mz error: {abs(Mz - expected_Mz):.8e}")

passed = (
    np.isclose(Mx, expected_Mx, atol=1e-5)
    and np.isclose(My, expected_My, atol=1e-5)
    and np.isclose(Mz, expected_Mz, atol=1e-5)
)

print("\nRF calibration:", "PASS" if passed else "FAIL")
