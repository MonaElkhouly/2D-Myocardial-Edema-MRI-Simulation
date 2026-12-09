
import numpy as np
import tensorflow as tf

from cmrsim.bloch import GeneralBlochOperator


# --------------------------------------------------
# 1. Physical and tissue parameters
# --------------------------------------------------

gamma = 267.522  # rad / (ms * mT)

T1 = 1139.0  # ms
T2 = 52.0    # ms
M0 = 1.0     # normalized equilibrium magnetization

pulse_duration = 1.0  # ms
flip_angle = np.pi / 2  # 90 degrees

# RF amplitude in mT
B1 = flip_angle / (gamma * pulse_duration)


# --------------------------------------------------
# 2. Define a single-spin experiment
# --------------------------------------------------

time_grid = tf.constant([0.0, pulse_duration], dtype=tf.float32)

# Constant RF amplitude over the 1 ms interval
rf_waveforms = tf.constant(
    [[B1, B1]],
    dtype=tf.complex64
)

# One particle at the origin
initial_position = tf.constant(
    [[0.0, 0.0, 0.0]],
    dtype=tf.float32
)

# Magnetization representation:
# [Mx + iMy, Mx - iMy, Mz]
magnetization = tf.constant(
    [[0.0 + 0.0j, 0.0 + 0.0j, 1.0 + 0.0j]],
    dtype=tf.complex64
)

T1_tensor = tf.constant([T1], dtype=tf.float32)
T2_tensor = tf.constant([T2], dtype=tf.float32)
M0_tensor = tf.constant([M0], dtype=tf.float32)


# --------------------------------------------------
# 3. Construct and run CMRsim
# --------------------------------------------------

bloch = GeneralBlochOperator(
    name="single_spin_90_degree_test",
    gamma=gamma,
    time_grid=time_grid,
    rf_waveforms=rf_waveforms,
    device="CPU:0"
)

final_magnetization, final_position = bloch(
    initial_position=initial_position,
    magnetization=magnetization,
    T1=T1_tensor,
    T2=T2_tensor,
    M0=M0_tensor
)


# --------------------------------------------------
# 4. Analytical reference
# --------------------------------------------------

# CMRsim applies the RF rotation first, then relaxation.
expected_mx = np.exp(-pulse_duration / T2)
expected_my = 0.0
expected_mz = 1.0 - np.exp(-pulse_duration / T1)


# --------------------------------------------------
# 5. Display and compare
# --------------------------------------------------

result = final_magnetization.numpy()[0]

simulated_mx = result[0].real
simulated_my = result[0].imag
simulated_mz = result[2].real

print("\n--- Single-spin 90-degree RF calibration ---")
print(f"Gamma:             {gamma:.6f} rad/(ms*mT)")
print(f"RF amplitude:      {B1:.8f} mT")
print(f"RF amplitude:      {B1 * 1000:.4f} uT")
print(f"Pulse duration:    {pulse_duration:.3f} ms")

print("\nSimulated magnetization:")
print(f"Mx = {simulated_mx:.6f}")
print(f"My = {simulated_my:.6f}")
print(f"Mz = {simulated_mz:.6f}")

print("\nAnalytical reference:")
print(f"Mx = {expected_mx:.6f}")
print(f"My = {expected_my:.6f}")
print(f"Mz = {expected_mz:.6f}")

print("\nAbsolute errors:")
print(f"Mx error = {abs(simulated_mx - expected_mx):.2e}")
print(f"My error = {abs(simulated_my - expected_my):.2e}")
print(f"Mz error = {abs(simulated_mz - expected_mz):.2e}")

assert np.allclose(
    [simulated_mx, simulated_my, simulated_mz],
    [expected_mx, expected_my, expected_mz],
    atol=1e-4
), "Single-spin calibration failed!"

print("\nPASS: CMRsim agrees with the analytical reference.")
