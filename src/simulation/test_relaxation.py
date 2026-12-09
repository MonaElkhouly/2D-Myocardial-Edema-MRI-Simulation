
import numpy as np
import tensorflow as tf
import cmrsim

# --------------------------------------------------
# 1. Simulation parameters
# --------------------------------------------------

T1_VALUE = 1139.0  # ms
T2_VALUE = 52.0    # ms
M0_VALUE = 1.0
DURATION = 100.0   # ms

# One stationary spin at the origin
position = tf.zeros((1, 3), dtype=tf.float32)

T1 = tf.constant([T1_VALUE], dtype=tf.float32)
T2 = tf.constant([T2_VALUE], dtype=tf.float32)
M0 = tf.constant([M0_VALUE], dtype=tf.float32)

time_grid = tf.constant([0.0, DURATION], dtype=tf.float32)

# Zero gradient waveform: satisfies CMRsim's constructor
# without introducing any gradient-induced phase.
zero_gradient = tf.zeros(
    (1, 2, 3),
    dtype=tf.float32
)

operator = cmrsim.bloch.GeneralBlochOperator(
    name="relaxation_test",
    gamma=1.0,
    time_grid=time_grid,
    gradient_waveforms=zero_gradient
)


def run_test(initial_magnetization):
    result = operator(
        initial_position=position,
        magnetization=initial_magnetization,
        T1=T1,
        T2=T2,
        M0=M0
    )

    # The operator returns magnetization and particle positions.
    final_magnetization = result[0]

    return final_magnetization.numpy().reshape(-1, 3)[0]


# --------------------------------------------------
# 2. T1 relaxation test
# --------------------------------------------------

# Initial magnetization: Mz = 0
# No transverse magnetization.
initial_T1 = tf.constant(
    [[[0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j]]],
    dtype=tf.complex64
)

final_T1 = run_test(initial_T1)

# Analytical longitudinal recovery
expected_T1 = 1.0 - np.exp(-DURATION / T1_VALUE)

simulated_Mz = final_T1[2].real

print("========== T1 RELAXATION ==========")
print(f"Simulated Mz:  {simulated_Mz:.8f}")
print(f"Expected Mz:   {expected_T1:.8f}")
print(f"Absolute error: {abs(simulated_Mz - expected_T1):.8e}")


# --------------------------------------------------
# 3. T2 relaxation test
# --------------------------------------------------

# Initial magnetization: Mx = 1, My = 0, Mz = 0
# Therefore, Mplus = Mminus = 1.
initial_T2 = tf.constant(
    [[[1.0 + 0.0j, 1.0 + 0.0j, 0.0 + 0.0j]]],
    dtype=tf.complex64
)

final_T2 = run_test(initial_T2)

# Analytical transverse decay
expected_T2 = np.exp(-DURATION / T2_VALUE)

simulated_Mxy = abs(final_T2[0])

print("\n========== T2 RELAXATION ==========")
print(f"Simulated |Mxy|: {simulated_Mxy:.8f}")
print(f"Expected |Mxy|:  {expected_T2:.8f}")
print(f"Absolute error:  {abs(simulated_Mxy - expected_T2):.8e}")


# --------------------------------------------------
# 4. Numerical validation
# --------------------------------------------------

t1_pass = np.isclose(simulated_Mz, expected_T1, atol=1e-6)
t2_pass = np.isclose(simulated_Mxy, expected_T2, atol=1e-6)

print("\n========== VALIDATION ==========")
print("T1 test:", "PASS" if t1_pass else "FAIL")
print("T2 test:", "PASS" if t2_pass else "FAIL")
