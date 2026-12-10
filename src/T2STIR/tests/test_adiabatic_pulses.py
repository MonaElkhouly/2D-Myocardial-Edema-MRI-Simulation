"""Standalone checks for the three adiabatic pulse segments."""

from pathlib import Path
import sys

import cmrsim
import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.T2STIR import (  # noqa: E402
    DEFAULT_B1_MAX_MT,
    DEFAULT_DT_MS,
    GAMMA_RAD_PER_MS_MT,
    build_afp,
    build_ahp,
    build_rahp,
)


def _intervals_to_knots(values: np.ndarray) -> np.ndarray:
    knots = np.empty(values.size + 1, dtype=np.complex64)
    knots[0] = values[0]
    for index, value in enumerate(values):
        knots[index + 1] = 2.0 * value - knots[index]
    return knots


def _run_segment(
    rf_intervals: np.ndarray,
    dt_ms: float,
    initial_magnetization: np.ndarray,
) -> np.ndarray:
    rf_knots = _intervals_to_knots(rf_intervals)
    time_grid_ms = np.arange(rf_knots.size, dtype=np.float32) * dt_ms
    operator = cmrsim.bloch.GeneralBlochOperator(
        name="adiabatic_pulse_validation",
        gamma=GAMMA_RAD_PER_MS_MT,
        time_grid=tf.constant(time_grid_ms, dtype=tf.float32),
        rf_waveforms=tf.constant(rf_knots[np.newaxis, :], dtype=tf.complex64),
        gradient_waveforms=tf.zeros((1, rf_knots.size, 3), dtype=tf.float32),
        device="CPU:0",
    )
    final_magnetization, _ = operator(
        initial_position=tf.zeros((1, 3), dtype=tf.float32),
        magnetization=tf.constant(
            initial_magnetization[np.newaxis, :], dtype=tf.complex64
        ),
        T1=tf.constant([1e9], dtype=tf.float32),
        T2=tf.constant([1e9], dtype=tf.float32),
        M0=tf.constant([1.0], dtype=tf.float32),
    )
    return final_magnetization.numpy().reshape(3)


checks: list[tuple[str, bool]] = []

rahp = build_rahp(dt_ms=DEFAULT_DT_MS, b1_max_mt=DEFAULT_B1_MAX_MT)
rahp_result = _run_segment(
    rahp.rf_complex_mt,
    rahp.dt_ms,
    np.array([0.0j, 0.0j, 1.0 + 0.0j], dtype=np.complex64),
)
rahp_pass = abs(rahp_result[0]) >= 0.98 and abs(rahp_result[2].real) <= 0.15
checks.append(("rAHP tips +z into the transverse plane", rahp_pass))
print(
    f"rAHP: |Mxy|={abs(rahp_result[0]):.5f}, "
    f"|Mz|={abs(rahp_result[2].real):.5f} "
    f"{'PASS' if rahp_pass else 'FAIL'}"
)

print("\nAFP inversion sweep (relaxation-free, initial +z):")
print(f"{'B1 max (mT)':>14} {'final Mz':>12} {'result':>10}")
afp_results: dict[float, float] = {}
for b1_max_mt in (0.005, 0.010, 0.015, 0.018, 0.022, 0.025, 0.8 * DEFAULT_B1_MAX_MT, DEFAULT_B1_MAX_MT, 1.2 * DEFAULT_B1_MAX_MT):
    pulse = build_afp(dt_ms=DEFAULT_DT_MS, b1_max_mt=b1_max_mt)
    result = _run_segment(
        pulse.rf_complex_mt,
        pulse.dt_ms,
        np.array([0.0j, 0.0j, 1.0 + 0.0j], dtype=np.complex64),
    )
    afp_results[b1_max_mt] = float(result[2].real)
    print(
        f"{b1_max_mt:14.5f} {result[2].real:12.6f} "
        f"{'PASS' if result[2].real <= -0.98 else 'FAIL':>10}"
    )

required_b1_values = (
    DEFAULT_B1_MAX_MT,
    0.8 * DEFAULT_B1_MAX_MT,
    1.2 * DEFAULT_B1_MAX_MT,
)
afp_pass = all(afp_results[value] <= -0.98 for value in required_b1_values)
checks.append(("AFP inversion is robust over +/-20% B1", afp_pass))

ahp = build_ahp(
    dt_ms=DEFAULT_DT_MS,
    b1_max_mt=DEFAULT_B1_MAX_MT,
    phase_offset_rad=np.deg2rad(106.0),
)
ahp_result = _run_segment(
    ahp.rf_complex_mt,
    ahp.dt_ms,
    np.array([1.0 + 0.0j, 1.0 + 0.0j, 0.0j], dtype=np.complex64),
)
ahp_pass = abs(ahp_result[2].real) >= 0.98
checks.append(("AHP tips transverse magnetization onto z", ahp_pass))
print(
    f"\nAHP: |Mz|={abs(ahp_result[2].real):.5f} "
    f"{'PASS' if ahp_pass else 'FAIL'}"
)

print("\n========== ADIABATIC PULSE CHECKS ==========")
for name, passed in checks:
    print(f"{name}: {'PASS' if passed else 'FAIL'}")
assert all(passed for _, passed in checks), "Adiabatic pulse validation failed."
print("PASS: all adiabatic pulse checks")
