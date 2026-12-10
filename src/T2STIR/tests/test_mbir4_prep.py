"""Standalone phase, robustness, and relaxation checks for mBIR-4."""

from itertools import product
from pathlib import Path
import sys

import cmrsim
import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.T2STIR import (  # noqa: E402
    DEFAULT_B1_MAX_MT,
    GAMMA_RAD_PER_MS_MT,
    DEFAULT_TE_PREP_MS,
    PHASE_OFFSETS_BY_MODE_RAD,
    analytical_mz_after_mbir4,
    build_t2stir_waveforms,
    make_reference_4tissue_particles,
    make_single_spin_particles,
    run_t2stir_preparation,
)


def _run(
    mode: str,
    *,
    b1_scale: float = 1.0,
    off_resonance_hz: float = 0.0,
    phase_offsets_rad: tuple[float, ...] | None = None,
    te_prep_ms: float = DEFAULT_TE_PREP_MS,
):
    return run_t2stir_preparation(
        particles=make_single_spin_particles(t1_ms=1e9, t2_ms=1e9),
        te_prep_ms=te_prep_ms,
        wait_ms=0.0,
        include_spoiler=False,
        mode=mode,
        b1_max_mt=DEFAULT_B1_MAX_MT * b1_scale,
        phase_offsets_rad=phase_offsets_rad,
        off_resonance_hz=off_resonance_hz,
        compact_delays=True,
        batch_size=1,
    )


checks: list[tuple[str, bool]] = []
phase_results: dict[str, float] = {}
print("Phase alignment (T1=T2=1e9 ms, TEprep=60 ms):")
for mode, threshold, comparison in (
    ("T2STIR", -0.98, lambda mz: mz <= -0.98),
    ("T2p", 0.98, lambda mz: mz >= 0.98),
):
    result = _run(mode)
    mz = float(result.final_magnetization[0, 2].real)
    phase_results[mode] = mz
    passed = comparison(mz)
    checks.append((f"{mode} phase alignment (target {threshold:+.2f})", passed))
    print(f"{mode:8} Mz={mz:+.6f} {'PASS' if passed else 'FAIL'}")

if not all(passed for _, passed in checks[:2]):
    print("\nDiscrete phase scan over (AFP1, AFP2, AHP) offsets:")
    phase_grid = (0.0, np.pi / 2.0, np.pi, 3.0 * np.pi / 2.0)
    baseline = PHASE_OFFSETS_BY_MODE_RAD["T2STIR"]
    scan_rows = []
    initial_waveforms = build_t2stir_waveforms(
        te_prep_ms=DEFAULT_TE_PREP_MS,
        wait_ms=0.0,
        include_spoiler=False,
        mode="T2STIR",
    )
    operator = cmrsim.bloch.GeneralBlochOperator(
        name="t2stir_phase_scan",
        gamma=GAMMA_RAD_PER_MS_MT,
        time_grid=tf.constant(initial_waveforms.time_grid_ms, tf.float32),
        rf_waveforms=tf.constant(initial_waveforms.rf_waveforms_mt, tf.complex64),
        gradient_waveforms=tf.constant(
            initial_waveforms.gradient_waveforms_mt_m, tf.float32
        ),
        device="CPU:0",
    )
    initial_position = tf.zeros((1, 3), tf.float32)
    initial_magnetization = tf.constant([[[0j, 0j, 1 + 0j]]], tf.complex64)
    long_t1 = tf.constant([1e9], tf.float32)
    long_t2 = tf.constant([1e9], tf.float32)
    m0 = tf.constant([1.0], tf.float32)
    for offsets in product(phase_grid, repeat=3):
        phases = (baseline[0], *offsets)
        waveforms = build_t2stir_waveforms(
            te_prep_ms=DEFAULT_TE_PREP_MS,
            wait_ms=0.0,
            include_spoiler=False,
            mode="T2STIR",
            phase_offsets_rad=phases,
        )
        operator.rf_waveforms.assign(waveforms.rf_waveforms_mt)
        m, _ = operator(
            initial_position=initial_position,
            magnetization=initial_magnetization,
            T1=long_t1,
            T2=long_t2,
            M0=m0,
        )
        scan_rows.append((float(m.numpy().reshape(3)[2].real), phases))
    best_negative = min(scan_rows, key=lambda row: row[0])
    best_positive = max(scan_rows, key=lambda row: row[0])
    print(
        f"Best inversion Mz={best_negative[0]:+.6f} at "
        f"{best_negative[1]}"
    )
    print(
        f"Best positive Mz={best_positive[0]:+.6f} at "
        f"{best_positive[1]}"
    )
    robust_b0 = []
    for offset_hz in (-100.0, -50.0, 0.0, 50.0, 100.0):
        result = _run(
            "T2STIR",
            phase_offsets_rad=best_negative[1],
            off_resonance_hz=offset_hz,
        )
        mz = float(result.final_magnetization[0, 2].real)
        robust_b0.append(mz <= -0.95)
        print(
            f"Best-scan offsets at B0={offset_hz:+.0f} Hz: "
            f"Mz={mz:+.6f} {'PASS' if mz <= -0.95 else 'FAIL'}"
        )
    if all(robust_b0):
        print("Phase scan found a B0-robust T2STIR offset set.")
    else:
        print("No B0-robust T2STIR phase set was found in the discrete scan.")

print("\nB1+ robustness (no relaxation):")
b1_rows = []
for scale in (0.8, 1.2):
    result = _run("T2STIR", b1_scale=scale)
    mz = float(result.final_magnetization[0, 2].real)
    passed = mz <= -0.95
    b1_rows.append(passed)
    print(f"{scale:.1f}x B1: Mz={mz:+.6f} {'PASS' if passed else 'FAIL'}")
checks.append(("B1+ robustness at 0.8x and 1.2x", all(b1_rows)))

print("\nTest C: shimmed B0 off-resonance passband (no relaxation):")
b0_passband_hz = (-10.0, 0.0, 10.0, 15.0, 20.0)
b0_rows = []
for offset_hz in b0_passband_hz:
    result = _run("T2STIR", off_resonance_hz=offset_hz)
    mz = float(result.final_magnetization[0, 2].real)
    passed = mz <= -0.95
    b0_rows.append(passed)
    print(f"{offset_hz:+7.1f} Hz: Mz={mz:+.6f} {'PASS' if passed else 'FAIL'}")
checks.append(("B0 passband from -10 to +20 Hz", all(b0_rows)))

print("\nInformational B0 profile outside the shimmed passband:")
for offset_hz in (-100.0, -50.0, -30.0, 30.0, 50.0, 100.0):
    result = _run("T2STIR", off_resonance_hz=offset_hz)
    mz = float(result.final_magnetization[0, 2].real)
    print(f"{offset_hz:+7.1f} Hz: Mz={mz:+.6f} (informational)")

print("\n1:2:1 timing comparison (TEprep=60.00 vs 20.48 ms):")
refocusing_rows = []
for offset_hz in (-50.0, 0.0, 50.0):
    full_te = _run(
        "T2STIR", off_resonance_hz=offset_hz, te_prep_ms=60.0
    )
    minimum_te = _run(
        "T2STIR", off_resonance_hz=offset_hz, te_prep_ms=20.48
    )
    mz_full = float(full_te.final_magnetization[0, 2].real)
    mz_minimum = float(minimum_te.final_magnetization[0, 2].real)
    difference = abs(mz_full - mz_minimum)
    passed = difference < 0.01
    refocusing_rows.append(passed)
    gaps = minimum_te.waveforms.timing_plan.mbir4
    print(
        f"{offset_hz:+7.1f} Hz: Mz(60)={mz_full:+.6f}, "
        f"Mz(20.48)={mz_minimum:+.6f}, |delta|={difference:.6f} "
        f"{'PASS' if passed else 'FAIL'}"
    )
    if offset_hz == -50.0:
        print(
            "20.48 ms gap durations: "
            f"({gaps.gap1_ms:.2f}, {gaps.gap2_ms:.2f}, "
            f"{gaps.gap3_ms:.2f}) ms"
        )
checks.append(
    ("1:2:1 timing invariance at -50, 0, and +50 Hz", all(refocusing_rows))
)

print("\nReal 3T relaxation against Paper Eq. (1):")
reference = make_reference_4tissue_particles()
relaxed = run_t2stir_preparation(
    particles=reference,
    te_prep_ms=DEFAULT_TE_PREP_MS,
    wait_ms=0.0,
    include_spoiler=False,
    mode="T2STIR",
    compact_delays=True,
    batch_size=4,
)
relaxation_pass = True
print(f"{'Tissue':<14} {'simulated Mz':>14} {'Eq. (1) Mz':>14} {'abs error':>12}")
for index, name in enumerate(("lv_blood", "normal_myo", "edema", "fat")):
    t2_ms = float(reference["T2"][index])
    simulated_mz = float(relaxed.final_magnetization[index, 2].real)
    expected_mz = analytical_mz_after_mbir4(
        DEFAULT_TE_PREP_MS, t2_ms, mode="T2STIR"
    )
    error = abs(simulated_mz - expected_mz)
    passed = error <= 0.06
    relaxation_pass &= passed
    print(
        f"{name:<14} {simulated_mz:14.6f} {expected_mz:14.6f} "
        f"{error:12.6f} {'PASS' if passed else 'FAIL'}"
    )
checks.append(("Real-tissue relaxation agrees with Eq. (1)", relaxation_pass))

print("\n========== mBIR-4 CHECKS ==========")
for name, passed in checks:
    print(f"{name}: {'PASS' if passed else 'FAIL'}")
assert all(passed for _, passed in checks), "mBIR-4 preparation validation failed."
print("PASS: all mBIR-4 preparation checks")
