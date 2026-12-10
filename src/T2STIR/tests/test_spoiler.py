"""Standalone spatial spoiler-gradient cancellation check."""

from pathlib import Path
import sys

import cmrsim
import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.T2STIR import (  # noqa: E402
    DEFAULT_PHANTOM_PARTICLES_PATH,
    GAMMA_RAD_PER_MS_MT,
    LABEL_FAT,
    LABEL_NORMAL_MYO,
    build_spoiler_waveform,
    load_phantom_particles,
    sample_phantom_particles,
)


particles = load_phantom_particles(DEFAULT_PHANTOM_PARTICLES_PATH)
subset = sample_phantom_particles(
    particles,
    labels=(LABEL_NORMAL_MYO, LABEL_FAT),
    max_per_tissue=512,
    seed=42,
)
subset["magnetization"][:, 0] = 0.3 + 0.0j
subset["magnetization"][:, 1] = 0.3 + 0.0j
subset["magnetization"][:, 2] = -0.3 + 0.0j

time_grid_ms, rf_waveforms_mt, gradient_waveforms_mt_m = build_spoiler_waveform(
    duration_ms=5.0,
    gradient_mt_m=20.0,
    axis="x",
    compact=True,
)
operator = cmrsim.bloch.GeneralBlochOperator(
    name="t2stir_spoiler_validation",
    gamma=GAMMA_RAD_PER_MS_MT,
    time_grid=tf.constant(time_grid_ms, dtype=tf.float32),
    rf_waveforms=tf.constant(rf_waveforms_mt, dtype=tf.complex64),
    gradient_waveforms=tf.constant(gradient_waveforms_mt_m, dtype=tf.float32),
    device="CPU:0",
)
final_magnetization, _ = operator(
    initial_position=tf.constant(subset["initial_position"], dtype=tf.float32),
    magnetization=tf.constant(subset["magnetization"], dtype=tf.complex64),
    T1=tf.constant(subset["T1"], dtype=tf.float32),
    T2=tf.constant(subset["T2"], dtype=tf.float32),
    M0=tf.constant(subset["M0"], dtype=tf.float32),
)
final_magnetization = final_magnetization.numpy().reshape(-1, 3)

checks: list[tuple[str, bool]] = []
overall_mean_mplus = np.abs(np.mean(final_magnetization[:, 0]))
overall_mz_mean = float(np.mean(final_magnetization[:, 2].real))
overall_expected_mz = np.mean(
    1.0 + (-0.3 - 1.0) * np.exp(-5.0 / subset["T1"])
)
signal_pass = overall_mean_mplus < 0.02
mz_pass = abs(overall_mz_mean - overall_expected_mz) < 1e-4
checks.extend(
    [
        ("Overall coherent |mean(M_plus)| < 0.02", signal_pass),
        ("Mz matches T1 recovery during the spoiler", mz_pass),
    ]
)
print(f"Particles: {len(final_magnetization)}")
print(
    f"Overall: |mean(M_plus)|={overall_mean_mplus:.6f}, "
    f"mean(Mz)={overall_mz_mean:.6f}, "
    f"expected Mz={overall_expected_mz:.6f}"
)
print(f"{'Tissue':<16} {'count':>7} {'|mean(M_plus)|':>18} {'mean(Mz)':>12}")
for label, name in (
    (LABEL_NORMAL_MYO, "normal_myo"),
    (LABEL_FAT, "fat"),
):
    mask = subset["tissue_labels"] == label
    mean_mplus = np.abs(np.mean(final_magnetization[mask, 0]))
    mean_mz = float(np.mean(final_magnetization[mask, 2].real))
    tissue_pass = mean_mplus < 0.02
    checks.append((f"{name} coherent transverse cancellation", tissue_pass))
    print(
        f"{name:<16} {int(mask.sum()):7d} {mean_mplus:18.6f} "
        f"{mean_mz:12.6f} {'PASS' if tissue_pass else 'FAIL'}"
    )

axis_pass = False
try:
    build_spoiler_waveform(axis="z")
except ValueError:
    axis_pass = True
checks.append(("Reject ineffective z-axis spoiler", axis_pass))

print("\n========== SPOILER CHECKS ==========")
for name, passed in checks:
    print(f"{name}: {'PASS' if passed else 'FAIL'}")
assert all(passed for _, passed in checks), "Spoiler validation failed."
print("PASS: all spoiler checks")
