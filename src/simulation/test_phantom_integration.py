from pathlib import Path
import csv
import sys

import numpy as np
import tensorflow as tf
import cmrsim

try:
    import matplotlib.pyplot as plt
except ImportError as exc:
    raise SystemExit(
        "Matplotlib is needed for the result figures. Install it with: pip install matplotlib"
    ) from exc


# ---------------------------------------------------------------------
# 1. Paths and configuration
# ---------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
PHANTOM_FILE = (
    REPO_ROOT
    / "src"
    / "phantom"
    / "phase2_phantom_outputs"
    / "cmrsim_particle_inputs.npz"
)
OUTPUT_DIR = SCRIPT_DIR / "phase3_validation_outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

GAMMA = 1.0  # Relaxation-only tests: no RF and zero gradients.
TEST_TIMES_MS = [0.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 1500.0]
FINAL_T1_MAP_TIME_MS = 500.0
FINAL_T2_MAP_TIME_MS = 50.0
ATOL = 1e-5
RTOL = 1e-5

TISSUE_NAMES = {
    1: "LV blood",
    2: "Normal myocardium",
    3: "Edema",
    4: "Epicardial fat",
}


# ---------------------------------------------------------------------
# 2. Load and validate the Phase 2 particle export
# ---------------------------------------------------------------------
if not PHANTOM_FILE.exists():
    raise FileNotFoundError(
        f"Could not find the Phase 2 export: {PHANTOM_FILE}\n"
        "Check that the repository folders have not been moved."
    )

with np.load(PHANTOM_FILE) as data:
    required = {
        "initial_position", "magnetization", "T1", "T2", "M0", "tissue_labels"
    }
    missing = required.difference(data.files)
    if missing:
        raise KeyError(f"Missing arrays in phantom export: {sorted(missing)}")

    position_np = data["initial_position"].astype(np.float32)
    phase2_magnetization = data["magnetization"].astype(np.complex64)
    T1_np = data["T1"].astype(np.float32)
    T2_np = data["T2"].astype(np.float32)
    M0_np = data["M0"].astype(np.float32)
    labels = data["tissue_labels"].astype(np.uint8)

N = len(T1_np)
if position_np.shape != (N, 3):
    raise ValueError(f"initial_position should have shape ({N}, 3), got {position_np.shape}")
if phase2_magnetization.shape != (N, 3):
    raise ValueError(
        f"magnetization should have shape ({N}, 3), got {phase2_magnetization.shape}"
    )
for name, arr in {"T2": T2_np, "M0": M0_np, "labels": labels}.items():
    if arr.shape != (N,):
        raise ValueError(f"{name} should have shape ({N},), got {arr.shape}")
if not (np.isfinite(position_np).all() and np.isfinite(T1_np).all()
        and np.isfinite(T2_np).all() and np.isfinite(M0_np).all()):
    raise ValueError("The phantom contains NaN or infinite values.")
if np.any(T1_np <= 0) or np.any(T2_np <= 0):
    raise ValueError("All particle T1 and T2 values must be positive.")

position = tf.constant(position_np, dtype=tf.float32)
T1 = tf.constant(T1_np, dtype=tf.float32)
T2 = tf.constant(T2_np, dtype=tf.float32)
M0 = tf.constant(M0_np, dtype=tf.float32)

print("\n========== PHASE 2 PHANTOM LOADED ==========")
print(f"File: {PHANTOM_FILE}")
print(f"Number of particles: {N:,}")
print(f"Position shape: {position_np.shape}")
print(f"Magnetization shape: {phase2_magnetization.shape}")
print(f"T1/T2/M0 shapes: {T1_np.shape} / {T2_np.shape} / {M0_np.shape}")
print(f"Position range (m): x={position_np[:, 0].min():.4f}..{position_np[:, 0].max():.4f}, "
      f"y={position_np[:, 1].min():.4f}..{position_np[:, 1].max():.4f}")
print("\nParticle counts by tissue:")
for label, name in TISSUE_NAMES.items():
    count = int(np.count_nonzero(labels == label))
    print(f"  {label}: {name:<22} {count:>6,}")

if not np.allclose(M0_np, 1.0):
    print("\nWARNING: M0 is not uniformly 1. The inspected project notes say the "
          "CMRsim relaxation implementation relaxes Mz toward 1; interpret this "
          "test as normalized-M0 validation, not tissue-specific proton-density validation.")


# ---------------------------------------------------------------------
# 3. Helper: run one relaxation-only CMRsim experiment
# ---------------------------------------------------------------------
def run_relaxation(duration_ms: float, initial_magnetization_np: np.ndarray) -> np.ndarray:
    """Return final magnetization as an (N, 3) NumPy array."""
    time_grid = tf.constant([0.0, duration_ms], dtype=tf.float32)
    zero_gradient = tf.zeros((1, 2, 3), dtype=tf.float32)

    operator = cmrsim.bloch.GeneralBlochOperator(
        name=f"phantom_relaxation_{duration_ms:g}ms",
        gamma=GAMMA,
        time_grid=time_grid,
        gradient_waveforms=zero_gradient,
        device="CPU:0",
    )

    result = operator(
        initial_position=position,
        magnetization=tf.constant(initial_magnetization_np, dtype=tf.complex64),
        T1=T1,
        T2=T2,
        M0=M0,
    )
    final_magnetization = result[0].numpy().reshape(-1, 3)
    if final_magnetization.shape != (N, 3):
        raise RuntimeError(
            f"Unexpected CMRsim output shape: {final_magnetization.shape}; expected ({N}, 3)"
        )
    return final_magnetization


# ---------------------------------------------------------------------
# 4. Prepare initial states for the two independent tests
# ---------------------------------------------------------------------
# T1: saturation recovery. Start with Mz=0 and no transverse magnetization.
initial_T1 = np.zeros((N, 3), dtype=np.complex64)

# T2: start with Mx=1, My=0, Mz=0. In CMRsim's [M+, M-, Mz]
# representation, this means M+=1 and M-=1.
initial_T2 = np.zeros((N, 3), dtype=np.complex64)
initial_T2[:, 0] = 1.0 + 0.0j
initial_T2[:, 1] = 1.0 + 0.0j


# ---------------------------------------------------------------------
# 5. Run both tests at several times and compare with analytical results
# ---------------------------------------------------------------------
records = []
curves = {"T1_sim": {}, "T1_expected": {}, "T2_sim": {}, "T2_expected": {}}
final_T1_sim = None
final_T1_expected = None
final_T2_map = None

for duration in TEST_TIMES_MS:
    if duration == 0.0:
        sim_T1 = initial_T1.copy()
        sim_T2 = initial_T2.copy()
    else:
        sim_T1 = run_relaxation(duration, initial_T1)
        sim_T2 = run_relaxation(duration, initial_T2)

    # CMRsim's inspected relaxation implementation uses normalized M0=1.
    expected_T1 = 1.0 - np.exp(-duration / T1_np)
    expected_T2 = np.exp(-duration / T2_np)

    simulated_Mz = sim_T1[:, 2].real
    simulated_Mxy = np.abs(sim_T2[:, 0])

    max_t1_error = float(np.max(np.abs(simulated_Mz - expected_T1)))
    max_t2_error = float(np.max(np.abs(simulated_Mxy - expected_T2)))
    pass_t1 = bool(np.allclose(simulated_Mz, expected_T1, atol=ATOL, rtol=RTOL))
    pass_t2 = bool(np.allclose(simulated_Mxy, expected_T2, atol=ATOL, rtol=RTOL))

    curves["T1_sim"][duration] = simulated_Mz
    curves["T1_expected"][duration] = expected_T1
    curves["T2_sim"][duration] = simulated_Mxy
    curves["T2_expected"][duration] = expected_T2

    records.append({
        "time_ms": duration,
        "T1_max_abs_error": max_t1_error,
        "T1_pass": pass_t1,
        "T2_max_abs_error": max_t2_error,
        "T2_pass": pass_t2,
    })

    print(f"\n--- t = {duration:g} ms ---")
    print(f"T1 recovery: max abs error = {max_t1_error:.3e} | {'PASS' if pass_t1 else 'FAIL'}")
    print(f"T2 decay:     max abs error = {max_t2_error:.3e} | {'PASS' if pass_t2 else 'FAIL'}")

    if np.isclose(duration, FINAL_T1_MAP_TIME_MS):
        final_T1_sim = simulated_Mz
        final_T1_expected = expected_T1
    if np.isclose(duration, FINAL_T2_MAP_TIME_MS):
        final_T2_map = simulated_Mxy


# ---------------------------------------------------------------------
# 6. Tissue-wise summary at 500 ms
# ---------------------------------------------------------------------
if final_T1_sim is None or final_T2_map is None:
    raise RuntimeError("Include both map times in TEST_TIMES_MS")

print(f"\n========== TISSUE-WISE RESULTS: T1 AT {FINAL_T1_MAP_TIME_MS:g} ms / T2 AT {FINAL_T2_MAP_TIME_MS:g} ms ==========")
print(f"{'Tissue':<24} {'Particles':>10} {'T1 sim Mz':>12} {'T1 expected':>13} "
      f"{'T2 sim |Mxy|':>14} {'T2 expected':>13}")
for label, name in TISSUE_NAMES.items():
    mask = labels == label
    if not np.any(mask):
        continue
    print(f"{name:<24} {mask.sum():>10,d} "
          f"{final_T1_sim[mask].mean():>12.6f} "
          f"{final_T1_expected[mask].mean():>13.6f} "
          f"{final_T2_map[mask].mean():>14.6f} "
          f"{np.exp(-FINAL_T2_MAP_TIME_MS / T2_np[mask]).mean():>13.6f}")


# ---------------------------------------------------------------------
# 7. Save CSV report
# ---------------------------------------------------------------------
csv_path = OUTPUT_DIR / "phantom_relaxation_validation.csv"
with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)


# ---------------------------------------------------------------------
# 8. Plot simulated versus analytical tissue curves
# ---------------------------------------------------------------------
plot_times = np.array(TEST_TIMES_MS, dtype=float)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

for label, name in TISSUE_NAMES.items():
    mask = labels == label
    if not np.any(mask):
        continue
    t1_sim_means = [curves["T1_sim"][t][mask].mean() for t in TEST_TIMES_MS]
    t1_exp_means = [curves["T1_expected"][t][mask].mean() for t in TEST_TIMES_MS]
    t2_sim_means = [curves["T2_sim"][t][mask].mean() for t in TEST_TIMES_MS]
    t2_exp_means = [curves["T2_expected"][t][mask].mean() for t in TEST_TIMES_MS]

    axes[0].plot(plot_times, t1_sim_means, "o-", label=f"{name} (sim)")
    axes[0].plot(plot_times, t1_exp_means, "--", alpha=0.65)
    axes[1].plot(plot_times, t2_sim_means, "o-", label=f"{name} (sim)")
    axes[1].plot(plot_times, t2_exp_means, "--", alpha=0.65)

axes[0].set_title("T1 saturation recovery")
axes[0].set_xlabel("Time (ms)")
axes[0].set_ylabel("Longitudinal magnetization, Mz")
axes[1].set_title("T2 transverse decay")
axes[1].set_xlabel("Time (ms)")
axes[1].set_ylabel("Transverse magnitude, |Mxy|")
for ax in axes:
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7)
fig.suptitle("CMRsim multi-particle phantom validation\nSolid markers: simulated; dashed: analytical")
fig.tight_layout()
curve_plot_path = OUTPUT_DIR / "phantom_relaxation_curves.png"
fig.savefig(curve_plot_path, dpi=180, bbox_inches="tight")


# ---------------------------------------------------------------------
# 9. Plot spatial results at 500 ms
# ---------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
scatter1 = axes[0].scatter(
    position_np[:, 0] * 1000,
    position_np[:, 1] * 1000,
    c=final_T1_sim,
    s=5,
    cmap="viridis",
)
axes[0].set_title(f"Simulated Mz after {FINAL_T1_MAP_TIME_MS:g} ms")
axes[0].set_xlabel("x (mm)")
axes[0].set_ylabel("y (mm)")
axes[0].set_aspect("equal")
fig.colorbar(scatter1, ax=axes[0], label="Mz")

scatter2 = axes[1].scatter(
    position_np[:, 0] * 1000,
    position_np[:, 1] * 1000,
    c=final_T2_map,
    s=5,
    cmap="viridis",
)
axes[1].set_title(f"Simulated |Mxy| after {FINAL_T2_MAP_TIME_MS:g} ms")
axes[1].set_xlabel("x (mm)")
axes[1].set_ylabel("y (mm)")
axes[1].set_aspect("equal")
fig.colorbar(scatter2, ax=axes[1], label="|Mxy|")
fig.suptitle("Spatial magnetization across the Phase 2 phantom (T1 at 500 ms; T2 at 50 ms)")
fig.tight_layout()
map_plot_path = OUTPUT_DIR / "phantom_magnetization_maps_500ms.png"
fig.savefig(map_plot_path, dpi=180, bbox_inches="tight")


# ---------------------------------------------------------------------
# 10. Overall result
# ---------------------------------------------------------------------
overall_pass = all(row["T1_pass"] and row["T2_pass"] for row in records)
print("\n========== OVERALL PHASE 3 PHANTOM CHECK ==========")
print("T1 multi-particle validation:", "PASS" if all(r["T1_pass"] for r in records) else "FAIL")
print("T2 multi-particle validation:", "PASS" if all(r["T2_pass"] for r in records) else "FAIL")
print("Overall:", "PASS" if overall_pass else "FAIL")
print("\nSaved outputs:")
print(f"  {csv_path}")
print(f"  {curve_plot_path}")
print(f"  {map_plot_path}")

plt.show()

if not overall_pass:
    sys.exit(1)
