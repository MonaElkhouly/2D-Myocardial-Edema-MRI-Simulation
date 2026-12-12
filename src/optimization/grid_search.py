"""Grid-search T2STIR TEprep and evaluate reconstructed tissue contrast.

Run from the repository root with:
    .\\.venv\\Scripts\\python.exe .\\src\\optimization\\grid_search.py
"""

import csv
from dataclasses import replace
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import TypedDict

import matplotlib
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.T2STIR.config import (  # noqa: E402
    DEFAULT_N_LINES_BEFORE_CENTER,
    DEFAULT_PHANTOM_PARTICLES_PATH,
    LABEL_EDEMA,
    LABEL_FAT,
    LABEL_NORMAL_MYO,
    TE_PREP_OPTIMIZATION_GRID_MS,
)
from src.T2STIR.runner import (  # noqa: E402
    load_phantom_particles,
    run_t2stir_preparation,
    save_prepared_particles,
)
from src.bSSFP.config import (  # noqa: E402
    DEFAULT_CONFIG,
    DEFAULT_PHANTOM_GRID_PATH,
)
from src.bSSFP.readout import (  # noqa: E402
    BSSFPReadoutResult,
    run_bssfp_readout,
    save_result,
)
from src.optimization.noise import add_mri_noise, compute_cnr  # noqa: E402


OUTPUT_DIR = PROJECT_ROOT / "results"
DATA_DIR = OUTPUT_DIR / "data"
FIGURES_DIR = OUTPUT_DIR / "figures"
SUMMARY_CSV_PATH = DATA_DIR / "grid_search.csv"
OPTIMIZED_CONFIG_PATH = DATA_DIR / "optimized_configuration.json"
COMPARISON_FIGURE_PATH = FIGURES_DIR / "grid_search.png"
NOISE_SIGMA_COMPONENT_AU = 0.05
NOISE_SEED = 42
GRID_READOUT_CONFIG = replace(
    DEFAULT_CONFIG,
    n_lines_before_center=DEFAULT_N_LINES_BEFORE_CENTER,
    n_phase_encode_lines=2 * DEFAULT_N_LINES_BEFORE_CENTER,
)


class EvaluationRow(TypedDict):
    te_prep_ms: float
    realized_te_prep_ms: float
    ti_fat_ms: float
    ti_fill_ms: float
    center_sample_offset_ms: float
    normal_myo_mean_au: float
    edema_mean_au: float
    edema_normal_abs_difference_au: float
    fat_mean_au: float
    fat_to_normal_ratio: float
    noisy_normal_myo_mean_au: float
    noisy_edema_mean_au: float
    cnr_edema_normal: float
    noise_sigma_component_au: float
    noise_seed: int
    elapsed_seconds: float
    result_file: str
    noise_result_file: str


def _tissue_mean(
    image: np.ndarray,
    tissue_labels: np.ndarray,
    label: int,
    name: str,
) -> float:
    if image.shape != tissue_labels.shape:
        raise ValueError("Reconstructed image and tissue labels must match.")
    mask = tissue_labels == label
    if not np.any(mask):
        raise ValueError(f"No pixels are available for tissue {name!r}.")
    mean_signal = float(np.mean(image[mask]))
    if not np.isfinite(mean_signal):
        raise ValueError(f"Mean signal for tissue {name!r} is not finite.")
    return mean_signal


def _evaluate(
    te_prep_ms: float, particles: dict[str, np.ndarray]
) -> tuple[EvaluationRow, BSSFPReadoutResult]:
    print(f"\nRunning full T2STIR-bSSFP simulation for TEprep={te_prep_ms:g} ms")
    start_time = perf_counter()
    preparation = run_t2stir_preparation(
        particles=particles,
        te_prep_ms=te_prep_ms,
        mode="T2STIR",
        wait_ms=0.0,
        use_ti_fill=False,
        include_spoiler=True,
        r_lfa=GRID_READOUT_CONFIG.n_lfa_pulses,
        n_lines_before_center=GRID_READOUT_CONFIG.n_lines_before_center,
        tr_bssfp_ms=GRID_READOUT_CONFIG.tr_ms,
        device=GRID_READOUT_CONFIG.device,
        batch_size=GRID_READOUT_CONFIG.batch_size,
    )
    realized_te_prep_ms = preparation.waveforms.te_prep_ms
    timing = preparation.waveforms.timing_plan
    prepared_path = DATA_DIR / f"teprep_{te_prep_ms:05.1f}_prepared.npz"
    save_prepared_particles(preparation, prepared_path)

    readout = run_bssfp_readout(
        npz_path=prepared_path,
        phantom_path=DEFAULT_PHANTOM_GRID_PATH,
        config=GRID_READOUT_CONFIG,
    )
    result_path = DATA_DIR / f"teprep_{te_prep_ms:05.1f}_bssfp.npz"
    save_result(readout, result_path)

    normal_mean = _tissue_mean(
        readout.image_magnitude,
        readout.tissue_labels,
        LABEL_NORMAL_MYO,
        "normal myocardium",
    )
    edema_mean = _tissue_mean(
        readout.image_magnitude,
        readout.tissue_labels,
        LABEL_EDEMA,
        "edema",
    )
    fat_mean = _tissue_mean(
        readout.image_magnitude,
        readout.tissue_labels,
        LABEL_FAT,
        "fat",
    )
    if normal_mean <= 0.0:
        raise ValueError("Normal-myocardium mean signal must be positive.")

    noisy_complex, noisy_magnitude = add_mri_noise(
        readout.image_complex,
        sigma=NOISE_SIGMA_COMPONENT_AU,
        seed=NOISE_SEED,
    )
    noisy_normal_mean = _tissue_mean(
        noisy_magnitude,
        readout.tissue_labels,
        LABEL_NORMAL_MYO,
        "noisy normal myocardium",
    )
    noisy_edema_mean = _tissue_mean(
        noisy_magnitude,
        readout.tissue_labels,
        LABEL_EDEMA,
        "noisy edema",
    )
    cnr = compute_cnr(
        noisy_edema_mean,
        noisy_normal_mean,
        sigma_noise=NOISE_SIGMA_COMPONENT_AU,
    )
    noise_result_path = DATA_DIR / f"teprep_{te_prep_ms:05.1f}_noise.npz"
    np.savez_compressed(
        noise_result_path,
        noisy_complex_image=noisy_complex,
        noisy_image_magnitude=noisy_magnitude,
        tissue_labels=readout.tissue_labels,
        noise_sigma_component_au=np.float32(NOISE_SIGMA_COMPONENT_AU),
        noise_seed=np.int64(NOISE_SEED),
    )

    row: EvaluationRow = {
        "te_prep_ms": float(te_prep_ms),
        "realized_te_prep_ms": float(realized_te_prep_ms),
        "ti_fat_ms": float(timing.ti_fat_ms),
        "ti_fill_ms": float(timing.ti_fill_ms),
        "center_sample_offset_ms": float(readout.center_sample_offset_ms),
        "normal_myo_mean_au": normal_mean,
        "edema_mean_au": edema_mean,
        "edema_normal_abs_difference_au": abs(edema_mean - normal_mean),
        "fat_mean_au": fat_mean,
        "fat_to_normal_ratio": fat_mean / normal_mean,
        "noisy_normal_myo_mean_au": noisy_normal_mean,
        "noisy_edema_mean_au": noisy_edema_mean,
        "cnr_edema_normal": cnr,
        "noise_sigma_component_au": NOISE_SIGMA_COMPONENT_AU,
        "noise_seed": NOISE_SEED,
        "elapsed_seconds": perf_counter() - start_time,
        "result_file": str(result_path.relative_to(PROJECT_ROOT)),
        "noise_result_file": str(noise_result_path.relative_to(PROJECT_ROOT)),
    }
    print(
        f"  TI_fat={row['ti_fat_ms']:.3f} ms, "
        f"TI_fill={row['ti_fill_ms']:.3f} ms, "
        f"S={row['edema_normal_abs_difference_au']:.6f} a.u., "
        f"fat/normal={row['fat_to_normal_ratio']:.4f}, "
        f"CNR={row['cnr_edema_normal']:.3f}"
    )
    return row, readout


def _save_csv(rows: list[EvaluationRow]) -> None:
    SUMMARY_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_CSV_PATH.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _save_comparison_figure(rows: list[EvaluationRow]) -> None:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    te_values = [row["te_prep_ms"] for row in rows]
    signal_difference = [
        row["edema_normal_abs_difference_au"] for row in rows
    ]
    cnr_values = [row["cnr_edema_normal"] for row in rows]
    fat_ratios = [row["fat_to_normal_ratio"] for row in rows]
    best_index = int(np.argmax(signal_difference))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    axes[0].plot(te_values, signal_difference, marker="o", color="darkorange")
    axes[0].scatter(
        [te_values[best_index]],
        [signal_difference[best_index]],
        color="crimson",
        zorder=3,
        label="Selected maximum",
    )
    axes[0].set_title("Edema-normal signal difference")
    axes[0].set_xlabel("TEprep (ms)")
    axes[0].set_ylabel("|Sedema - Snormal| (a.u.)")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(te_values, cnr_values, marker="o", color="royalblue")
    axes[1].set_title("Noisy edema-normal CNR")
    axes[1].set_xlabel("TEprep (ms)")
    axes[1].set_ylabel("CNR")
    axes[1].grid(alpha=0.25)

    axes[2].plot(te_values, fat_ratios, marker="o", color="seagreen")
    axes[2].set_title("Fat suppression assessment")
    axes[2].set_xlabel("TEprep (ms)")
    axes[2].set_ylabel("Fat / normal myocardium mean signal")
    axes[2].grid(alpha=0.25)

    fig.suptitle("T2STIR-bSSFP TEprep grid search")
    COMPARISON_FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(COMPARISON_FIGURE_PATH, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    particles = load_phantom_particles(DEFAULT_PHANTOM_PARTICLES_PATH)
    print(
        f"Loaded phantom with {particles['T1'].size:,} particles; "
        f"evaluating {len(TE_PREP_OPTIMIZATION_GRID_MS)} TEprep values."
    )

    rows = [
        _evaluate(te_prep_ms, particles)[0]
        for te_prep_ms in TE_PREP_OPTIMIZATION_GRID_MS
    ]
    best_row = max(
        rows, key=lambda row: row["edema_normal_abs_difference_au"]
    )
    _save_csv(rows)
    _save_comparison_figure(rows)

    optimized_configuration = {
        "objective": "maximize |Sedema - Snormal|",
        "te_prep_ms": best_row["te_prep_ms"],
        "realized_te_prep_ms": best_row["realized_te_prep_ms"],
        "mode": "T2STIR",
        "ti_fat_ms": best_row["ti_fat_ms"],
        "ti_fill_ms": best_row["ti_fill_ms"],
        "spoiler_included": True,
        "readout": {
            "type": "single-shot bSSFP",
            "n_lfa_pulses": GRID_READOUT_CONFIG.n_lfa_pulses,
            "n_lines_before_center": GRID_READOUT_CONFIG.n_lines_before_center,
            "n_phase_encode_lines": GRID_READOUT_CONFIG.n_phase_encode_lines,
            "tr_ms": GRID_READOUT_CONFIG.tr_ms,
            "te_ms": GRID_READOUT_CONFIG.te_ms,
            "flip_angle_deg": GRID_READOUT_CONFIG.flip_angle_deg,
        },
        "evaluation": {
            "normal_myo_mean_au": best_row["normal_myo_mean_au"],
            "edema_mean_au": best_row["edema_mean_au"],
            "edema_normal_abs_difference_au": best_row[
                "edema_normal_abs_difference_au"
            ],
            "fat_mean_au": best_row["fat_mean_au"],
            "fat_to_normal_ratio": best_row["fat_to_normal_ratio"],
            "noisy_normal_myo_mean_au": best_row["noisy_normal_myo_mean_au"],
            "noisy_edema_mean_au": best_row["noisy_edema_mean_au"],
            "cnr_edema_normal": best_row["cnr_edema_normal"],
            "center_sample_offset_ms": best_row["center_sample_offset_ms"],
        },
        "noise_model": {
            "type": "independent Gaussian noise in real and imaginary image components",
            "sigma_component_au": NOISE_SIGMA_COMPONENT_AU,
            "seed": NOISE_SEED,
            "cnr_denominator": "standard deviation of each complex noise component",
        },
        "results_csv": str(SUMMARY_CSV_PATH.relative_to(PROJECT_ROOT)),
        "comparison_figure": str(
            COMPARISON_FIGURE_PATH.relative_to(PROJECT_ROOT)
        ),
        "grid_results": rows,
    }
    with OPTIMIZED_CONFIG_PATH.open("w", encoding="utf-8") as output:
        json.dump(optimized_configuration, output, indent=2)
        output.write("\n")

    print("\nGrid search complete.")
    print(
        f"Selected TEprep={best_row['te_prep_ms']:g} ms "
        f"(TI_fat={best_row['ti_fat_ms']:.3f} ms, "
        f"TI_fill={best_row['ti_fill_ms']:.3f} ms)"
    )
    print(
        f"S={best_row['edema_normal_abs_difference_au']:.6f} a.u.; "
        f"fat/normal={best_row['fat_to_normal_ratio']:.4f}; "
        f"CNR={best_row['cnr_edema_normal']:.3f}"
    )
    print(
        f"Noise model: complex Gaussian sigma="
        f"{NOISE_SIGMA_COMPONENT_AU:.3f} a.u./component, seed={NOISE_SEED}"
    )
    for path in (
        SUMMARY_CSV_PATH,
        OPTIMIZED_CONFIG_PATH,
        COMPARISON_FIGURE_PATH,
    ):
        print(f"Saved {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
