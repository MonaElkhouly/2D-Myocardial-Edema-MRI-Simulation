"""Run the Phase 2 phantom through T2STIR preparation and bSSFP readout.

Run from the repository root with:
    .\\.venv311\\Scripts\\python.exe .\\src\\full_sequence_pipeline.py
"""

import csv
from pathlib import Path
import sys
from time import perf_counter
from typing import TypedDict

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.T2STIR.config import (  # noqa: E402
    DEFAULT_PHANTOM_PARTICLES_PATH,
    DEFAULT_TE_PREP_MS,
    TISSUE_NAMES,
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
    compute_tissue_contrast_ratios,
    run_bssfp_readout,
    save_overview_figure,
    save_result,
    save_timing_figure,
)


OUTPUT_DIR = PROJECT_ROOT / "src" / "phase6_outputs"


class TissueSignalRow(TypedDict):
    tissue: str
    label: int
    pixel_count: int
    mean_magnitude_au: float
    std_magnitude_au: float
    ratio_to_normal_myo: float
    expected_qualitative_trend: str
    trend_matches: bool | None


def _tissue_signal_rows(result: BSSFPReadoutResult) -> list[TissueSignalRow]:
    labels = np.asarray(result.tissue_labels, dtype=np.uint8)
    image = np.asarray(result.image_magnitude, dtype=np.float64)
    if image.shape != labels.shape:
        raise ValueError("Reconstructed image and tissue labels must have matching shapes.")

    means: dict[int, float] = {}
    stds: dict[int, float] = {}
    counts: dict[int, int] = {}
    for label in np.unique(labels):
        mask = labels == label
        means[int(label)] = float(np.mean(image[mask]))
        stds[int(label)] = float(np.std(image[mask]))
        counts[int(label)] = int(np.count_nonzero(mask))

    required_labels = (2, 3, 4)
    missing = [label for label in required_labels if counts.get(label, 0) == 0]
    if missing:
        raise ValueError(f"Readout grid is missing required tissue labels: {missing}")
    normal_mean = means[2]
    if normal_mean <= 0.0:
        raise ValueError("Normal-myocardium mean signal must be positive.")

    expected_trends = {
        2: "reference",
        3: "higher than normal myocardium",
        4: "suppressed relative to normal myocardium",
    }
    trend_matches = {
        2: True,
        3: means[3] > normal_mean,
        4: means[4] < normal_mean,
    }
    rows: list[TissueSignalRow] = []
    for label in sorted(means):
        rows.append(
            {
                "tissue": TISSUE_NAMES.get(label, f"label_{label}"),
                "label": label,
                "pixel_count": counts[label],
                "mean_magnitude_au": means[label],
                "std_magnitude_au": stds[label],
                "ratio_to_normal_myo": means[label] / normal_mean,
                "expected_qualitative_trend": expected_trends.get(label, ""),
                "trend_matches": trend_matches.get(label),
            }
        )
    return rows


def _save_tissue_report(rows: list[TissueSignalRow], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as report:
        writer = csv.DictWriter(report, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    particles = load_phantom_particles(DEFAULT_PHANTOM_PARTICLES_PATH)
    print(f"Loaded Phase 2 phantom: {particles['T1'].size:,} particles")
    print(
        f"Running T2STIR preparation: TEprep={DEFAULT_TE_PREP_MS:g} ms, "
        "zero-wait baseline"
    )

    prep_start = perf_counter()
    prepared = run_t2stir_preparation(
        particles=particles,
        te_prep_ms=DEFAULT_TE_PREP_MS,
        mode="T2STIR",
        wait_ms=0.0,
        use_ti_fill=False,
        include_spoiler=True,
        r_lfa=DEFAULT_CONFIG.n_lfa_pulses,
        n_lines_before_center=DEFAULT_CONFIG.n_lines_before_center,
        tr_bssfp_ms=DEFAULT_CONFIG.tr_ms,
        device=DEFAULT_CONFIG.device,
        batch_size=DEFAULT_CONFIG.batch_size,
    )
    prep_seconds = perf_counter() - prep_start

    prepared_path = save_prepared_particles(
        prepared, OUTPUT_DIR / "phase6_t2stir_prepared_particles.npz"
    )
    print(
        f"Preparation complete in {prep_seconds:.1f} s; "
        f"TI_fat={prepared.waveforms.timing_plan.ti_fat_ms:.3f} ms"
    )

    print("Running bSSFP LFA catalysis, readout, and image reconstruction")
    readout_start = perf_counter()
    result = run_bssfp_readout(
        npz_path=prepared_path,
        phantom_path=DEFAULT_PHANTOM_GRID_PATH,
        config=DEFAULT_CONFIG,
    )
    readout_seconds = perf_counter() - readout_start

    result_path = save_result(result, OUTPUT_DIR / "phase6_t2stir_bssfp.npz")
    overview_path = save_overview_figure(
        result, OUTPUT_DIR / "phase6_t2stir_bssfp_overview.png"
    )
    timing_path = save_timing_figure(
        result, OUTPUT_DIR / "phase6_t2stir_bssfp_timing.png"
    )
    rows = _tissue_signal_rows(result)
    report_path = _save_tissue_report(rows, OUTPUT_DIR / "phase6_tissue_signals.csv")
    ratios = compute_tissue_contrast_ratios(result)

    print(
        f"Readout complete in {readout_seconds:.1f} s; "
        f"image matrix={result.image_magnitude.shape[1]} x "
        f"{result.image_magnitude.shape[0]}"
    )
    print(
        f"K-space center: {result.center_sample_time_ms:.3f} ms after preparation "
        f"(offset from nominal TI_fat: {result.center_sample_offset_ms:.3f} ms)"
    )
    print("\nMean reconstructed magnitude by tissue (a.u.):")
    print(f"{'Tissue':<20} {'Pixels':>8} {'Mean':>12} {'SD':>12} {'/ normal':>12}")
    for row in rows:
        print(
            f"{row['tissue']:<20} {row['pixel_count']:>8,d} "
            f"{row['mean_magnitude_au']:>12.6f} "
            f"{row['std_magnitude_au']:>12.6f} "
            f"{row['ratio_to_normal_myo']:>12.4f}"
        )

    print("\nQualitative trend checks (directional, not quantitative literature validation):")
    for label in (3, 4):
        row = next(item for item in rows if item["label"] == label)
        status = "MATCH" if row["trend_matches"] else "DOES NOT MATCH"
        print(
            f"{row['tissue']}: {status} expected trend "
            f"({row['expected_qualitative_trend']})"
        )
    print(
        "Edema / normal-myocardium ratio: "
        f"{ratios['Edema / normal myocardium']:.4f}"
    )
    print(f"Fat / normal-myocardium ratio: {ratios['Fat / normal myocardium']:.4f}")
    print(
        "Signal values are relative a.u. with normalized M0=1. They are not CNR "
        "and are not directly comparable to measured literature values because "
        "this model has no coil sensitivity, noise, motion, or patient data."
    )
    print("\nSaved Phase 6 outputs:")
    for path in (prepared_path, result_path, overview_path, timing_path, report_path):
        print(f"  {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
