"""Compare baseline, nominal, and tuned T2STIR/T2p configurations."""

from dataclasses import replace
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.T2STIR.config import (  # noqa: E402
    LABEL_EDEMA,
    LABEL_FAT,
    LABEL_LV_BLOOD,
    LABEL_NORMAL_MYO,
)
from src.T2STIR.timing import compute_ti_fat, compute_ti_fill  # noqa: E402
from src.optimization.experiment_utils import (  # noqa: E402
    DATA_DIR,
    FIGURES_DIR,
    NOISE_SEED,
    NOISE_SIGMA_IMAGE_COMPONENT_AU,
    load_particles,
    make_readout_config,
    run_case,
)


TE_PREP_MS = 60.0
FLIP_ANGLE_DEG = 60.0
PHASE_LINES = 64
LINES_BEFORE_CENTER = PHASE_LINES // 2
R_LFA = 10
TR_MS = 2.6
TI_FAT_TUNED_MS = 130.0
PREP_CASES = (
    {
        "key": "baseline_t2p_bssfp",
        "label": "Baseline T2p-bSSFP",
        "mode": "T2p",
        "ti_fat_ms": 0.0,
        "ti_fill_ms": 0.0,
        "tag": "golden_baseline_t2p_te60_flip60_n32",
    },
    {
        "key": "nominal_t2stir_bssfp",
        "label": "Nominal T2STIR-bSSFP",
        "mode": "T2STIR",
        "ti_fat_ms": compute_ti_fat(TE_PREP_MS),
        "ti_fill_ms": compute_ti_fill(
            compute_ti_fat(TE_PREP_MS),
            r_lfa=R_LFA,
            n_lines_before_center=LINES_BEFORE_CENTER,
            tr_ms=TR_MS,
        ),
        "tag": "golden_nominal_t2stir_te60_flip60_n32",
    },
    {
        "key": "optimized_t2stir_bssfp",
        "label": "Optimized T2STIR-bSSFP",
        "mode": "T2STIR",
        "ti_fat_ms": TI_FAT_TUNED_MS,
        "ti_fill_ms": compute_ti_fill(
            TI_FAT_TUNED_MS,
            r_lfa=R_LFA,
            n_lines_before_center=LINES_BEFORE_CENTER,
            tr_ms=TR_MS,
        ),
        "tag": "golden_optimized_t2stir_te60_ti130_flip60_n32",
    },
)


def _mean_signal(image: np.ndarray, labels: np.ndarray, label: int) -> float:
    roi = labels == label
    if not np.any(roi):
        raise ValueError(f"Tissue label {label} has no pixels in the reconstructed image.")
    value = float(np.mean(image[roi]))
    if not np.isfinite(value):
        raise ValueError(f"Signal for tissue label {label} is not finite.")
    return value


def _summarize_result(
    result: Any,
    metrics: dict[str, Any],
    case: dict[str, Any],
) -> dict[str, Any]:
    image = result.image_magnitude
    labels = result.tissue_labels
    normal = _mean_signal(image, labels, LABEL_NORMAL_MYO)
    edema = _mean_signal(image, labels, LABEL_EDEMA)
    fat = _mean_signal(image, labels, LABEL_FAT)
    blood = _mean_signal(image, labels, LABEL_LV_BLOOD)
    if normal <= 0.0:
        raise ValueError("Normal-myocardium mean signal must be positive.")

    return {
        "key": case["key"],
        "configuration": case["label"],
        "mode": case["mode"],
        "te_prep_ms": TE_PREP_MS,
        "ti_fat_ms": (
            float(case["ti_fat_ms"]) if case["mode"] == "T2STIR" else None
        ),
        "ti_fat_eq2_ms": (
            float(result.ti_fat_ms) if case["mode"] == "T2STIR" else None
        ),
        "ti_fill_ms": float(result.wait_duration_ms),
        "flip_angle_deg": FLIP_ANGLE_DEG,
        "phase_encode_lines": PHASE_LINES,
        "lines_before_center": LINES_BEFORE_CENTER,
        "r_lfa": R_LFA,
        "tr_ms": TR_MS,
        "noise_sigma_complex_component_au": NOISE_SIGMA_IMAGE_COMPONENT_AU,
        "noise_seed": NOISE_SEED,
        "S_normal_au": normal,
        "S_edema_au": edema,
        "S_fat_au": fat,
        "S_blood_au": blood,
        "delta_S_au": abs(edema - normal),
        "contrast_ratio": edema / normal,
        "fat_suppression_ratio": fat / normal,
        "CNR_edema_normal": float(metrics["cnr"]),
        "sigma_background_magnitude_au": float(
            metrics["measured_noise_std_magnitude_au"]
        ),
        "noise_roi": metrics["noise_roi"],
        "noise_sigma_kspace_component_au": float(
            metrics["noise_sigma_kspace_component_au"]
        ),
        "result_file": str(
            (DATA_DIR / f"{case['tag']}.npz").relative_to(PROJECT_ROOT)
        ),
        "noise_file": str(
            (DATA_DIR / f"{case['tag']}_noise.npz").relative_to(PROJECT_ROOT)
        ),
    }


def _plot_comparison(results: list[Any], summaries: list[dict[str, Any]]) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figure_path = FIGURES_DIR / "final_optimized_comparison.png"
    figure = plt.figure(figsize=(15, 9), constrained_layout=True)
    grid = GridSpec(2, 3, figure=figure, height_ratios=(1.15, 1.0))
    image_axes = [figure.add_subplot(grid[0, index]) for index in range(3)]
    chart_axis = figure.add_subplot(grid[1, :])

    image_arrays = [result.image_magnitude for result in results]
    vmax = max(float(np.percentile(image, 99.8)) for image in image_arrays)
    image_handles = []
    panel_titles = (
        "(a) Baseline T2p-bSSFP",
        "(b) Nominal T2STIR-bSSFP",
        "(c) Tuned T2STIR-bSSFP",
    )
    for axis, image, title in zip(image_axes, image_arrays, panel_titles, strict=True):
        handle = axis.imshow(
            image,
            origin="lower",
            cmap="gray",
            vmin=0.0,
            vmax=vmax,
            interpolation="nearest",
            aspect="auto",
        )
        image_handles.append(handle)
        axis.set_title(title)
        axis.set_xlabel("Readout sample")
        axis.set_ylabel("Phase-encode line")
    figure.colorbar(
        image_handles[-1],
        ax=image_axes,
        shrink=0.82,
        label="Reconstructed magnitude (a.u.)",
    )

    configurations = [summary["configuration"] for summary in summaries]
    signal_metrics = (
        ("S_normal_au", "Normal myocardium", "#4472C4"),
        ("S_edema_au", "Edema", "#ED7D31"),
        ("S_fat_au", "Fat", "#70AD47"),
    )
    positions = np.arange(len(summaries))
    width = 0.22
    for index, (key, label, color) in enumerate(signal_metrics):
        offset = (index - 1) * width
        chart_axis.bar(
            positions + offset,
            [summary[key] for summary in summaries],
            width,
            color=color,
            label=f"{label} (a.u.)",
        )

    ratio_axis = chart_axis.twinx()
    ratios = [summary["contrast_ratio"] for summary in summaries]
    ratio_axis.plot(
        positions,
        ratios,
        color="#7030A0",
        marker="D",
        linewidth=2,
        label="Contrast ratio (edema / normal)",
    )
    chart_axis.set_xticks(positions, configurations)
    chart_axis.set_ylabel("Mean magnitude signal (a.u.)")
    ratio_axis.set_ylabel("Contrast ratio (unitless)")
    chart_axis.set_title("Tissue signal and edema contrast comparison")
    chart_axis.grid(axis="y", alpha=0.25)
    handles, labels_for_legend = chart_axis.get_legend_handles_labels()
    ratio_handles, ratio_labels = ratio_axis.get_legend_handles_labels()
    chart_axis.legend(
        handles + ratio_handles,
        labels_for_legend + ratio_labels,
        loc="upper left",
        ncols=2,
        frameon=False,
    )

    figure.suptitle(
        "Golden optimized sequence comparison "
        "(TEprep=60 ms, 64 phase lines, flip=60 degrees)"
    )
    figure.savefig(figure_path, dpi=240, bbox_inches="tight")
    plt.close(figure)
    return figure_path


def _print_markdown_table(summaries: list[dict[str, Any]]) -> None:
    columns = (
        ("configuration", "Configuration"),
        ("S_normal_au", "S_normal"),
        ("S_edema_au", "S_edema"),
        ("S_fat_au", "S_fat"),
        ("S_blood_au", "S_blood"),
        ("delta_S_au", "Delta S"),
        ("contrast_ratio", "Contrast ratio"),
        ("fat_suppression_ratio", "Fat/normal"),
        ("CNR_edema_normal", "K-space noise CNR"),
    )
    print("| " + " | ".join(title for _, title in columns) + " |")
    print("| " + " | ".join("---" for _ in columns) + " |")
    for summary in summaries:
        values = []
        for key, _ in columns:
            value = summary[key]
            values.append(value if key == "configuration" else f"{value:.5f}")
        print("| " + " | ".join(values) + " |")


def run_combined_optimized() -> dict[str, Any]:
    particles = load_particles()
    particle_count = int(particles["T1"].size)
    if particle_count != 18599:
        raise ValueError(
            f"Expected the full 18,599-particle phantom; found {particle_count}."
        )

    base_config = make_readout_config(
        n_lines_before_center=LINES_BEFORE_CENTER,
        r_lfa=R_LFA,
        flip_angle_deg=FLIP_ANGLE_DEG,
    )
    config = replace(base_config, tr_ms=TR_MS)
    config.validate()

    results: list[Any] = []
    summaries: list[dict[str, Any]] = []
    for case in PREP_CASES:
        print(
            f"Running {case['label']}: TEprep={TE_PREP_MS:g} ms, "
            f"TI_fat="
            f"{(case['ti_fat_ms'] if case['mode'] == 'T2STIR' else 0):g} ms, "
            f"TI_fill={case['ti_fill_ms']:g} ms"
        )
        row, result = run_case(
            particles,
            TE_PREP_MS,
            config,
            tag=case["tag"],
            mode=case["mode"],
            ti_fill_override_ms=(
                float(case["ti_fill_ms"]) if case["mode"] == "T2STIR" else None
            ),
        )
        if not np.isclose(result.wait_duration_ms, case["ti_fill_ms"], atol=1e-5):
            raise RuntimeError(
                f"{case['label']} simulated TI_fill={result.wait_duration_ms:g} ms; "
                f"expected {case['ti_fill_ms']:g} ms."
            )
        results.append(result)
        summaries.append(_summarize_result(result, row, case))

    figure_path = _plot_comparison(results, summaries)
    summary = {
        "title": "Golden optimized T2STIR-bSSFP configuration comparison",
        "phantom_particle_count": particle_count,
        "noise_model": {
            "domain": "k-space",
            "distribution": "independent Gaussian real and imaginary components",
            "sigma_complex_component_au": NOISE_SIGMA_IMAGE_COMPONENT_AU,
            "seed": NOISE_SEED,
            "cnr_definition": (
                "abs(noisy edema ROI mean - noisy normal ROI mean) / "
                "measured background magnitude SD"
            ),
        },
        "configurations": summaries,
        "figure_file": str(figure_path.relative_to(PROJECT_ROOT)),
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = DATA_DIR / "final_optimized_summary.json"
    with summary_path.open("w", encoding="utf-8") as output:
        json.dump(summary, output, indent=2)
        output.write("\n")

    _print_markdown_table(summaries)
    print(f"\nSaved figure: {figure_path.relative_to(PROJECT_ROOT)}")
    print(f"Saved summary: {summary_path.relative_to(PROJECT_ROOT)}")
    return summary


if __name__ == "__main__":
    run_combined_optimized()
