"""Experiment C: ablate the bSSFP linear-flip-angle catalysis."""

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

from src.optimization.experiment_utils import (
    DATA_DIR,
    FIGURES_DIR,
    evaluate_readout,
    load_particles,
    load_readout_result,
    make_readout_config,
    run_case,
    save_readout_result,
    save_rows,
)


TE_PREP_MS = 60.0
CSV_PATH = DATA_DIR / "experiment_c_lfa_ablation.csv"
JSON_PATH = DATA_DIR / "experiment_c_lfa_ablation.json"
FIGURE_PATH = FIGURES_DIR / "lfa_ablation.png"


def _row_for_cached(result, tag: str) -> dict[str, Any]:
    result_path = save_readout_result(result, tag)
    metrics = evaluate_readout(
        result,
        noisy_output_path=DATA_DIR / f"{tag}_noise.npz",
    )
    labels = result.tissue_labels
    background = labels == 0
    artifact_mean = (
        float(np.mean(result.image_magnitude[background]))
        if np.any(background)
        else None
    )
    artifact_std = (
        float(np.std(result.image_magnitude[background], ddof=1))
        if np.count_nonzero(background) > 1
        else None
    )
    return {
        "experiment": "C",
        "tag": tag,
        "mode": result.mode,
        "te_prep_ms": result.te_prep_ms,
        "r_lfa": result.config.n_lfa_pulses,
        "n_lines_before_center": result.config.n_lines_before_center,
        "n_phase_encode_lines": result.config.n_phase_encode_lines,
        "tr_ms": result.config.tr_ms,
        "te_ms": result.config.te_ms,
        "flip_angle_deg": result.config.flip_angle_deg,
        "off_resonance_hz": result.config.off_resonance_hz,
        "ti_fat_eq2_ms": result.ti_fat_ms,
        "ti_fill_ms": result.wait_duration_ms,
        "center_sample_time_ms": result.center_sample_time_ms,
        "center_sample_offset_ms": result.center_sample_offset_ms,
        "artifact_background_mean_au": artifact_mean,
        "artifact_background_std_au": artifact_std,
        "result_file": str(result_path.relative_to(DATA_DIR.parent.parent)),
        "noise_file": str(
            (DATA_DIR / f"{tag}_noise.npz").relative_to(DATA_DIR.parent.parent)
        ),
        **metrics,
    }


def _plot(results: dict[int, Any], rows: dict[int, dict[str, Any]]) -> None:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    for axis, r_lfa in zip(axes[0], (0, 10), strict=True):
        image = axis.imshow(
            results[r_lfa].image_magnitude,
            origin="lower",
            cmap="gray",
            interpolation="nearest",
        )
        axis.set_title(f"Reconstructed magnitude, R={r_lfa}")
        axis.set_xlabel("Readout sample")
        axis.set_ylabel("Phase-encode line")
        fig.colorbar(image, ax=axis, shrink=0.8, label="Magnitude (a.u.)")

    tissues = ("normal_mean_au", "edema_mean_au", "fat_mean_au")
    tissue_names = ("Normal myocardium", "Edema", "Fat")
    positions = np.arange(len(tissues))
    width = 0.34
    for offset, r_lfa, color in ((-width / 2, 0, "darkorange"), (width / 2, 10, "royalblue")):
        axes[1, 0].bar(
            positions + offset,
            [rows[r_lfa][key] for key in tissues],
            width,
            color=color,
            label=f"R={r_lfa}",
        )
    axes[1, 0].set_xticks(positions, tissue_names, rotation=15)
    axes[1, 0].set_ylabel("Mean magnitude (a.u.)")
    axes[1, 0].set_title("Tissue signal summary")
    axes[1, 0].legend()
    axes[1, 0].grid(axis="y", alpha=0.25)

    artifact_values = [
        rows[r]["artifact_background_std_au"] or 0.0 for r in (0, 10)
    ]
    axes[1, 1].bar(("R=0", "R=10"), artifact_values, color=("darkorange", "royalblue"))
    axes[1, 1].set_ylabel("Background magnitude SD (a.u.)")
    axes[1, 1].set_title("Background artifact / residual summary")
    axes[1, 1].grid(axis="y", alpha=0.25)
    fig.suptitle("LFA catalysis ablation at TEprep=60 ms, 64 phase lines")
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)


def run_experiment_c() -> list[dict[str, Any]]:
    particles = load_particles()
    outputs: dict[int, Any] = {}
    rows_by_r: dict[int, dict[str, Any]] = {}
    baseline_path = (
        Path(__file__).resolve().parents[1]
        / "bSSFP"
        / "phase5_bssfp_outputs"
        / "t2stir_bssfp_64_phase_lines.npz"
    )
    config_r10 = make_readout_config(n_lines_before_center=32, r_lfa=10)
    result_r10 = load_readout_result(baseline_path, config_r10)
    outputs[10] = result_r10
    rows_by_r[10] = _row_for_cached(result_r10, "c_r10_te60_n32")

    config_r0 = make_readout_config(n_lines_before_center=32, r_lfa=0)
    row_r0, result_r0 = run_case(
        particles,
        TE_PREP_MS,
        config_r0,
        tag="c_r0_te60_n32",
    )
    background_mask = result_r0.tissue_labels == 0
    row_r0["experiment"] = "C"
    row_r0["artifact_background_mean_au"] = (
        float(np.mean(result_r0.image_magnitude[background_mask]))
        if np.any(background_mask)
        else None
    )
    row_r0["artifact_background_std_au"] = (
        float(np.std(result_r0.image_magnitude[background_mask], ddof=1))
        if np.count_nonzero(background_mask) > 1
        else None
    )
    outputs[0] = result_r0
    rows_by_r[0] = row_r0
    rows = [rows_by_r[0], rows_by_r[10]]
    save_rows(rows, CSV_PATH, JSON_PATH)
    _plot(outputs, rows_by_r)
    return rows


def main() -> None:
    rows = run_experiment_c()
    print("Experiment C: LFA Catalysis Ablation")
    print(
        f"{'R':>3} {'TI_fill':>10} {'Normal':>10} {'Edema':>10} "
        f"{'Fat':>10} {'Background SD':>15} {'CNR':>9}"
    )
    for row in rows:
        print(
            f"{row['r_lfa']:>3} {row['ti_fill_ms']:>10.3f} "
            f"{row['normal_mean_au']:>10.5f} {row['edema_mean_au']:>10.5f} "
            f"{row['fat_mean_au']:>10.5f} "
            f"{row['artifact_background_std_au']:>15.5f} {row['cnr']:>9.3f}"
        )
    print(f"Saved {CSV_PATH}, {JSON_PATH}, {FIGURE_PATH}")


if __name__ == "__main__":
    main()
