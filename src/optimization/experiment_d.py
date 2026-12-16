"""Experiment D: timing, B1/B0, and tissue-parameter robustness."""

from pathlib import Path

import matplotlib
import numpy as np

from src.T2STIR.config import LABEL_EDEMA, LABEL_NORMAL_MYO
from src.T2STIR.timing import compute_ti_fat
from src.bSSFP.config import DEFAULT_PHANTOM_GRID_PATH
from src.optimization.experiment_utils import (
    DATA_DIR,
    FIGURES_DIR,
    evaluate_readout,
    load_particles,
    load_cached_readout,
    load_readout_result,
    make_readout_config,
    run_case,
    run_preparation,
    save_readout_result,
    save_rows,
)
from src.bSSFP.readout import run_bssfp_readout


TE_PREP_MS = 60.0
CSV_PATH = DATA_DIR / "experiment_d_sensitivity.csv"
JSON_PATH = DATA_DIR / "experiment_d_sensitivity.json"
FIGURE_PATH = FIGURES_DIR / "sensitivity_and_robustness.png"


def _record(result, tag: str, experiment: str, **independent_variables):
    result_path = save_readout_result(result, tag)
    metrics = evaluate_readout(
        result,
        noisy_output_path=DATA_DIR / f"{tag}_noise.npz",
    )
    return {
        "experiment": experiment,
        "tag": tag,
        "te_prep_ms": result.te_prep_ms,
        "r_lfa": result.config.n_lfa_pulses,
        "n_lines_before_center": result.config.n_lines_before_center,
        "flip_angle_deg": result.config.flip_angle_deg,
        "ti_fill_ms": result.wait_duration_ms,
        "center_sample_time_ms": result.center_sample_time_ms,
        "center_sample_offset_ms": result.center_sample_offset_ms,
        "result_file": str(result_path.relative_to(DATA_DIR.parent.parent)),
        **independent_variables,
        **metrics,
    }


def _plot(rows: list[dict]) -> None:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    ti_rows = sorted(
        (row for row in rows if row["experiment"] == "D-TI"),
        key=lambda row: row["ti_offset_ms"],
    )
    axes[0].plot(
        [row["ti_fat_target_ms"] for row in ti_rows],
        [row["delta_signal_au"] for row in ti_rows],
        marker="o",
        color="darkorange",
        label="Delta S",
    )
    axes[0].plot(
        [row["ti_fat_target_ms"] for row in ti_rows],
        [row["cnr"] for row in ti_rows],
        marker="s",
        color="royalblue",
        label="CNR",
    )
    axes[0].set_title("(a) TI sensitivity")
    axes[0].set_xlabel("TI_fat target (ms)")
    axes[0].set_ylabel("Signal difference (a.u.) / CNR")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    sensitivity_rows = [
        row
        for row in rows
        if row["experiment"] in {"D-B1", "D-B0"}
    ]
    x_labels = []
    delta_values = []
    colors = []
    for row in sensitivity_rows:
        if row["experiment"] == "D-B1":
            x_labels.append(f"B1 {row['b1_prep_scale']:.1f}")
            colors.append("seagreen")
        else:
            x_labels.append(f"B0 {row['off_resonance_hz']:+g}")
            colors.append("slateblue")
        delta_values.append(row["delta_signal_au"])
    axes[1].bar(x_labels, delta_values, color=colors)
    axes[1].set_title("(b) B1+ / B0 sensitivity")
    axes[1].set_ylabel("Delta S (a.u.)")
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].grid(axis="y", alpha=0.25)

    tissue_rows = [
        row for row in rows if row["experiment"] == "D-tissue"
    ]
    labels = [row["tissue_case"] for row in tissue_rows]
    x = np.arange(len(labels))
    width = 0.36
    axes[2].bar(
        x - width / 2,
        [row["normal_mean_au"] for row in tissue_rows],
        width,
        label="Normal myocardium",
        color="royalblue",
    )
    axes[2].bar(
        x + width / 2,
        [row["edema_mean_au"] for row in tissue_rows],
        width,
        label="Edema",
        color="darkorange",
    )
    axes[2].set_xticks(x, labels, rotation=35, ha="right")
    axes[2].set_title("(c) T1/T2 tissue robustness")
    axes[2].set_ylabel("Mean magnitude signal (a.u.)")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", alpha=0.25)
    for position, row in zip(x, tissue_rows, strict=True):
        axes[2].text(
            position,
            max(row["normal_mean_au"], row["edema_mean_au"]) * 1.04,
            "PASS" if row["edema_gt_normal"] else "FAIL",
            ha="center",
            fontsize=8,
            color="darkgreen" if row["edema_gt_normal"] else "crimson",
        )
    fig.suptitle("Phase 7 sensitivity and tissue robustness")
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _cached_baseline():
    path = (
        Path(__file__).resolve().parents[1]
        / "bSSFP"
        / "phase5_bssfp_outputs"
        / "t2stir_bssfp_64_phase_lines.npz"
    )
    config = make_readout_config(n_lines_before_center=32)
    result = load_readout_result(path, config)
    row = _record(result, "d_baseline_te60_n32", "D-baseline")
    return config, result, row


def run_experiment_d() -> list[dict]:
    particles = load_particles()
    base_config, baseline_result, baseline_row = _cached_baseline()
    rows = [baseline_row]
    base_fill = baseline_result.wait_duration_ms

    prepared_path = DATA_DIR / "prepared_d_baseline_te60_n32.npz"
    if not prepared_path.is_file():
        prepared_path = run_preparation(
            particles,
            TE_PREP_MS,
            base_config,
            output_path=prepared_path,
        )

    for offset_ms in (-10.0, 0.0, 10.0):
        tag = f"d_ti_offset_{offset_ms:+g}_n32"
        if offset_ms == 0.0:
            result = baseline_result
        else:
            result = load_cached_readout(
                tag,
                base_config,
                te_prep_ms=TE_PREP_MS,
                mode="T2STIR",
                wait_duration_ms=base_fill + offset_ms,
            )
            if result is None:
                result = run_bssfp_readout(
                    npz_path=prepared_path,
                    phantom_path=DEFAULT_PHANTOM_GRID_PATH,
                    config=base_config,
                    ti_fill_override_ms=base_fill + offset_ms,
                )
        rows.append(
            _record(
                result,
                tag,
                "D-TI",
                ti_offset_ms=offset_ms,
                ti_fat_target_ms=compute_ti_fat(TE_PREP_MS) + offset_ms,
            )
        )

    for b1_scale in (0.8, 1.0, 1.2):
        tag = f"d_b1_{b1_scale:g}_n32"
        if b1_scale == 1.0:
            result = baseline_result
        else:
            _, result = run_case(
                particles,
                TE_PREP_MS,
                base_config,
                tag=tag,
                b1_scale=b1_scale,
            )
        rows.append(
            _record(
                result,
                tag,
                "D-B1",
                b1_prep_scale=b1_scale,
            )
        )

    for offset_hz in (-20.0, -10.0, 0.0, 10.0, 20.0):
        tag = f"d_b0_{offset_hz:+g}_n32"
        if offset_hz == 0.0:
            result = baseline_result
        else:
            config = make_readout_config(
                n_lines_before_center=32,
                off_resonance_hz=offset_hz,
            )
            _, result = run_case(
                particles,
                TE_PREP_MS,
                config,
                tag=tag,
            )
        rows.append(
            _record(
                result,
                tag,
                "D-B0",
                off_resonance_hz=offset_hz,
            )
        )

    tissue_cases = (
        ("nominal", 1.0, 1.0, 1.0, 1.0),
        ("both_minus10", 0.9, 0.9, 0.9, 0.9),
        ("both_plus10", 1.1, 1.1, 1.1, 1.1),
        ("narrowing_worst", 1.1, 1.1, 0.9, 0.9),
    )
    for case, normal_t1, normal_t2, edema_t1, edema_t2 in tissue_cases:
        tag = f"d_tissue_{case}_n32"
        if case == "nominal":
            result = baseline_result
        else:
            tissue_particles = {
                key: value.copy() for key, value in particles.items()
            }
            labels = tissue_particles["tissue_labels"]
            normal_mask = labels == LABEL_NORMAL_MYO
            edema_mask = labels == LABEL_EDEMA
            tissue_particles["T1"][normal_mask] *= normal_t1
            tissue_particles["T2"][normal_mask] *= normal_t2
            tissue_particles["T1"][edema_mask] *= edema_t1
            tissue_particles["T2"][edema_mask] *= edema_t2
            _, result = run_case(
                particles,
                TE_PREP_MS,
                base_config,
                tag=tag,
                preparation_particles=tissue_particles,
            )
        row = _record(
            result,
            tag,
            "D-tissue",
            tissue_case=case,
            normal_t1_scale=normal_t1,
            normal_t2_scale=normal_t2,
            edema_t1_scale=edema_t1,
            edema_t2_scale=edema_t2,
        )
        row["edema_gt_normal"] = row["edema_mean_au"] > row["normal_mean_au"]
        rows.append(row)

    save_rows(rows, CSV_PATH, JSON_PATH)
    _plot(rows)
    return rows


def main() -> None:
    rows = run_experiment_d()
    print("Experiment D: Sensitivity and Robustness")
    print(
        f"{'Experiment':<10} {'Case':<19} {'TI/B1/B0':>10} "
        f"{'Normal':>10} {'Edema':>10} {'DeltaS':>10} "
        f"{'Ratio':>9} {'CNR':>9} {'Ed>Norm':>8}"
    )
    for row in rows:
        value = row.get(
            "ti_offset_ms",
            row.get("b1_prep_scale", row.get("off_resonance_hz", "")),
        )
        print(
            f"{row['experiment']:<10} "
            f"{row.get('tissue_case', row['tag']):<19} {str(value):>10} "
            f"{row['normal_mean_au']:>10.5f} {row['edema_mean_au']:>10.5f} "
            f"{row['delta_signal_au']:>10.5f} "
            f"{row['contrast_ratio']:>9.4f} {row['cnr']:>9.3f} "
            f"{str(row.get('edema_gt_normal', '')):>8}"
        )
    tissue_rows = [row for row in rows if row["experiment"] == "D-tissue"]
    print(
        "Edema > normal across tissue-robustness cases: "
        f"{all(row['edema_gt_normal'] for row in tissue_rows)}"
    )
    print(f"Saved {CSV_PATH}, {JSON_PATH}, {FIGURE_PATH}")


if __name__ == "__main__":
    main()
