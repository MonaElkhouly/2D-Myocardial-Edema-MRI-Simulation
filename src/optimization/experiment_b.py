"""Experiment B: simulated fat-null TI and bSSFP flip-angle tuning."""

import json
from pathlib import Path
from typing import Any

import matplotlib

from src.T2STIR.timing import compute_ti_fat
from src.bSSFP.config import DEFAULT_PHANTOM_GRID_PATH
from src.bSSFP.readout import BSSFPReadoutResult, run_bssfp_readout
from src.optimization.experiment_utils import (
    DATA_DIR,
    FIGURES_DIR,
    evaluate_readout,
    load_particles,
    load_cached_readout,
    load_readout_result,
    make_readout_config,
    save_readout_result,
    save_rows,
)


TE_PREP_MS = 60.0
TI_SWEEP_MS = (105.0, 110.0, 115.0, 120.0, 125.0, 130.0, 135.0)
FLIP_SWEEP_DEG = (40.0, 50.0, 60.0, 70.0, 80.0)
OPTIMIZED_TE_TI_OFFSETS_MS = (-15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0)
CSV_TI_PATH = DATA_DIR / "experiment_b_ti_sweep.csv"
JSON_TI_PATH = DATA_DIR / "experiment_b_ti_sweep.json"
CSV_FLIP_PATH = DATA_DIR / "experiment_b_flip_sweep.csv"
JSON_FLIP_PATH = DATA_DIR / "experiment_b_flip_sweep.json"
CSV_CANDIDATE_TI_PATH = DATA_DIR / "experiment_b_candidate_ti_sweep.csv"
JSON_CANDIDATE_TI_PATH = DATA_DIR / "experiment_b_candidate_ti_sweep.json"
CSV_CANDIDATE_FLIP_PATH = DATA_DIR / "experiment_b_candidate_flip_sweep.csv"
JSON_CANDIDATE_FLIP_PATH = DATA_DIR / "experiment_b_candidate_flip_sweep.json"
FIGURE_PATH = FIGURES_DIR / "parameter_tuning.png"
OPTIMIZED_CONFIG_PATH = DATA_DIR / "optimized_configuration.json"


def _plot(
    ti_rows: list[dict[str, Any]],
    flip_rows: list[dict[str, Any]],
    analytical_ti_ms: float,
    tuned_ti_ms: float,
) -> None:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    ti_values = [row["requested_ti_fat_ms"] for row in ti_rows]
    for key, label, color in (
        ("fat_mean_au", "Fat", "seagreen"),
        ("edema_mean_au", "Edema", "darkorange"),
        ("normal_mean_au", "Normal myocardium", "royalblue"),
        ("delta_signal_au", "ΔS", "black"),
    ):
        axes[0].plot(
            ti_values,
            [row[key] for row in ti_rows],
            marker="o",
            label=label,
            color=color,
        )
    axes[0].axvline(
        analytical_ti_ms,
        color="gray",
        linestyle="--",
        label=f"Analytical Eq. (2): {analytical_ti_ms:.2f} ms",
    )
    axes[0].axvline(
        tuned_ti_ms,
        color="crimson",
        linestyle=":",
        label=f"Simulated fat minimum: {tuned_ti_ms:.1f} ms",
    )
    axes[0].set_title("(a) Simulated TI_fat tuning")
    axes[0].set_xlabel("Target k-space-center TI (ms)")
    axes[0].set_ylabel("Mean magnitude signal (a.u.)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    flips = [row["flip_angle_deg"] for row in flip_rows]
    angle_axis = axes[1]
    ratio_axis = angle_axis.twinx()
    fat_axis = angle_axis.twinx()
    fat_axis.spines["right"].set_position(("outward", 55))
    line_delta, = angle_axis.plot(
        flips,
        [row["delta_signal_au"] for row in flip_rows],
        marker="o",
        color="darkorange",
        label="ΔS (a.u.)",
    )
    line_ratio, = ratio_axis.plot(
        flips,
        [row["contrast_ratio"] for row in flip_rows],
        marker="s",
        color="royalblue",
        label="Contrast ratio",
    )
    line_fat, = fat_axis.plot(
        flips,
        [row["fat_mean_au"] for row in flip_rows],
        marker="^",
        color="seagreen",
        label="Fat signal (a.u.)",
    )
    angle_axis.set_title("(b) bSSFP flip-angle sweep")
    angle_axis.set_xlabel("bSSFP flip angle (degrees)")
    angle_axis.set_ylabel("ΔS (a.u.)", color="darkorange")
    ratio_axis.set_ylabel("Edema / normal ratio", color="royalblue")
    fat_axis.set_ylabel("Fat signal (a.u.)", color="seagreen")
    angle_axis.grid(alpha=0.25)
    angle_axis.legend(
        (line_delta, line_ratio, line_fat),
        (line_delta.get_label(), line_ratio.get_label(), line_fat.get_label()),
        loc="best",
        fontsize=8,
    )
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _record_result(
    result: BSSFPReadoutResult,
    tag: str,
    *,
    experiment: str,
    requested_ti_fat_ms: float | None = None,
) -> dict[str, Any]:
    result_path = save_readout_result(result, tag)
    metrics = evaluate_readout(
        result,
        noisy_output_path=DATA_DIR / f"{tag}_noise.npz",
    )
    return {
        "experiment": experiment,
        "tag": tag,
        "te_prep_ms": result.te_prep_ms,
        "requested_ti_fat_ms": requested_ti_fat_ms,
        "ti_fat_eq2_ms": result.ti_fat_ms,
        "ti_fill_ms": result.wait_duration_ms,
        "center_sample_time_ms": result.center_sample_time_ms,
        "center_sample_offset_ms": result.center_sample_offset_ms,
        "r_lfa": result.config.n_lfa_pulses,
        "n_lines_before_center": result.config.n_lines_before_center,
        "n_phase_encode_lines": result.config.n_phase_encode_lines,
        "flip_angle_deg": result.config.flip_angle_deg,
        "result_file": str(result_path.relative_to(DATA_DIR.parent.parent)),
        **metrics,
    }


def run_experiment_b(
    experiment_a_rows: list[dict[str, Any]] | None = None,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    if experiment_a_rows is None:
        experiment_a_path = DATA_DIR / "experiment_a_te_prep.json"
        if experiment_a_path.is_file():
            with experiment_a_path.open(encoding="utf-8") as source:
                experiment_a_rows = json.load(source)
        else:
            from src.optimization.experiment_a import run_experiment_a

            experiment_a_rows = run_experiment_a()

    particles = load_particles()
    ti_config = make_readout_config(n_lines_before_center=22)
    prepared_ti = DATA_DIR / "prepared_t2stir_te60_n22_r10.npz"
    if not prepared_ti.is_file():
        from src.optimization.experiment_utils import run_preparation

        prepared_ti = run_preparation(
            particles, TE_PREP_MS, ti_config, output_path=prepared_ti
        )

    ti_rows: list[dict[str, Any]] = []
    for requested_ti_ms in TI_SWEEP_MS:
        ti_fill_ms = (
            requested_ti_ms
            - (ti_config.n_lfa_pulses + ti_config.n_lines_before_center)
            * ti_config.tr_ms
            - ti_config.te_ms
        )
        if ti_fill_ms < 0.0:
            raise ValueError(
                f"TI_fat={requested_ti_ms:g} ms requires a negative TI_fill."
            )
        tag = f"b_ti{requested_ti_ms:g}_n22"
        result = load_cached_readout(
            tag,
            ti_config,
            te_prep_ms=TE_PREP_MS,
            mode="T2STIR",
            wait_duration_ms=ti_fill_ms,
        )
        if result is None:
            result = run_bssfp_readout(
                npz_path=prepared_ti,
                phantom_path=DEFAULT_PHANTOM_GRID_PATH,
                config=ti_config,
                ti_fill_override_ms=ti_fill_ms,
            )
        ti_rows.append(
            _record_result(
                result,
                tag,
                experiment="B-TI",
                requested_ti_fat_ms=requested_ti_ms,
            )
        )

    flip_rows: list[dict[str, Any]] = []
    flip_config_base = make_readout_config(n_lines_before_center=32)
    prepared_flip = DATA_DIR / "prepared_t2stir_te60_n32_r10.npz"
    if not prepared_flip.is_file():
        from src.optimization.experiment_utils import run_preparation

        prepared_flip = run_preparation(
            particles, TE_PREP_MS, flip_config_base, output_path=prepared_flip
        )
    for flip_angle_deg in FLIP_SWEEP_DEG:
        config = make_readout_config(
            n_lines_before_center=32,
            flip_angle_deg=flip_angle_deg,
        )
        tag = f"b_flip{flip_angle_deg:g}_n32"
        baseline_ti_fill = compute_ti_fat(TE_PREP_MS) - (
            config.n_lfa_pulses + config.n_lines_before_center
        ) * config.tr_ms
        result = load_cached_readout(
            tag,
            config,
            te_prep_ms=TE_PREP_MS,
            mode="T2STIR",
            wait_duration_ms=baseline_ti_fill,
        )
        if result is None:
            result = run_bssfp_readout(
                npz_path=prepared_flip,
                phantom_path=DEFAULT_PHANTOM_GRID_PATH,
                config=config,
            )
        flip_rows.append(
            _record_result(
                result,
                tag,
                experiment="B-flip",
            )
        )

    best_te_row = max(
        (
            row
            for row in experiment_a_rows
            if row["mode"] == "T2STIR"
            and row["n_phase_encode_lines"] == 64
            and row["ti_fill_ms"] >= 0.0
        ),
        key=lambda row: row["delta_signal_au"],
    )
    optimized_te_prep_ms = float(best_te_row["te_prep_ms"])
    candidate_config = make_readout_config(n_lines_before_center=32)
    candidate_prepared = DATA_DIR / (
        f"prepared_b_candidate_te{optimized_te_prep_ms:g}_n32_r10.npz"
    )
    if not candidate_prepared.is_file():
        from src.optimization.experiment_utils import run_preparation

        candidate_prepared = run_preparation(
            particles,
            optimized_te_prep_ms,
            candidate_config,
            output_path=candidate_prepared,
        )

    candidate_ti_rows: list[dict[str, Any]] = []
    skipped_candidate_ti_ms: list[float] = []
    optimized_analytical_ti_ms = compute_ti_fat(optimized_te_prep_ms)
    candidate_ti_sweep_ms = tuple(
        optimized_analytical_ti_ms + offset
        for offset in OPTIMIZED_TE_TI_OFFSETS_MS
    )
    for requested_ti_ms in candidate_ti_sweep_ms:
        ti_fill_ms = (
            requested_ti_ms
            - (candidate_config.n_lfa_pulses + candidate_config.n_lines_before_center)
            * candidate_config.tr_ms
            - candidate_config.te_ms
        )
        if ti_fill_ms < 0.0:
            skipped_candidate_ti_ms.append(requested_ti_ms)
            continue
        tag = f"b_candidate_ti{requested_ti_ms:g}_te{optimized_te_prep_ms:g}_n32"
        result = load_cached_readout(
            tag,
            candidate_config,
            te_prep_ms=optimized_te_prep_ms,
            mode="T2STIR",
            wait_duration_ms=ti_fill_ms,
        )
        if result is None:
            result = run_bssfp_readout(
                npz_path=candidate_prepared,
                phantom_path=DEFAULT_PHANTOM_GRID_PATH,
                config=candidate_config,
                ti_fill_override_ms=ti_fill_ms,
            )
        candidate_ti_rows.append(
            _record_result(
                result,
                tag,
                experiment="B-candidate-TI",
                requested_ti_fat_ms=requested_ti_ms,
            )
        )
    best_candidate_ti = min(
        candidate_ti_rows, key=lambda row: row["fat_mean_au"]
    )
    tuned_ti_ms = float(best_candidate_ti["requested_ti_fat_ms"])
    tuned_config = make_readout_config(
        n_lines_before_center=32,
    )
    tuned_ti_fill = (
        tuned_ti_ms
        - (tuned_config.n_lfa_pulses + tuned_config.n_lines_before_center)
        * tuned_config.tr_ms
        - tuned_config.te_ms
    )
    candidate_flip_rows: list[dict[str, Any]] = []
    candidate_flip_results: list[BSSFPReadoutResult] = []
    for flip_angle_deg in FLIP_SWEEP_DEG:
        config = make_readout_config(
            n_lines_before_center=32,
            flip_angle_deg=flip_angle_deg,
        )
        tag = (
            f"b_candidate_flip{flip_angle_deg:g}_te{optimized_te_prep_ms:g}"
            f"_ti{tuned_ti_ms:g}_n32"
        )
        result = load_cached_readout(
            tag,
            config,
            te_prep_ms=optimized_te_prep_ms,
            mode="T2STIR",
            wait_duration_ms=tuned_ti_fill,
        )
        if result is None:
            result = run_bssfp_readout(
                npz_path=candidate_prepared,
                phantom_path=DEFAULT_PHANTOM_GRID_PATH,
                config=config,
                ti_fill_override_ms=tuned_ti_fill,
            )
        candidate_flip_results.append(result)
        candidate_flip_rows.append(
            _record_result(
                result,
                tag,
                experiment="B-candidate-flip",
                requested_ti_fat_ms=tuned_ti_ms,
            )
        )

    tuned_index = max(
        range(len(candidate_flip_rows)),
        key=lambda index: candidate_flip_rows[index]["cnr"],
    )
    tuned_row = candidate_flip_rows[tuned_index]
    tuned_flip_deg = float(tuned_row["flip_angle_deg"])
    tuned_ti_fill = float(tuned_row["ti_fill_ms"])
    tuned_config = make_readout_config(
        n_lines_before_center=32,
        flip_angle_deg=tuned_flip_deg,
    )

    baseline_path = (
        Path(__file__).resolve().parents[1]
        / "bSSFP"
        / "phase5_bssfp_outputs"
        / "t2stir_bssfp_64_phase_lines.npz"
    )
    baseline_config = make_readout_config(n_lines_before_center=32)
    baseline_result = load_readout_result(baseline_path, baseline_config)
    baseline_row = _record_result(
        baseline_result,
        "b_baseline_te60_eq2_flip60_n32",
        experiment="B-baseline",
        requested_ti_fat_ms=baseline_result.ti_fat_ms,
    )
    combined_comparison = {
        "selection_rule": (
            "maximum absolute edema-normal signal difference among valid "
            "64-line T2STIR TEprep cases; then minimum fat signal at that "
            "TEprep; then maximum CNR across the flip-angle sweep"
        ),
        "te_prep_ms": optimized_te_prep_ms,
        "te_prep_selection": best_te_row,
        "analytical_ti_fat_at_optimized_te_prep_ms": optimized_analytical_ti_ms,
        "optimized_te_ti_sweep_offsets_ms": OPTIMIZED_TE_TI_OFFSETS_MS,
        "candidate_ti_values_skipped_negative_ti_fill_ms": skipped_candidate_ti_ms,
        "analytical_ti_fat_eq2_ms": compute_ti_fat(TE_PREP_MS),
        "tuned_ti_fat_ms": tuned_ti_ms,
        "tuned_flip_angle_deg": tuned_flip_deg,
        "candidate_ti_sweep_at_optimized_te_prep": candidate_ti_rows,
        "candidate_flip_sweep_at_optimized_te_prep": candidate_flip_rows,
        "baseline": baseline_row,
        "tuned_candidate": tuned_row,
    }
    config_data = {
        "objective": "TEprep, TI, and bSSFP flip-angle optimization",
        "te_prep_ms": optimized_te_prep_ms,
        "realized_te_prep_ms": optimized_te_prep_ms,
        "mode": "T2STIR",
        "ti_fat_ms": tuned_ti_ms,
        "ti_fill_ms": tuned_ti_fill,
        "spoiler_included": True,
        "readout": {
            "type": "single-shot bSSFP",
            "n_lfa_pulses": tuned_config.n_lfa_pulses,
            "n_lines_before_center": tuned_config.n_lines_before_center,
            "n_phase_encode_lines": tuned_config.n_phase_encode_lines,
            "tr_ms": tuned_config.tr_ms,
            "te_ms": tuned_config.te_ms,
            "flip_angle_deg": tuned_config.flip_angle_deg,
        },
        "evaluation": tuned_row,
        "noise_model": {
            "type": "independent complex Gaussian k-space noise",
            "sigma_image_component_au": 0.05,
            "measured_noise_roi": tuned_row["noise_roi"],
            "measured_noise_std_magnitude_au": tuned_row[
                "measured_noise_std_magnitude_au"
            ],
            "seed": 42,
        },
        "results_csv": "results/data/grid_search.csv",
        "comparison_figure": "results/figures/grid_search.png",
        "grid_results": [tuned_row],
        "baseline_comparison": combined_comparison,
    }
    with OPTIMIZED_CONFIG_PATH.open("w", encoding="utf-8") as output:
        json.dump(config_data, output, indent=2)
        output.write("\n")

    save_rows(ti_rows, CSV_TI_PATH, JSON_TI_PATH)
    save_rows(flip_rows, CSV_FLIP_PATH, JSON_FLIP_PATH)
    save_rows(
        candidate_ti_rows, CSV_CANDIDATE_TI_PATH, JSON_CANDIDATE_TI_PATH
    )
    save_rows(
        candidate_flip_rows,
        CSV_CANDIDATE_FLIP_PATH,
        JSON_CANDIDATE_FLIP_PATH,
    )
    _plot(
        ti_rows,
        flip_rows,
        analytical_ti_ms=compute_ti_fat(TE_PREP_MS),
        tuned_ti_ms=tuned_ti_ms,
    )
    return (
        ti_rows,
        flip_rows,
        combined_comparison,
        candidate_ti_rows,
        candidate_flip_rows,
    )


def main() -> None:
    ti_rows, flip_rows, comparison, candidate_ti_rows, candidate_flip_rows = (
        run_experiment_b()
    )
    for title, rows in (("Experiment B: TI Sweep", ti_rows), ("Experiment B: Flip Sweep", flip_rows)):
        print(f"\n{title}")
        print(
            f"{'Value':>8} {'Fat':>10} {'Normal':>10} {'Edema':>10} "
            f"{'DeltaS':>10} {'Ratio':>9} {'CNR':>9}"
        )
        for row in rows:
            value = (
                row["requested_ti_fat_ms"]
                if row["experiment"] == "B-TI"
                else row["flip_angle_deg"]
            )
            print(
                f"{value:>8.1f} {row['fat_mean_au']:>10.5f} "
                f"{row['normal_mean_au']:>10.5f} {row['edema_mean_au']:>10.5f} "
                f"{row['delta_signal_au']:>10.5f} "
                f"{row['contrast_ratio']:>9.4f} {row['cnr']:>9.3f}"
            )
    print("\nCombined baseline/tuned comparison:")
    print(json.dumps(comparison, indent=2))
    print("\nBest TEprep candidate TI sweep:")
    for row in candidate_ti_rows:
        print(row)
    print("\nBest TEprep candidate flip sweep:")
    for row in candidate_flip_rows:
        print(row)


if __name__ == "__main__":
    main()
