"""Run the focused Phase 7 experiment suite A-D from the repository root."""

from src.optimization.experiment_a import run_experiment_a
from src.optimization.experiment_b import run_experiment_b
from src.optimization.experiment_c import run_experiment_c
from src.optimization.experiment_d import run_experiment_d


def main() -> None:
    experiment_a_rows = run_experiment_a()
    (
        ti_rows,
        flip_rows,
        comparison,
        candidate_ti_rows,
        candidate_flip_rows,
    ) = run_experiment_b(experiment_a_rows)
    experiment_c_rows = run_experiment_c()
    experiment_d_rows = run_experiment_d()

    print("\nComplete Experiment A summary")
    for row in experiment_a_rows:
        print(
            row["mode"],
            row["n_phase_encode_lines"],
            row["te_prep_ms"],
            row["delta_signal_au"],
            row["contrast_ratio"],
            row["fat_to_normal_ratio"],
            row["cnr"],
        )
    print("\nComplete Experiment B TI summary")
    for row in ti_rows:
        print(
            row["requested_ti_fat_ms"],
            row["fat_mean_au"],
            row["normal_mean_au"],
            row["edema_mean_au"],
            row["delta_signal_au"],
            row["cnr"],
        )
    print("\nComplete Experiment B flip summary")
    for row in flip_rows:
        print(
            row["flip_angle_deg"],
            row["normal_mean_au"],
            row["edema_mean_au"],
            row["fat_mean_au"],
            row["delta_signal_au"],
            row["contrast_ratio"],
            row["cnr"],
        )
    print("\nExperiment B tuned comparison")
    print(comparison)
    print("\nComplete Experiment B optimized-TEprep TI summary")
    for row in candidate_ti_rows:
        print(
            row["te_prep_ms"],
            row["requested_ti_fat_ms"],
            row["fat_mean_au"],
            row["normal_mean_au"],
            row["edema_mean_au"],
            row["delta_signal_au"],
            row["cnr"],
        )
    print("\nComplete Experiment B optimized-TEprep flip summary")
    for row in candidate_flip_rows:
        print(
            row["te_prep_ms"],
            row["requested_ti_fat_ms"],
            row["flip_angle_deg"],
            row["fat_mean_au"],
            row["normal_mean_au"],
            row["edema_mean_au"],
            row["delta_signal_au"],
            row["contrast_ratio"],
            row["cnr"],
        )
    print("\nComplete Experiment C summary")
    for row in experiment_c_rows:
        print(
            row["r_lfa"],
            row["ti_fill_ms"],
            row["normal_mean_au"],
            row["edema_mean_au"],
            row["fat_mean_au"],
            row["artifact_background_std_au"],
            row["cnr"],
        )
    print("\nComplete Experiment D summary")
    for row in experiment_d_rows:
        print(
            row["experiment"],
            row.get("tissue_case", row["tag"]),
            row.get("ti_offset_ms"),
            row.get("b1_prep_scale"),
            row.get("off_resonance_hz"),
            row["normal_mean_au"],
            row["edema_mean_au"],
            row["delta_signal_au"],
            row["contrast_ratio"],
            row["cnr"],
            row.get("edema_gt_normal"),
        )
    print(
        "\nTissue robustness condition Edema > Normal:",
        all(
            row["edema_gt_normal"]
            for row in experiment_d_rows
            if row["experiment"] == "D-tissue"
        ),
    )


if __name__ == "__main__":
    main()
