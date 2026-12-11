"""Run a T2STIR bSSFP comparison across phase-encode resolutions."""

from dataclasses import replace

from .config import DEFAULT_CONFIG, DEFAULT_OUTPUT_DIR, PROJECT_ROOT
from .readout import (
    run_bssfp_readout,
    save_phase_line_contrast_figure,
    save_phase_line_comparison_figure,
    save_result,
)


PHASE_ENCODE_LINE_COUNTS = (44, 64, 76)


def main() -> None:
    results = []
    for line_count in PHASE_ENCODE_LINE_COUNTS:
        config = replace(
            DEFAULT_CONFIG,
            n_phase_encode_lines=line_count,
            n_lines_before_center=line_count // 2,
        )
        result = run_bssfp_readout(config=config)
        result_path = save_result(
            result,
            DEFAULT_OUTPUT_DIR
            / f"t2stir_bssfp_{line_count}_phase_lines.npz",
        )
        results.append(result)
        print(
            f"{line_count} phase lines: "
            f"TI_fill={result.wait_duration_ms:.3f} ms, "
            f"center={result.center_sample_time_ms:.3f} ms, "
            f"saved={result_path.relative_to(PROJECT_ROOT)}"
        )

    comparison_path = save_phase_line_comparison_figure(
        results,
        DEFAULT_OUTPUT_DIR / "t2stir_bssfp_line_count_comparison.png",
    )
    contrast_path = save_phase_line_contrast_figure(
        results,
        DEFAULT_OUTPUT_DIR / "t2stir_bssfp_line_count_contrast.png",
    )
    print(f"Saved comparison: {comparison_path.relative_to(PROJECT_ROOT)}")
    print(f"Saved contrast: {contrast_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
