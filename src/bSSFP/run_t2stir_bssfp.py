"""Run the Phase 5 T2STIR-prepared bSSFP readout and save its outputs."""

from .config import (
    DEFAULT_CONFIG,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_PREPARED_PARTICLES_PATH,
    PROJECT_ROOT,
)
from .readout import (
    run_bssfp_readout,
    save_overview_figure,
    save_result,
    save_timing_figure,
)


def main() -> None:
    result = run_bssfp_readout(
        npz_path=DEFAULT_PREPARED_PARTICLES_PATH,
        config=DEFAULT_CONFIG,
    )
    result_path = save_result(
        result, DEFAULT_OUTPUT_DIR / "t2stir_bssfp_readout.npz"
    )
    figure_path = save_overview_figure(
        result, DEFAULT_OUTPUT_DIR / "t2stir_bssfp_overview.png"
    )
    timing_path = save_timing_figure(
        result, DEFAULT_OUTPUT_DIR / "t2stir_bssfp_timing.png"
    )
    print(
        f"Particles read from: "
        f"{DEFAULT_PREPARED_PARTICLES_PATH.relative_to(PROJECT_ROOT)}"
    )
    print(f"Image matrix: {result.config.n_readout_samples} x "
          f"{result.config.n_phase_encode_lines}")
    print(f"Center sample: {result.center_sample_time_ms:.3f} ms after T2STIR "
          f"preparation (TI_fat={result.ti_fat_ms:.3f} ms; "
          f"offset={result.center_sample_offset_ms:.3f} ms)")
    print(f"Saved result: {result_path.relative_to(PROJECT_ROOT)}")
    print(f"Saved overview: {figure_path.relative_to(PROJECT_ROOT)}")
    print(f"Saved timing: {timing_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
