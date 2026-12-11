"""Run matched T2STIR and T2p bSSFP readouts and save comparison outputs."""

from .config import (
    DEFAULT_CONFIG,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_PREPARED_PARTICLES_PATH,
    DEFAULT_T2P_PREPARED_PARTICLES_PATH,
    PROJECT_ROOT,
)
from .readout import (
    run_bssfp_readout,
    save_comparison_figure,
    save_overview_figure,
    save_result,
    save_timing_figure,
)


def main() -> None:
    t2stir_result = run_bssfp_readout(
        npz_path=DEFAULT_PREPARED_PARTICLES_PATH,
        config=DEFAULT_CONFIG,
    )
    t2p_result = run_bssfp_readout(
        npz_path=DEFAULT_T2P_PREPARED_PARTICLES_PATH,
        config=DEFAULT_CONFIG,
    )
    t2stir_result_path = save_result(
        t2stir_result, DEFAULT_OUTPUT_DIR / "t2stir_bssfp_readout.npz"
    )
    t2p_result_path = save_result(
        t2p_result, DEFAULT_OUTPUT_DIR / "t2p_bssfp_readout.npz"
    )
    overview_path = save_overview_figure(
        t2stir_result, DEFAULT_OUTPUT_DIR / "t2stir_bssfp_overview.png"
    )
    timing_path = save_timing_figure(
        t2stir_result, DEFAULT_OUTPUT_DIR / "t2stir_bssfp_timing.png"
    )
    comparison_path = save_comparison_figure(
        t2stir_result,
        t2p_result,
        DEFAULT_OUTPUT_DIR / "t2stir_vs_t2p_bssfp_comparison.png",
    )
    print(
        f"T2STIR particles read from: "
        f"{DEFAULT_PREPARED_PARTICLES_PATH.relative_to(PROJECT_ROOT)}"
    )
    print(
        "T2p particles read from: "
        f"{DEFAULT_T2P_PREPARED_PARTICLES_PATH.relative_to(PROJECT_ROOT)}"
    )
    print(
        f"Image matrix: {DEFAULT_CONFIG.n_readout_samples} x "
        f"{DEFAULT_CONFIG.n_phase_encode_lines}"
    )
    for result in (t2stir_result, t2p_result):
        wait_label = (
            "applied TI_fill"
            if result.mode == "T2STIR"
            else "saved wait"
        )
        print(
            f"{result.mode} center sample: "
            f"{result.center_sample_time_ms:.3f} ms after preparation "
            f"({wait_label}={result.wait_duration_ms:.3f} ms)"
        )
    print(f"Saved T2STIR result: {t2stir_result_path.relative_to(PROJECT_ROOT)}")
    print(f"Saved T2p result: {t2p_result_path.relative_to(PROJECT_ROOT)}")
    print(f"Saved T2STIR overview: {overview_path.relative_to(PROJECT_ROOT)}")
    print(f"Saved timing: {timing_path.relative_to(PROJECT_ROOT)}")
    print(f"Saved comparison: {comparison_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
