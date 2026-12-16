"""Experiment A: T2prep sweep for T2STIR and T2p bSSFP."""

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
from src.T2STIR.config import TE_PREP_OPTIMIZATION_GRID_MS
from src.bSSFP.readout import BSSFPReadoutResult


TE_SWEEP_MS = TE_PREP_OPTIMIZATION_GRID_MS
STIR_64_LINE_SWEEP_MS = (40.0, 45.0, 50.0, 55.0, 60.0)
CSV_PATH = DATA_DIR / "grid_search.csv"
JSON_PATH = DATA_DIR / "experiment_a_te_prep.json"
FIGURE_PATH = FIGURES_DIR / "grid_search.png"


def _record_cached_readout(
    result: BSSFPReadoutResult,
    tag: str,
    *,
    experiment: str,
    te_prep_ms: float,
    mode: str,
) -> dict[str, Any]:
    result_path = save_readout_result(result, tag)
    metrics = evaluate_readout(
        result,
        noisy_output_path=DATA_DIR / f"{tag}_noise.npz",
    )
    return {
        "experiment": experiment,
        "tag": tag,
        "mode": mode,
        "te_prep_ms": float(te_prep_ms),
        "r_lfa": result.config.n_lfa_pulses,
        "n_lines_before_center": result.config.n_lines_before_center,
        "n_phase_encode_lines": result.config.n_phase_encode_lines,
        "tr_ms": result.config.tr_ms,
        "te_ms": result.config.te_ms,
        "flip_angle_deg": result.config.flip_angle_deg,
        "ti_fat_eq2_ms": result.ti_fat_ms,
        "ti_fill_ms": result.wait_duration_ms,
        "center_sample_time_ms": result.center_sample_time_ms,
        "center_sample_offset_ms": result.center_sample_offset_ms,
        "prepared_file": "",
        "result_file": str(result_path.relative_to(DATA_DIR.parent.parent)),
        "noise_file": str(
            (DATA_DIR / f"{tag}_noise.npz").relative_to(DATA_DIR.parent.parent)
        ),
        **metrics,
    }


def _load_phase5_result(
    path: Path,
    config,
    te_prep_ms: float,
) -> BSSFPReadoutResult:
    if not path.is_file():
        raise FileNotFoundError(f"Cached phase-encode result not found: {path}")
    result = load_readout_result(path, config)
    if not np.isclose(result.te_prep_ms, te_prep_ms):
        raise ValueError(f"Cached result TEprep does not match: {path}")
    if result.mode != "T2STIR":
        raise ValueError(f"Expected T2STIR cached result: {path}")
    return result


def _plot(rows: list[dict[str, Any]]) -> None:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    series = (
        ("T2STIR-bSSFP · 44 lines", "T2STIR", 44, "royalblue", "-"),
        ("T2p-bSSFP · 44 lines", "T2p", 44, "darkorange", "-"),
        ("T2STIR-bSSFP · 64 lines", "T2STIR", 64, "seagreen", "--"),
    )
    measures = (
        ("delta_signal_au", "ΔS = |S_edema − S_normal| (a.u.)"),
        ("contrast_ratio", "Contrast ratio = S_edema / S_normal"),
        ("cnr", "CNR (measured background magnitude SD)"),
    )
    for axis, (key, ylabel) in zip(axes, measures, strict=True):
        for label, mode, lines, color, style in series:
            selected = sorted(
                (
                    row
                    for row in rows
                    if row["mode"] == mode
                    and row["n_phase_encode_lines"] == lines
                ),
                key=lambda row: row["te_prep_ms"],
            )
            if selected:
                axis.plot(
                    [row["te_prep_ms"] for row in selected],
                    [row[key] for row in selected],
                    marker="o",
                    linestyle=style,
                    color=color,
                    label=label,
                )
        axis.set_xlabel("TEprep (ms)")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
    axes[0].set_title("(a) Edema-normal signal difference")
    axes[1].set_title("(b) Edema-normal contrast ratio")
    axes[2].set_title("(c) K-space-noise CNR")
    axes[0].legend(fontsize=8)
    fig.suptitle("TEprep sweep: T2STIR-bSSFP vs T2p-bSSFP")
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)


def run_experiment_a() -> list[dict[str, Any]]:
    particles = load_particles()
    rows: list[dict[str, Any]] = []
    for te_prep_ms in TE_SWEEP_MS:
        for mode in ("T2STIR", "T2p"):
            config = make_readout_config(n_lines_before_center=22)
            tag = f"a_{mode.lower()}_44_te{te_prep_ms:g}"
            if mode == "T2STIR":
                cached = DATA_DIR / f"teprep_{te_prep_ms:05.1f}_bssfp.npz"
                if cached.is_file():
                    old_result = load_readout_result(cached, config)
                    if old_result.mode != "T2STIR" or not np.isclose(
                        old_result.te_prep_ms, te_prep_ms
                    ):
                        raise ValueError(f"Unexpected cached readout contents: {cached}")
                    row = _record_cached_readout(
                        old_result,
                        tag,
                        experiment="A",
                        te_prep_ms=te_prep_ms,
                        mode=mode,
                    )
                else:
                    row, _ = run_case(
                        particles,
                        te_prep_ms,
                        config,
                        tag=tag,
                        mode=mode,
                    )
                    row["experiment"] = "A"
            else:
                row, _ = run_case(
                    particles,
                    te_prep_ms,
                    config,
                    tag=tag,
                    mode=mode,
                )
                row["experiment"] = "A"
            rows.append(row)

    for te_prep_ms in STIR_64_LINE_SWEEP_MS:
        config = make_readout_config(n_lines_before_center=32)
        tag = f"a_t2stir_64_te{te_prep_ms:g}"
        if np.isclose(te_prep_ms, 60.0):
            cached = (
                Path(__file__).resolve().parents[1]
                / "bSSFP"
                / "phase5_bssfp_outputs"
                / "t2stir_bssfp_64_phase_lines.npz"
            )
            old_result = _load_phase5_result(cached, config, te_prep_ms)
            row = _record_cached_readout(
                old_result,
                tag,
                experiment="A",
                te_prep_ms=te_prep_ms,
                mode="T2STIR",
            )
        else:
            row, _ = run_case(
                particles,
                te_prep_ms,
                config,
                tag=tag,
                mode="T2STIR",
            )
            row["experiment"] = "A"
        rows.append(row)

    save_rows(rows, CSV_PATH, JSON_PATH)
    _plot(rows)
    return rows


def main() -> None:
    rows = run_experiment_a()
    print("Experiment A: TEprep Sweep")
    print(
        f"{'Mode':<13} {'Lines':>5} {'TEprep':>7} {'TI_fill':>9} "
        f"{'DeltaS':>10} {'Ratio':>9} {'Fat/Nrm':>9} {'CNR':>9}"
    )
    for row in rows:
        print(
            f"{row['mode']:<13} {row['n_phase_encode_lines']:>5} "
            f"{row['te_prep_ms']:>7.1f} {row['ti_fill_ms']:>9.3f} "
            f"{row['delta_signal_au']:>10.5f} "
            f"{row['contrast_ratio']:>9.4f} "
            f"{row['fat_to_normal_ratio']:>9.4f} {row['cnr']:>9.3f}"
        )
    print(f"Saved {CSV_PATH}, {JSON_PATH}, {FIGURE_PATH}")


if __name__ == "__main__":
    main()
