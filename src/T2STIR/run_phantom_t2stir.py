"""Run Phase 4 preparations on the full Phase 2 phantom and save outputs."""

import argparse
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.T2STIR import (  # noqa: E402
    DEFAULT_B1_MAX_MT,
    DEFAULT_N_LINES_BEFORE_CENTER,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_PHANTOM_PARTICLES_PATH,
    DEFAULT_R_LFA,
    DEFAULT_SPOILER_DURATION_MS,
    DEFAULT_TE_PREP_MS,
    DEFAULT_TR_BSSFP_MS,
    LABEL_EDEMA,
    LABEL_FAT,
    LABEL_LV_BLOOD,
    LABEL_NORMAL_MYO,
    PROJECT_ROOT,
    build_t2stir_waveforms,
    load_phantom_particles,
    run_t2stir_preparation,
    save_prepared_particles,
)


_TISSUE_ORDER = (
    (LABEL_LV_BLOOD, "lv_blood"),
    (LABEL_NORMAL_MYO, "normal_myo"),
    (LABEL_EDEMA, "edema"),
    (LABEL_FAT, "fat"),
)
_CARDIAC_PHANTOM_PATH = (
    DEFAULT_PHANTOM_PARTICLES_PATH.parent / "cardiac_2d_phantom.npz"
)


def _load_spatial_grid(particles: dict[str, np.ndarray]):
    if not _CARDIAC_PHANTOM_PATH.is_file():
        raise FileNotFoundError(
            f"Could not find cardiac phantom grid: {_CARDIAC_PHANTOM_PATH}"
        )
    with np.load(_CARDIAC_PHANTOM_PATH) as archive:
        required = ("tissue_labels", "X_m", "Y_m")
        missing = set(required).difference(archive.files)
        if missing:
            raise KeyError(
                f"Missing arrays in cardiac phantom grid: {sorted(missing)}"
            )
        tissue_labels = np.asarray(archive["tissue_labels"], dtype=np.uint8)
        x_m = np.asarray(archive["X_m"], dtype=np.float32)
        y_m = np.asarray(archive["Y_m"], dtype=np.float32)

    if (
        tissue_labels.ndim != 2
        or x_m.shape != tissue_labels.shape
        or y_m.shape != tissue_labels.shape
    ):
        raise ValueError("Cardiac grid labels and coordinates must share a 2D shape.")
    mask = tissue_labels != 0
    if int(np.count_nonzero(mask)) != particles["tissue_labels"].size:
        raise ValueError(
            "The cardiac grid mask does not match the particle array length."
        )
    if not np.array_equal(
        tissue_labels[mask], particles["tissue_labels"]
    ):
        raise ValueError(
            "Particle labels do not match row-major non-background grid order."
        )
    particle_xy = particles["initial_position"][:, :2]
    grid_xy = np.column_stack((x_m[mask], y_m[mask]))
    if not np.allclose(particle_xy, grid_xy, rtol=0.0, atol=1e-7):
        raise ValueError(
            "Particle coordinates do not match row-major cardiac grid coordinates."
        )
    return tissue_labels, mask, x_m, y_m


def _masked_map(
    particle_values: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    values = np.asarray(particle_values)
    if values.shape != (int(np.count_nonzero(mask)),):
        raise ValueError("Particle values must have one scalar per masked grid cell.")
    result = np.zeros(mask.shape, dtype=np.float32)
    result[mask] = values.astype(np.float32, copy=False)
    return result


def _print_summary(name: str, result) -> None:
    stats = result.tissue_stats
    normal = abs(stats["normal_myo"].mz_mean)
    edema = abs(stats["edema"].mz_mean)
    ratio = edema / max(normal, 1e-12)
    print(
        f"\n{name}: elapsed={result.elapsed_seconds:.2f} s, "
        f"TEprep={result.waveforms.te_prep_ms:.2f} ms, "
        f"wait={result.waveforms.wait_duration_ms:.2f} ms, "
        f"TI_fat={result.waveforms.timing_plan.ti_fat_ms:.2f} ms, "
        f"TI_fill={result.waveforms.timing_plan.ti_fill_ms:.2f} ms"
    )
    print(
        f"{'Tissue':<14} {'count':>7} {'mean Mz':>12} "
        f"{'mean |Mz|':>12} {'mean |Mxy|':>13} {'coherent Mxy':>14}"
    )
    for _, tissue_name in _TISSUE_ORDER:
        tissue = stats[tissue_name]
        print(
            f"{tissue_name:<14} {tissue.count:7d} {tissue.mz_mean:12.6f} "
            f"{tissue.mz_abs_mean:12.6f} {tissue.mxy_mean:13.6f} "
            f"{tissue.mean_mxy_vec_mag:14.6f}"
        )
    print(f"|edema Mz| / |normal Mz| contrast ratio: {ratio:.4f}")


def _save_waveform_figure(output_path: Path, te_prep_ms: float) -> None:
    sequence = build_t2stir_waveforms(
        te_prep_ms=te_prep_ms,
        wait_ms=0.0,
        include_spoiler=True,
        compact_delays=False,
    )
    times_ms = 0.5 * (
        sequence.time_grid_ms[:-1] + sequence.time_grid_ms[1:]
    )
    gradient_intervals = 0.5 * (
        sequence.gradient_waveforms_mt_m[0, :-1, :]
        + sequence.gradient_waveforms_mt_m[0, 1:, :]
    )

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(
        times_ms,
        sequence.b1_amp_envelope_mt * 1000.0,
        color="navy",
        linewidth=0.8,
    )
    axes[0].set_ylabel("B1 (uT)")
    axes[1].plot(
        times_ms,
        sequence.freq_offset_khz,
        color="darkorange",
        linewidth=0.8,
    )
    axes[1].set_ylabel("df (kHz)")
    axes[2].plot(
        times_ms,
        gradient_intervals[:, 0],
        color="darkgreen",
        linewidth=0.9,
    )
    axes[2].set_ylabel("Gx (mT/m)")
    axes[2].set_xlabel("Time (ms)")

    stage_colors = {
        "rAHP": "#4c78a8",
        "AFP1": "#f58518",
        "AFP2": "#e45756",
        "AHP": "#72b7b2",
        "spoiler": "#54a24b",
    }
    stage_names = ("rAHP", "AFP1", "AFP2", "AHP", "spoiler")
    for axis in axes:
        for stage in stage_names:
            start_ms, end_ms = sequence.stage_boundaries_ms[stage]
            axis.axvspan(
                start_ms,
                end_ms,
                color=stage_colors[stage],
                alpha=0.08,
                linewidth=0,
            )
        axis.grid(True, alpha=0.2)
    for stage in stage_names:
        start_ms, end_ms = sequence.stage_boundaries_ms[stage]
        if end_ms > start_ms:
            axes[0].text(
                (start_ms + end_ms) / 2.0,
                0.96,
                stage,
                transform=axes[0].get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=8,
            )
    axes[0].set_title("T2STIR preparation waveform (Zhu et al. Fig. 1b)")
    axes[2].set_xlim(0.0, sequence.stage_boundaries_ms["spoiler"][1])
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _save_phantom_figure(
    output_path: Path,
    mask: np.ndarray,
    x_m: np.ndarray,
    y_m: np.ndarray,
    t2p_result,
    t2stir_fatnull_result,
) -> None:
    t2p_mz = np.abs(t2p_result.final_magnetization[:, 2].real)
    t2stir_mz = t2stir_fatnull_result.final_magnetization[:, 2].real
    t2stir_mxy = np.abs(t2stir_fatnull_result.final_magnetization[:, 0])
    maps = (
        (
            "T2p |Mz|",
            _masked_map(t2p_mz, mask),
            "magma",
            0.0,
            1.0,
        ),
        (
            "T2STIR Mz at TI_fat",
            _masked_map(t2stir_mz, mask),
            "coolwarm",
            -1.0,
            1.0,
        ),
        (
            "T2STIR |Mz| at TI_fat",
            _masked_map(np.abs(t2stir_mz), mask),
            "magma",
            0.0,
            1.0,
        ),
        (
            "T2STIR |Mxy| after spoiler",
            _masked_map(t2stir_mxy, mask),
            "viridis",
            0.0,
            max(0.02, float(np.max(t2stir_mxy))),
        ),
    )
    extent = (
        float(np.min(x_m) * 1000.0),
        float(np.max(x_m) * 1000.0),
        float(np.min(y_m) * 1000.0),
        float(np.max(y_m) * 1000.0),
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), constrained_layout=True)
    for axis, (title, values, cmap, vmin, vmax) in zip(axes.flat, maps):
        image = axis.imshow(
            values,
            origin="lower",
            interpolation="nearest",
            extent=extent,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )
        axis.set_title(title)
        axis.set_xlabel("x (mm)")
        axis.set_ylabel("y (mm)")
        fig.colorbar(image, ax=axis, shrink=0.82)
    fig.suptitle("Phase 4 preparation on the Phase 2 cardiac phantom")
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulate Phase 4 T2STIR and T2p preparations."
    )
    parser.add_argument(
        "--te-prep",
        type=float,
        default=DEFAULT_TE_PREP_MS,
        help="Preparation echo time in ms.",
    )
    parser.add_argument(
        "--n-lines",
        type=int,
        default=DEFAULT_N_LINES_BEFORE_CENTER,
        help="Number of phase-encode lines before k-space center.",
    )
    parser.add_argument(
        "--r-lfa",
        type=int,
        default=DEFAULT_R_LFA,
        help="Number of bSSFP linear-flip-angle preparation pulses.",
    )
    parser.add_argument(
        "--tr-bssfp",
        type=float,
        default=DEFAULT_TR_BSSFP_MS,
        help="bSSFP repetition time in ms.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    particles = load_phantom_particles(DEFAULT_PHANTOM_PARTICLES_PATH)
    grid_labels, mask, x_m, y_m = _load_spatial_grid(particles)
    print(
        f"Loaded full Phase 2 phantom: {particles['T1'].size:,} particles "
        f"on a {grid_labels.shape[0]}x{grid_labels.shape[1]} grid."
    )
    print(
        f"Pulse defaults: xi={3.0:.1f}, tan(kappa)={5.0:.1f}, "
        f"B1max={DEFAULT_B1_MAX_MT:.3f} mT."
    )

    common = {
        "particles": particles,
        "te_prep_ms": args.te_prep,
        "include_spoiler": True,
        "spoiler_duration_ms": DEFAULT_SPOILER_DURATION_MS,
        "compact_delays": True,
        "batch_size": 2048,
        "r_lfa": args.r_lfa,
        "n_lines_before_center": args.n_lines,
        "tr_bssfp_ms": args.tr_bssfp,
    }
    t2stir_fatnull = run_t2stir_preparation(
        **common,
        mode="T2STIR",
        wait_ms=None,
        use_ti_fill=False,
    )
    t2stir_tifill = run_t2stir_preparation(
        **common,
        mode="T2STIR",
        wait_ms=None,
        use_ti_fill=True,
    )
    t2stir_baseline = run_t2stir_preparation(
        **common,
        mode="T2STIR",
        wait_ms=0.0,
    )
    t2p = run_t2stir_preparation(
        **common,
        mode="T2p",
        wait_ms=0.0,
    )

    _print_summary("T2STIR at TI_fat (standalone fat-null state)", t2stir_fatnull)
    _print_summary("T2STIR at TI_fill (Phase 5/6 handoff)", t2stir_tifill)
    _print_summary("T2STIR baseline (no post-preparation wait)", t2stir_baseline)
    _print_summary("T2p baseline (no post-preparation wait)", t2p)

    fatnull_path = save_prepared_particles(
        t2stir_fatnull, DEFAULT_OUTPUT_DIR / "t2stir_prepared_tifull.npz"
    )
    tifill_path = save_prepared_particles(
        t2stir_tifill, DEFAULT_OUTPUT_DIR / "t2stir_prepared_tifill.npz"
    )
    t2stir_baseline_path = save_prepared_particles(
        t2stir_baseline, DEFAULT_OUTPUT_DIR / "t2stir_prepared_baseline.npz"
    )
    t2p_path = save_prepared_particles(
        t2p, DEFAULT_OUTPUT_DIR / "t2p_prepared_baseline.npz"
    )
    waveform_figure = DEFAULT_OUTPUT_DIR / "fig1b_t2stir_waveforms.png"
    phantom_figure = DEFAULT_OUTPUT_DIR / "phantom_t2stir_maps.png"
    _save_waveform_figure(waveform_figure, args.te_prep)
    _save_phantom_figure(
        phantom_figure,
        mask,
        x_m,
        y_m,
        t2p,
        t2stir_fatnull,
    )
    print("\nSaved outputs:")
    for path in (
        fatnull_path,
        tifill_path,
        t2stir_baseline_path,
        t2p_path,
        waveform_figure,
        phantom_figure,
    ):
        print(path.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
