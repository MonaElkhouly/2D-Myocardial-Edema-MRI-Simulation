"""Run the Phase 2 phantom through T2STIR preparation and bSSFP readout.

Run from the repository root with:
    .\\.venv311\\Scripts\\python.exe .\\src\\full_sequence_pipeline.py
"""

import csv
<<<<<<< Updated upstream
=======
from dataclasses import asdict, dataclass, replace
import json
import os
>>>>>>> Stashed changes
from pathlib import Path
import sys
from time import perf_counter
from typing import TypedDict

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.T2STIR.config import (  # noqa: E402
    DEFAULT_PHANTOM_PARTICLES_PATH,
    DEFAULT_TE_PREP_MS,
    TISSUE_NAMES,
)
from src.T2STIR.runner import (  # noqa: E402
    load_phantom_particles,
    run_t2stir_preparation,
    save_prepared_particles,
)
from src.bSSFP.config import (  # noqa: E402
    DEFAULT_CONFIG,
    DEFAULT_PHANTOM_GRID_PATH,
)
from src.bSSFP.readout import (  # noqa: E402
    BSSFPReadoutResult,
    compute_tissue_contrast_ratios,
    run_bssfp_readout,
    save_comparison_figure,
    save_overview_figure,
    save_result,
    save_timing_figure,
)
<<<<<<< Updated upstream
=======
from src.optimization.noise import (  # noqa: E402
    add_kspace_noise,
    compute_cnr,
    estimate_noise_std,
)
>>>>>>> Stashed changes


OUTPUT_DIR = PROJECT_ROOT / "src" / "phase6_outputs"


def _repo_relative_path(path: str | Path) -> str:
    return Path(
        os.path.relpath(Path(path).resolve(), PROJECT_ROOT.resolve())
    ).as_posix()


class TissueSignalRow(TypedDict):
    tissue: str
    label: int
    pixel_count: int
    mean_magnitude_au: float
    std_magnitude_au: float
    ratio_to_normal_myo: float
    expected_qualitative_trend: str
    trend_matches: bool | None


<<<<<<< Updated upstream
def _tissue_signal_rows(result: BSSFPReadoutResult) -> list[TissueSignalRow]:
=======
@dataclass(frozen=True)
class FullSequenceConfig:
    """Inputs for one reproducible Phase 6 preparation-bSSFP run.

    Change acquisition settings through ``bssfp_config``. T2STIR derives
    ``TI_fill`` from its LFA count, center-line position, and TR; T2p has no
    T2STIR fat-nulling wait.
    """

    te_prep_ms: float = DEFAULT_TE_PREP_MS
    bssfp_config: BSSFPConfig = DEFAULT_CONFIG
    phantom_particles_path: Path = DEFAULT_PHANTOM_PARTICLES_PATH
    phantom_grid_path: Path = DEFAULT_PHANTOM_GRID_PATH
    output_dir: Path | None = OUTPUT_DIR
    include_spoiler: bool = True
    spoiler_duration_ms: float = DEFAULT_SPOILER_DURATION_MS
    spoiler_grad_mt_m: float = DEFAULT_SPOILER_GRAD_MT_M
    spoiler_axis: str = DEFAULT_SPOILER_AXIS
    dt_ms: float = DEFAULT_DT_MS
    b1_max_mt: float = DEFAULT_B1_MAX_MT
    off_resonance_hz: float = 0.0
    noise_sigma_component_au: float | None = 0.05
    noise_seed: int | None = 42
    preparation_mode: Literal["T2STIR", "T2p"] = "T2STIR"

    @property
    def ti_fat_ms(self) -> float | None:
        """T2STIR fat-nulling time, or None for T2p."""
        if self.preparation_mode == "T2p":
            return None
        return compute_ti_fat(self.te_prep_ms)

    @property
    def ti_fill_ms(self) -> float | None:
        """T2STIR fill delay, or None when using T2p."""
        if self.preparation_mode == "T2p":
            return None
        ti_fat_ms = self.ti_fat_ms
        if ti_fat_ms is None:
            return None
        return compute_ti_fill(
            ti_fat_ms,
            r_lfa=self.bssfp_config.n_lfa_pulses,
            n_lines_before_center=self.bssfp_config.n_lines_before_center,
            tr_ms=self.bssfp_config.tr_ms,
        )

    def validate(self) -> None:
        """Validate sequence, timing, noise, and output settings."""
        if self.preparation_mode not in {"T2STIR", "T2p"}:
            raise ValueError("preparation_mode must be 'T2STIR' or 'T2p'.")
        self.bssfp_config.validate()
        for name, value in (
            ("te_prep_ms", self.te_prep_ms),
            ("dt_ms", self.dt_ms),
            ("b1_max_mt", self.b1_max_mt),
            ("off_resonance_hz", self.off_resonance_hz),
        ):
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite.")
        if self.te_prep_ms < 0.0:
            raise ValueError("te_prep_ms must be non-negative.")
        if self.dt_ms <= 0.0 or self.b1_max_mt <= 0.0:
            raise ValueError("dt_ms and b1_max_mt must be greater than zero.")
        if self.include_spoiler:
            if (
                not np.isfinite(self.spoiler_duration_ms)
                or self.spoiler_duration_ms <= 0.0
            ):
                raise ValueError(
                    "spoiler_duration_ms must be positive and finite when enabled."
                )
            if not np.isfinite(self.spoiler_grad_mt_m):
                raise ValueError("spoiler_grad_mt_m must be finite.")
            if not isinstance(self.spoiler_axis, str) or (
                self.spoiler_axis.lower() not in {"x", "y"}
            ):
                raise ValueError("spoiler_axis must be 'x' or 'y' for this phantom.")
        if self.noise_sigma_component_au is not None:
            if isinstance(self.noise_sigma_component_au, bool) or (
                not np.isfinite(self.noise_sigma_component_au)
                or self.noise_sigma_component_au <= 0.0
            ):
                raise ValueError(
                    "noise_sigma_component_au must be positive and finite, or None."
                )
        if self.noise_seed is not None and (
            isinstance(self.noise_seed, bool)
            or not isinstance(self.noise_seed, int)
        ):
            raise TypeError("noise_seed must be an integer or None.")

        _ = self.ti_fill_ms


@dataclass(frozen=True)
class FullSequenceResult:
    """Metrics and readout from a full Phase 6 run."""

    config: FullSequenceConfig
    readout: BSSFPReadoutResult
    tissue_signals: list[TissueSignalRow]
    contrast_ratios: dict[str, float]
    cnr_edema_normal: float | None
    noise_std_magnitude_au: float | None
    prep_seconds: float
    readout_seconds: float
    output_paths: dict[str, Path]


def _tissue_signal_rows(
    result: BSSFPReadoutResult,
    noisy_image_magnitude: np.ndarray | None = None,
) -> list[TissueSignalRow]:
>>>>>>> Stashed changes
    labels = np.asarray(result.tissue_labels, dtype=np.uint8)
    image = np.asarray(result.image_magnitude, dtype=np.float64)
    if image.shape != labels.shape:
        raise ValueError("Reconstructed image and tissue labels must have matching shapes.")

    means: dict[int, float] = {}
    stds: dict[int, float] = {}
    counts: dict[int, int] = {}
    for label in np.unique(labels):
        mask = labels == label
        means[int(label)] = float(np.mean(image[mask]))
        stds[int(label)] = float(np.std(image[mask]))
        counts[int(label)] = int(np.count_nonzero(mask))

    required_labels = (2, 3, 4)
    missing = [label for label in required_labels if counts.get(label, 0) == 0]
    if missing:
        raise ValueError(f"Readout grid is missing required tissue labels: {missing}")
    normal_mean = means[2]
    if normal_mean <= 0.0:
        raise ValueError("Normal-myocardium mean signal must be positive.")

    expected_trends = {
        2: "reference",
        3: "higher than normal myocardium",
        4: "suppressed relative to normal myocardium",
    }
    trend_matches = {
        2: True,
        3: means[3] > normal_mean,
        4: means[4] < normal_mean,
    }
    rows: list[TissueSignalRow] = []
    for label in sorted(means):
        rows.append(
            {
                "tissue": TISSUE_NAMES.get(label, f"label_{label}"),
                "label": label,
                "pixel_count": counts[label],
                "mean_magnitude_au": means[label],
                "std_magnitude_au": stds[label],
                "ratio_to_normal_myo": means[label] / normal_mean,
                "expected_qualitative_trend": expected_trends.get(label, ""),
                "trend_matches": trend_matches.get(label),
            }
        )
    return rows


def _save_tissue_report(rows: list[TissueSignalRow], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as report:
        writer = csv.DictWriter(report, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    particles = load_phantom_particles(DEFAULT_PHANTOM_PARTICLES_PATH)
    print(f"Loaded Phase 2 phantom: {particles['T1'].size:,} particles")
    print(
        f"Running T2STIR preparation: TEprep={DEFAULT_TE_PREP_MS:g} ms, "
        "zero-wait baseline"
    )

    prep_start = perf_counter()
    prepared = run_t2stir_preparation(
        particles=particles,
        te_prep_ms=DEFAULT_TE_PREP_MS,
        mode="T2STIR",
        wait_ms=0.0,
        use_ti_fill=False,
        include_spoiler=True,
        r_lfa=DEFAULT_CONFIG.n_lfa_pulses,
        n_lines_before_center=DEFAULT_CONFIG.n_lines_before_center,
        tr_bssfp_ms=DEFAULT_CONFIG.tr_ms,
        device=DEFAULT_CONFIG.device,
        batch_size=DEFAULT_CONFIG.batch_size,
    )
    prep_seconds = perf_counter() - prep_start

<<<<<<< Updated upstream
    prepared_path = save_prepared_particles(
        prepared, OUTPUT_DIR / "phase6_t2stir_prepared_particles.npz"
    )
=======
    output_paths: dict[str, Path] = {}
    with tempfile.TemporaryDirectory(
        prefix=f"phase6_{config.preparation_mode.lower()}_"
    ) as temporary_dir:
        mode_prefix = f"phase6_{config.preparation_mode.lower()}"
        mode_suffix = "" if config.preparation_mode == "T2STIR" else "_t2p"
        prepared_path = (
            output_dir / f"{mode_prefix}_prepared_particles.npz"
            if output_dir is not None
            else Path(temporary_dir) / "prepared_particles.npz"
        )
        save_prepared_particles(prepared, prepared_path)
        if output_dir is not None:
            output_paths["prepared_particles"] = prepared_path

        if config.preparation_mode == "T2STIR":
            print(
                f"Preparation complete in {prep_seconds:.1f} s; "
                f"TI_fat={prepared.waveforms.timing_plan.ti_fat_ms:.3f} ms"
            )
        else:
            print(
                f"Preparation complete in {prep_seconds:.1f} s; "
                "T2p has no T2STIR TI_fill wait"
            )

        print("Running bSSFP LFA catalysis, readout, and image reconstruction")
        readout_start = perf_counter()
        readout = run_bssfp_readout(
            npz_path=prepared_path,
            phantom_path=config.phantom_grid_path,
            config=bssfp,
        )
        readout_seconds = perf_counter() - readout_start

    noisy_kspace = None
    noisy_complex_image = None
    noisy_image_magnitude = None
    noise_std_magnitude_au = None
    sigma_kspace_component_au = None
    cnr_edema_normal = None
    if config.noise_sigma_component_au is not None:
        (
            noisy_kspace,
            noisy_complex_image,
            noisy_image_magnitude,
            sigma_kspace_component_au,
        ) = add_kspace_noise(
            readout.kspace,
            sigma_image_component_au=config.noise_sigma_component_au,
            seed=config.noise_seed,
        )
        noisy_rows = _tissue_signal_rows(readout, noisy_image_magnitude)
        noisy_means = {row["label"]: row["noisy_mean_magnitude_au"] for row in noisy_rows}
        normal_mean = noisy_means.get(2)
        edema_mean = noisy_means.get(3)
        if normal_mean is None or edema_mean is None:
            raise ValueError("Noisy tissue means are missing for CNR calculation.")
        background_mask = readout.tissue_labels == 0
        noise_roi_name = "background"
        if np.count_nonzero(background_mask) < 2:
            background_mask = readout.tissue_labels == 2
            noise_roi_name = "normal myocardium"
        noise_std_magnitude_au = estimate_noise_std(
            noisy_image_magnitude,
            background_mask,
        )
        cnr_edema_normal = compute_cnr(
            edema_mean, normal_mean, sigma_noise=noise_std_magnitude_au
        )
        tissue_signals = noisy_rows
    else:
        tissue_signals = _tissue_signal_rows(readout)

    contrast_ratios = compute_tissue_contrast_ratios(readout)
    if output_dir is not None:
        result_path = save_result(
            readout, output_dir / f"{mode_prefix}_bssfp.npz"
        )
        overview_path = save_overview_figure(
            readout, output_dir / f"{mode_prefix}_bssfp_overview.png"
        )
        timing_path = save_timing_figure(
            readout, output_dir / f"{mode_prefix}_bssfp_timing.png"
        )
        report_path = _save_tissue_report(
            tissue_signals,
            output_dir / f"phase6{mode_suffix}_tissue_signals.csv",
        )
        config_path = output_dir / f"phase6{mode_suffix}_config.json"
        config_data = asdict(config)
        config_data["phantom_particles_path"] = _repo_relative_path(
            config.phantom_particles_path
        )
        config_data["phantom_grid_path"] = _repo_relative_path(
            config.phantom_grid_path
        )
        config_data["output_dir"] = _repo_relative_path(output_dir)
        with config_path.open("w", encoding="utf-8") as output:
            json.dump(config_data, output, indent=2)
            output.write("\n")

        output_paths.update(
            {
                "readout": result_path,
                "overview": overview_path,
                "timing": timing_path,
                "tissue_signals": report_path,
                "config": config_path,
            }
        )
        if noisy_image_magnitude is not None:
            noise_path = output_dir / f"phase6{mode_suffix}_noise.npz"
            np.savez_compressed(
                noise_path,
                noisy_kspace=noisy_kspace,
                noisy_complex_image=noisy_complex_image,
                noisy_image_magnitude=noisy_image_magnitude,
                tissue_labels=readout.tissue_labels,
                noise_sigma_image_component_au=np.float32(
                    config.noise_sigma_component_au
                ),
                noise_sigma_kspace_component_au=np.float32(
                    sigma_kspace_component_au
                ),
                measured_noise_std_magnitude_au=np.float32(
                    noise_std_magnitude_au
                ),
                noise_roi=np.asarray(
                    noise_roi_name
                ),
                noise_seed=np.int64(
                    config.noise_seed if config.noise_seed is not None else -1
                ),
                cnr_edema_normal=np.float32(cnr_edema_normal),
            )
            output_paths["noise"] = noise_path

    return FullSequenceResult(
        config=config,
        readout=readout,
        tissue_signals=tissue_signals,
        contrast_ratios=contrast_ratios,
        cnr_edema_normal=cnr_edema_normal,
        noise_std_magnitude_au=noise_std_magnitude_au,
        prep_seconds=prep_seconds,
        readout_seconds=readout_seconds,
        output_paths=output_paths,
    )


def main() -> None:
    result = run_full_sequence()
    t2p_config = replace(result.config, preparation_mode="T2p")
    t2p_result = run_full_sequence(t2p_config)
    comparison_path = save_comparison_figure(
        result.readout,
        t2p_result.readout,
        OUTPUT_DIR / "phase6_t2stir_vs_t2p_comparison.png",
    )
    readout = result.readout
>>>>>>> Stashed changes
    print(
        f"Preparation complete in {prep_seconds:.1f} s; "
        f"TI_fat={prepared.waveforms.timing_plan.ti_fat_ms:.3f} ms"
    )

    print("Running bSSFP LFA catalysis, readout, and image reconstruction")
    readout_start = perf_counter()
    result = run_bssfp_readout(
        npz_path=prepared_path,
        phantom_path=DEFAULT_PHANTOM_GRID_PATH,
        config=DEFAULT_CONFIG,
    )
    readout_seconds = perf_counter() - readout_start

    result_path = save_result(result, OUTPUT_DIR / "phase6_t2stir_bssfp.npz")
    overview_path = save_overview_figure(
        result, OUTPUT_DIR / "phase6_t2stir_bssfp_overview.png"
    )
    timing_path = save_timing_figure(
        result, OUTPUT_DIR / "phase6_t2stir_bssfp_timing.png"
    )
    rows = _tissue_signal_rows(result)
    report_path = _save_tissue_report(rows, OUTPUT_DIR / "phase6_tissue_signals.csv")
    ratios = compute_tissue_contrast_ratios(result)

    print(
        f"Readout complete in {readout_seconds:.1f} s; "
        f"image matrix={result.image_magnitude.shape[1]} x "
        f"{result.image_magnitude.shape[0]}"
    )
    print(
        f"K-space center: {result.center_sample_time_ms:.3f} ms after preparation "
        f"(offset from nominal TI_fat: {result.center_sample_offset_ms:.3f} ms)"
    )
    print("\nMean reconstructed magnitude by tissue (a.u.):")
    print(f"{'Tissue':<20} {'Pixels':>8} {'Mean':>12} {'SD':>12} {'/ normal':>12}")
    for row in rows:
        print(
            f"{row['tissue']:<20} {row['pixel_count']:>8,d} "
            f"{row['mean_magnitude_au']:>12.6f} "
            f"{row['std_magnitude_au']:>12.6f} "
            f"{row['ratio_to_normal_myo']:>12.4f}"
        )

    print("\nQualitative trend checks (directional, not quantitative literature validation):")
    for label in (3, 4):
        row = next(item for item in rows if item["label"] == label)
        status = "MATCH" if row["trend_matches"] else "DOES NOT MATCH"
        print(
            f"{row['tissue']}: {status} expected trend "
            f"({row['expected_qualitative_trend']})"
        )
    print(
        "Edema / normal-myocardium ratio: "
        f"{ratios['Edema / normal myocardium']:.4f}"
    )
    print(f"Fat / normal-myocardium ratio: {ratios['Fat / normal myocardium']:.4f}")
    print(
<<<<<<< Updated upstream
        "Signal values are relative a.u. with normalized M0=1. They are not CNR "
        "and are not directly comparable to measured literature values because "
        "this model has no coil sensitivity, noise, motion, or patient data."
    )
    print("\nSaved Phase 6 outputs:")
    for path in (prepared_path, result_path, overview_path, timing_path, report_path):
        print(f"  {path.relative_to(PROJECT_ROOT)}")
=======
        f"Fat / normal-myocardium ratio: "
        f"{result.contrast_ratios['Fat / normal myocardium']:.4f}"
    )
    if result.cnr_edema_normal is None:
        print("Edema/normal CNR: disabled (noise_sigma_component_au=None)")
    else:
        print(
            "Edema/normal CNR (simulated): "
            f"{result.cnr_edema_normal:.3f} "
            f"(measured magnitude-noise SD="
            f"{result.noise_std_magnitude_au:.5f} a.u.; "
            f"target complex-component sigma="
            f"{result.config.noise_sigma_component_au}; "
            f"seed={result.config.noise_seed})"
        )
    print(
        "Signals use normalized M0=1 and omit coil sensitivity, motion, and "
        "patient data; simulated CNR depends on the configured noise assumption."
    )
    print("\nSaved Phase 6 outputs:")
    for name, path in result.output_paths.items():
        try:
            display_path = path.relative_to(PROJECT_ROOT)
        except ValueError:
            display_path = path
        print(f"  {name}: {display_path}")
    print(f"  T2STIR/T2p comparison: {comparison_path.relative_to(PROJECT_ROOT)}")
    for name, path in t2p_result.output_paths.items():
        try:
            display_path = path.relative_to(PROJECT_ROOT)
        except ValueError:
            display_path = path
        print(f"  T2p {name}: {display_path}")
>>>>>>> Stashed changes


if __name__ == "__main__":
    main()
