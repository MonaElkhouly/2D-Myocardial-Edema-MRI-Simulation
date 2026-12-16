"""Shared execution, signal, and result helpers for focused experiments."""

import csv
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from src.T2STIR.config import (
    DEFAULT_B1_MAX_MT,
    DEFAULT_PHANTOM_PARTICLES_PATH,
    DEFAULT_SPOILER_DURATION_MS,
    LABEL_EDEMA,
    LABEL_FAT,
    LABEL_NORMAL_MYO,
)
from src.T2STIR.runner import (
    load_phantom_particles,
    run_t2stir_preparation,
    save_prepared_particles,
)
from src.bSSFP.config import BSSFPConfig, DEFAULT_CONFIG, DEFAULT_PHANTOM_GRID_PATH
from src.bSSFP.readout import (
    BSSFPReadoutResult,
    run_bssfp_readout,
    save_result,
)
from src.optimization.noise import (
    add_kspace_noise,
    compute_cnr,
    estimate_noise_std,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "results" / "data"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
NOISE_SIGMA_IMAGE_COMPONENT_AU = 0.05
NOISE_SEED = 42
PREPARATION_BATCH_SIZE = 8192


def make_readout_config(
    n_lines_before_center: int = 22,
    r_lfa: int = 10,
    flip_angle_deg: float = 60.0,
    off_resonance_hz: float = 0.0,
) -> BSSFPConfig:
    n_lines = 2 * n_lines_before_center
    lfa_angles = (
        tuple(flip_angle_deg * index / r_lfa for index in range(1, r_lfa + 1))
        if r_lfa
        else ()
    )
    return replace(
        DEFAULT_CONFIG,
        batch_size=20000,
        n_lfa_pulses=r_lfa,
        lfa_flip_angles_deg=lfa_angles,
        n_lines_before_center=n_lines_before_center,
        n_phase_encode_lines=n_lines,
        flip_angle_deg=flip_angle_deg,
        off_resonance_hz=off_resonance_hz,
    )


def load_particles() -> dict[str, np.ndarray]:
    return load_phantom_particles(DEFAULT_PHANTOM_PARTICLES_PATH)


def run_preparation(
    particles: dict[str, np.ndarray],
    te_prep_ms: float,
    config: BSSFPConfig,
    *,
    mode: str = "T2STIR",
    b1_scale: float = 1.0,
    off_resonance_hz: float | None = None,
    output_path: Path | None = None,
) -> Path:
    if b1_scale <= 0.0 or not np.isfinite(b1_scale):
        raise ValueError("b1_scale must be positive and finite.")
    prep_off_resonance_hz = (
        config.off_resonance_hz
        if off_resonance_hz is None
        else off_resonance_hz
    )
    preparation = run_t2stir_preparation(
        particles=particles,
        te_prep_ms=te_prep_ms,
        mode=mode,
        wait_ms=0.0,
        include_spoiler=True,
        spoiler_duration_ms=DEFAULT_SPOILER_DURATION_MS,
        b1_max_mt=DEFAULT_B1_MAX_MT * b1_scale,
        off_resonance_hz=prep_off_resonance_hz,
        r_lfa=config.n_lfa_pulses,
        n_lines_before_center=config.n_lines_before_center,
        tr_bssfp_ms=config.tr_ms,
        device=config.device,
        batch_size=min(config.batch_size, PREPARATION_BATCH_SIZE),
    )
    prepared_path = output_path or (
        DATA_DIR
        / f"prepared_{mode.lower()}_te{te_prep_ms:g}_n{config.n_lines_before_center}"
        f"_r{config.n_lfa_pulses}_b1{b1_scale:g}_b0{prep_off_resonance_hz:g}.npz"
    )
    return save_prepared_particles(preparation, prepared_path)


def run_readout(
    prepared_path: Path,
    config: BSSFPConfig,
    *,
    ti_fill_override_ms: float | None = None,
) -> BSSFPReadoutResult:
    return run_bssfp_readout(
        npz_path=prepared_path,
        phantom_path=DEFAULT_PHANTOM_GRID_PATH,
        config=config,
        ti_fill_override_ms=ti_fill_override_ms,
    )


def save_readout_result(
    result: BSSFPReadoutResult, name: str
) -> Path:
    return save_result(result, DATA_DIR / f"{name}.npz")


def load_readout_result(
    result_path: Path, config: BSSFPConfig
) -> BSSFPReadoutResult:
    with np.load(result_path) as data:
        return BSSFPReadoutResult(
            kspace=np.asarray(data["kspace"]),
            image_complex=np.asarray(data["image_complex"]),
            image_magnitude=np.asarray(data["image_magnitude"]),
            tissue_labels=np.asarray(data["tissue_labels"]),
            kx_cycles_per_m=np.asarray(data["kx_cycles_per_m"]),
            ky_cycles_per_m=np.asarray(data["ky_cycles_per_m"]),
            center_sample_time_ms=float(data["center_sample_time_ms"]),
            center_sample_offset_ms=float(data["center_sample_offset_ms"]),
            ti_fat_ms=float(data["ti_fat_ms"]),
            wait_duration_ms=float(data["wait_duration_ms"]),
            te_prep_ms=float(data["te_prep_ms"]),
            mode=str(data["mode"].item()),
            config=config,
        )


def evaluate_readout(
    result: BSSFPReadoutResult,
    *,
    sigma_image_component_au: float = NOISE_SIGMA_IMAGE_COMPONENT_AU,
    seed: int = NOISE_SEED,
    noisy_output_path: Path | None = None,
) -> dict[str, Any]:
    image = result.image_magnitude
    labels = result.tissue_labels
    if image.shape != labels.shape:
        raise ValueError("Image and tissue-label dimensions must match.")

    def mean(label: int, name: str, values: np.ndarray = image) -> float:
        mask = labels == label
        if not np.any(mask):
            raise ValueError(f"No pixels available for {name}.")
        value = float(np.mean(values[mask]))
        if not np.isfinite(value):
            raise ValueError(f"Signal for {name} is not finite.")
        return value

    normal = mean(LABEL_NORMAL_MYO, "normal myocardium")
    edema = mean(LABEL_EDEMA, "edema")
    fat = mean(LABEL_FAT, "fat")
    if normal <= 0.0:
        raise ValueError("Normal-myocardium mean signal must be positive.")
    noisy_kspace, noisy_complex, noisy_magnitude, sigma_kspace = add_kspace_noise(
        result.kspace,
        sigma_image_component_au=sigma_image_component_au,
        seed=seed,
    )
    noise_mask = labels == 0
    noise_roi = "background"
    if np.count_nonzero(noise_mask) < 2:
        noise_mask = labels == LABEL_NORMAL_MYO
        noise_roi = "normal myocardium"
    noise_std = estimate_noise_std(noisy_magnitude, noise_mask)
    noisy_normal = mean(LABEL_NORMAL_MYO, "noisy normal myocardium", noisy_magnitude)
    noisy_edema = mean(LABEL_EDEMA, "noisy edema", noisy_magnitude)
    cnr = compute_cnr(noisy_edema, noisy_normal, sigma_noise=noise_std)

    if noisy_output_path is not None:
        noisy_output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            noisy_output_path,
            noisy_kspace=noisy_kspace,
            noisy_complex_image=noisy_complex,
            noisy_image_magnitude=noisy_magnitude,
            tissue_labels=labels,
            noise_sigma_image_component_au=np.float32(
                sigma_image_component_au
            ),
            noise_sigma_kspace_component_au=np.float32(sigma_kspace),
            measured_noise_std_magnitude_au=np.float32(noise_std),
            noise_roi=np.asarray(noise_roi),
            noise_seed=np.int64(seed),
        )

    delta_signal = abs(edema - normal)
    return {
        "normal_mean_au": normal,
        "edema_mean_au": edema,
        "fat_mean_au": fat,
        "delta_signal_au": delta_signal,
        "contrast_ratio": edema / normal,
        "fat_to_normal_ratio": fat / normal,
        "noisy_normal_mean_au": noisy_normal,
        "noisy_edema_mean_au": noisy_edema,
        "cnr": cnr,
        "measured_noise_std_magnitude_au": noise_std,
        "noise_roi": noise_roi,
        "noise_sigma_image_component_au": sigma_image_component_au,
        "noise_sigma_kspace_component_au": sigma_kspace,
        "noise_seed": seed,
    }


def save_rows(rows: list[dict[str, Any]], csv_path: Path, json_path: Path) -> None:
    if not rows:
        raise ValueError("Cannot save an empty experiment summary.")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with json_path.open("w", encoding="utf-8") as output:
        json.dump(rows, output, indent=2)
        output.write("\n")


def readout_result_file(
    result_path: Path, expected_config: BSSFPConfig
) -> BSSFPReadoutResult | None:
    if not result_path.is_file():
        return None
    expected_metadata = {
        "n_lfa_pulses": expected_config.n_lfa_pulses,
        "n_lines_before_center": expected_config.n_lines_before_center,
        "n_phase_encode_lines": expected_config.n_phase_encode_lines,
        "flip_angle_deg": expected_config.flip_angle_deg,
        "tr_ms": expected_config.tr_ms,
        "te_ms": expected_config.te_ms,
        "fov_x_mm": expected_config.fov_x_mm,
        "fov_y_mm": expected_config.fov_y_mm,
        "off_resonance_hz": expected_config.off_resonance_hz,
    }
    with np.load(result_path) as data:
        for key, expected in expected_metadata.items():
            if key not in data.files:
                return None
            actual = data[key].item()
            if isinstance(expected, (int, np.integer)):
                if int(actual) != expected:
                    return None
            elif not np.isclose(float(actual), float(expected), rtol=0.0, atol=1e-6):
                return None
    result = load_readout_result(result_path, expected_config)
    if not np.isfinite(result.te_prep_ms) or not np.isfinite(result.wait_duration_ms):
        return None
    return result


def load_cached_readout(
    tag: str,
    config: BSSFPConfig,
    *,
    te_prep_ms: float,
    mode: str,
    wait_duration_ms: float,
) -> BSSFPReadoutResult | None:
    result = readout_result_file(DATA_DIR / f"{tag}.npz", config)
    if result is None:
        return None
    if result.mode != mode:
        return None
    if not np.isclose(result.te_prep_ms, te_prep_ms, rtol=0.0, atol=1e-5):
        return None
    if not np.isclose(
        result.wait_duration_ms, wait_duration_ms, rtol=0.0, atol=1e-5
    ):
        return None
    return result


def run_case(
    particles: dict[str, np.ndarray],
    te_prep_ms: float,
    config: BSSFPConfig,
    *,
    tag: str,
    mode: str = "T2STIR",
    b1_scale: float = 1.0,
    ti_fill_override_ms: float | None = None,
    prepared_path: Path | None = None,
    preparation_particles: dict[str, np.ndarray] | None = None,
) -> tuple[dict[str, Any], BSSFPReadoutResult]:
    generate_preparation = prepared_path is None
    if prepared_path is None:
        prepared_path = DATA_DIR / f"{tag}_prepared.npz"
    result_path = DATA_DIR / f"{tag}.npz"
    result = readout_result_file(result_path, config)
    if result is None:
        legacy_result = readout_result_file(
            DATA_DIR / f"{tag}.npz.npz", config
        )
        if legacy_result is not None:
            result = legacy_result
            save_result(result, result_path)
    expected_wait_ms = ti_fill_override_ms
    if expected_wait_ms is None:
        if mode == "T2STIR":
            from src.T2STIR.timing import compute_ti_fat

            expected_wait_ms = compute_ti_fat(te_prep_ms) - (
                config.n_lfa_pulses + config.n_lines_before_center
            ) * config.tr_ms
        else:
            expected_wait_ms = 0.0
    if (
        result is None
        or result.mode != mode
        or not np.isclose(result.te_prep_ms, te_prep_ms, rtol=0.0, atol=1e-5)
        or not np.isclose(
            result.wait_duration_ms, expected_wait_ms, rtol=0.0, atol=1e-5
        )
    ):
        if generate_preparation:
            prepared_path = run_preparation(
                particles if preparation_particles is None else preparation_particles,
                te_prep_ms,
                config,
                mode=mode,
                b1_scale=b1_scale,
                output_path=prepared_path,
            )
        result = run_readout(
            prepared_path,
            config,
            ti_fill_override_ms=ti_fill_override_ms,
        )
        result_path = save_result(result, result_path)
    metrics = evaluate_readout(
        result,
        noisy_output_path=DATA_DIR / f"{tag}_noise.npz",
    )
    row: dict[str, Any] = {
        "tag": tag,
        "mode": mode,
        "te_prep_ms": float(te_prep_ms),
        "r_lfa": config.n_lfa_pulses,
        "n_lines_before_center": config.n_lines_before_center,
        "n_phase_encode_lines": config.n_phase_encode_lines,
        "tr_ms": config.tr_ms,
        "te_ms": config.te_ms,
        "flip_angle_deg": config.flip_angle_deg,
        "off_resonance_hz": config.off_resonance_hz,
        "b1_prep_scale": b1_scale,
        "ti_fat_eq2_ms": result.ti_fat_ms,
        "ti_fill_ms": result.wait_duration_ms,
        "center_sample_time_ms": result.center_sample_time_ms,
        "center_sample_offset_ms": result.center_sample_offset_ms,
        "prepared_file": str(prepared_path.relative_to(PROJECT_ROOT)),
        "result_file": str(result_path.relative_to(PROJECT_ROOT)),
        "noise_file": str((DATA_DIR / f"{tag}_noise.npz").relative_to(PROJECT_ROOT)),
        **metrics,
    }
    return row, result


__all__ = [
    "DATA_DIR",
    "FIGURES_DIR",
    "NOISE_SIGMA_IMAGE_COMPONENT_AU",
    "NOISE_SEED",
    "make_readout_config",
    "load_particles",
    "run_preparation",
    "run_readout",
    "save_readout_result",
    "load_readout_result",
    "evaluate_readout",
    "save_rows",
    "readout_result_file",
    "load_cached_readout",
    "run_case",
]
