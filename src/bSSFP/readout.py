"""Single-shot bSSFP readout of prepared T2STIR and T2p particles."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import cmrsim
import matplotlib
import numpy as np
import tensorflow as tf
from cmrsim.bloch.submodules import OffResonance

from .config import (
    BSSFPConfig,
    DEFAULT_CONFIG,
    DEFAULT_PHANTOM_GRID_PATH,
    DEFAULT_PREPARED_PARTICLES_PATH,
)
from src.T2STIR.config import (
    DEFAULT_N_LINES_BEFORE_CENTER,
    DEFAULT_R_LFA,
    DEFAULT_SPOILER_DURATION_MS,
    DEFAULT_TR_BSSFP_MS,
)


@dataclass(frozen=True)
class PreparedParticles:
    """Validated prepared particle state and preparation timing metadata."""

    initial_position: np.ndarray
    magnetization: np.ndarray
    T1: np.ndarray
    T2: np.ndarray
    M0: np.ndarray
    tissue_labels: np.ndarray
    te_prep_ms: float
    wait_duration_ms: float
    ti_fat_ms: float
    ti_fill_ms: float
    mode: str
    r_lfa: int = DEFAULT_R_LFA
    n_lines_before_center: int = DEFAULT_N_LINES_BEFORE_CENTER
    tr_bssfp_ms: float = DEFAULT_TR_BSSFP_MS
    spoiler_duration_ms: float = DEFAULT_SPOILER_DURATION_MS


@dataclass(frozen=True)
class BSSFPReadoutResult:
    """Raw k-space, reconstructed magnitude, and sequence timing metadata."""

    kspace: np.ndarray
    image_complex: np.ndarray
    image_magnitude: np.ndarray
    tissue_labels: np.ndarray
    kx_cycles_per_m: np.ndarray
    ky_cycles_per_m: np.ndarray
    center_sample_time_ms: float
    center_sample_offset_ms: float
    ti_fat_ms: float
    wait_duration_ms: float
    te_prep_ms: float
    mode: str
    config: BSSFPConfig


def _finite_scalar(name: str, value: np.ndarray) -> float:
    scalar = np.asarray(value)
    if scalar.shape != ():
        raise ValueError(f"{name} must be a scalar.")
    result = float(scalar.item())
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    return result


def _off_resonance_submodules(
    config: BSSFPConfig,
) -> tuple[tuple[OffResonance, ...], float]:
    if config.off_resonance_hz == 0.0:
        return (), 0.0
    gamma_cycles_per_ms_mT = config.gamma_rad_per_ms_mt / (2.0 * np.pi)
    off_res_mT = config.off_resonance_hz / (
        1000.0 * gamma_cycles_per_ms_mT
    )
    return (
        (OffResonance(gamma=gamma_cycles_per_ms_mT, device=config.device),),
        off_res_mT,
    )


def load_prepared_particles(
    npz_path: str | Path = DEFAULT_PREPARED_PARTICLES_PATH,
) -> PreparedParticles:
    """Load and validate a saved T2STIR or T2p particle state."""
    path = Path(npz_path)
    if not path.is_file():
        raise FileNotFoundError(f"Could not find prepared particle file: {path}")

    required = {
        "initial_position",
        "magnetization",
        "tissue_labels",
        "T1",
        "T2",
        "M0",
        "te_prep_ms",
        "wait_duration_ms",
        "ti_fat_ms",
        "ti_fill_ms",
        "mode",
    }
    with np.load(path) as archive:
        missing = required.difference(archive.files)
        if missing:
            raise KeyError(f"Missing arrays in prepared particle file: {sorted(missing)}")
        arrays = {key: archive[key] for key in required}
        optional_metadata = {
            key: archive[key]
            for key in (
                "r_lfa",
                "n_lines_before_center",
                "tr_bssfp_ms",
                "spoiler_duration_ms",
            )
            if key in archive.files
        }

    initial_position = np.asarray(arrays["initial_position"], dtype=np.float32)
    magnetization = np.asarray(arrays["magnetization"], dtype=np.complex64)
    t1 = np.asarray(arrays["T1"], dtype=np.float32)
    t2 = np.asarray(arrays["T2"], dtype=np.float32)
    m0 = np.asarray(arrays["M0"], dtype=np.float32)
    labels_raw = np.asarray(arrays["tissue_labels"])

    if labels_raw.ndim != 1 or not np.issubdtype(labels_raw.dtype, np.integer):
        raise ValueError("tissue_labels must be a one-dimensional integer array.")
    if np.any(labels_raw < 0) or np.any(labels_raw > np.iinfo(np.uint8).max):
        raise ValueError("tissue_labels must fit in the uint8 range.")
    labels = labels_raw.astype(np.uint8, copy=False)

    n_particles = t1.size
    expected_shapes = {
        "initial_position": (n_particles, 3),
        "magnetization": (n_particles, 3),
        "T1": (n_particles,),
        "T2": (n_particles,),
        "M0": (n_particles,),
        "tissue_labels": (n_particles,),
    }
    for key, value in (
        ("initial_position", initial_position),
        ("magnetization", magnetization),
        ("T1", t1),
        ("T2", t2),
        ("M0", m0),
        ("tissue_labels", labels),
    ):
        if value.shape != expected_shapes[key]:
            raise ValueError(
                f"{key} must have shape {expected_shapes[key]}, got {value.shape}."
            )
        if not np.all(np.isfinite(value)):
            raise ValueError(f"{key} must contain only finite values.")
    if n_particles == 0:
        raise ValueError("At least one prepared particle is required.")
    if np.any(t1 <= 0.0) or np.any(t2 <= 0.0):
        raise ValueError("All particle T1 and T2 values must be positive.")
    if np.any(m0 < 0.0):
        raise ValueError("Particle M0 values must be non-negative.")
    if np.any(labels == 0):
        raise ValueError("The prepared particle file must exclude background labels.")

    mode_value = np.asarray(arrays["mode"])
    if mode_value.shape != ():
        raise ValueError("mode metadata must be a scalar string.")
    mode = str(mode_value.item())
    if mode not in {"T2STIR", "T2p"}:
        raise ValueError(
            f"Expected a T2STIR or T2p prepared state, got mode {mode!r}."
        )

    return PreparedParticles(
        initial_position=initial_position,
        magnetization=magnetization,
        T1=t1,
        T2=t2,
        M0=m0,
        tissue_labels=labels,
        te_prep_ms=_finite_scalar("te_prep_ms", arrays["te_prep_ms"]),
        wait_duration_ms=_finite_scalar(
            "wait_duration_ms", arrays["wait_duration_ms"]
        ),
        ti_fat_ms=_finite_scalar("ti_fat_ms", arrays["ti_fat_ms"]),
        ti_fill_ms=_finite_scalar("ti_fill_ms", arrays["ti_fill_ms"]),
        mode=mode,
        r_lfa=int(optional_metadata.get("r_lfa", DEFAULT_R_LFA)),
        n_lines_before_center=int(
            optional_metadata.get(
                "n_lines_before_center", DEFAULT_N_LINES_BEFORE_CENTER
            )
        ),
        tr_bssfp_ms=float(
            optional_metadata.get("tr_bssfp_ms", DEFAULT_TR_BSSFP_MS)
        ),
        spoiler_duration_ms=float(
            optional_metadata.get(
                "spoiler_duration_ms", DEFAULT_SPOILER_DURATION_MS
            )
        ),
    )


def _get_pre_readout_wait_ms(
    prepared: PreparedParticles,
    config: BSSFPConfig,
    ti_fill_override_ms: float | None = None,
) -> float:
    if prepared.wait_duration_ms < 0.0:
        raise ValueError("Prepared NPZ wait_duration_ms must be non-negative.")
    if ti_fill_override_ms is not None:
        if prepared.mode != "T2STIR":
            raise ValueError("TI_fill override is only supported for T2STIR.")
        if not np.isclose(
            prepared.wait_duration_ms, 0.0, rtol=0.0, atol=0.02
        ):
            raise ValueError(
                "TI_fill override requires a zero-wait T2STIR prepared state."
            )
        if not np.isfinite(ti_fill_override_ms) or ti_fill_override_ms < 0.0:
            raise ValueError("TI_fill override must be finite and non-negative.")
        return float(ti_fill_override_ms)
    if prepared.mode == "T2p":
        return prepared.wait_duration_ms
    if prepared.mode != "T2STIR":
        raise ValueError(f"Unsupported prepared state mode: {prepared.mode!r}.")
    if not np.isclose(
        prepared.wait_duration_ms, 0.0, rtol=0.0, atol=0.02
    ):
        raise ValueError(
            "T2STIR readout requires a zero-wait prepared baseline because "
            "bSSFP applies TI_fill. Regenerate t2stir_prepared_baseline.npz."
        )

    expected_ti_fill_ms = prepared.ti_fat_ms - (
        config.n_lfa_pulses + config.n_lines_before_center
    ) * config.tr_ms
    if expected_ti_fill_ms < 0.0:
        raise ValueError(
            "The selected bSSFP timing requires a negative TI_fill. Reduce the "
            "LFA/line count or TR."
        )
    return expected_ti_fill_ms


def _run_preparation_wait(
    prepared: PreparedParticles, wait_ms: float, config: BSSFPConfig
) -> np.ndarray:
    """Simulate the zero-gradient wait before T2STIR bSSFP preparation."""
    if wait_ms < 0.0 or not np.isfinite(wait_ms):
        raise ValueError("wait_ms must be finite and non-negative.")
    initial_magnetization = np.asarray(prepared.magnetization, dtype=np.complex64)
    if wait_ms == 0.0:
        return initial_magnetization.copy()

    time_grid_ms = np.asarray((0.0, wait_ms), dtype=np.float32)
    rf = np.zeros((1, time_grid_ms.size), dtype=np.complex64)
    gradients = np.zeros((1, time_grid_ms.size, 3), dtype=np.float32)
    submodules, off_res_mT = _off_resonance_submodules(config)
    operator = cmrsim.bloch.GeneralBlochOperator(
        name="t2stir_bssfp_ti_fill",
        gamma=config.gamma_rad_per_ms_mt,
        time_grid=tf.constant(time_grid_ms, dtype=tf.float32),
        rf_waveforms=tf.constant(rf, dtype=tf.complex64),
        gradient_waveforms=tf.constant(gradients, dtype=tf.float32),
        submodules=submodules,
        device=config.device,
    )
    output_chunks: list[np.ndarray] = []
    for start in range(0, prepared.T1.size, config.batch_size):
        stop = min(start + config.batch_size, prepared.T1.size)
        call_args = {
            "initial_position": tf.constant(
                prepared.initial_position[start:stop], dtype=tf.float32
            ),
            "magnetization": tf.constant(
                initial_magnetization[start:stop], dtype=tf.complex64
            ),
            "T1": tf.constant(prepared.T1[start:stop], dtype=tf.float32),
            "T2": tf.constant(prepared.T2[start:stop], dtype=tf.float32),
            "M0": tf.constant(prepared.M0[start:stop], dtype=tf.float32),
        }
        if off_res_mT != 0.0:
            call_args["off_res"] = tf.fill(
                (stop - start, 1),
                tf.constant(off_res_mT, dtype=tf.float32),
            )
        magnetization, _ = operator(**call_args)
        output_chunks.append(
            np.asarray(magnetization.numpy(), dtype=np.complex64).reshape(-1, 3)
        )
    return np.concatenate(output_chunks, axis=0)


def _build_lfa_waveforms(
    config: BSSFPConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create LFA RF knots, zero gradients, and time grid."""
    config.validate()
    total_time_ms = config.n_lfa_pulses * config.tr_ms
    times = {0.0, total_time_ms}
    for pulse_index in range(config.n_lfa_pulses):
        start = pulse_index * config.tr_ms
        times.update(
            (
                start,
                start + config.rf_rise_time_ms,
                start + config.rf_pulse_duration_ms - config.rf_rise_time_ms,
                start + config.rf_pulse_duration_ms,
                start + config.tr_ms,
            )
        )
    time_grid_ms = np.asarray(sorted(times), dtype=np.float32)
    rf = np.zeros(time_grid_ms.shape, dtype=np.complex64)
    for pulse_index, flip_angle in enumerate(config.lfa_flip_angles_deg):
        start = pulse_index * config.tr_ms
        phase = config.rf_phase_cycle_deg[
            pulse_index % len(config.rf_phase_cycle_deg)
        ]
        amplitude = np.deg2rad(flip_angle) / (
            config.gamma_rad_per_ms_mt
            * (config.rf_pulse_duration_ms - config.rf_rise_time_ms)
        )
        pulse = amplitude * np.exp(1j * np.deg2rad(phase))
        for offset in (
            config.rf_rise_time_ms,
            config.rf_pulse_duration_ms - config.rf_rise_time_ms,
        ):
            index = np.flatnonzero(
                np.isclose(time_grid_ms, start + offset, rtol=0.0, atol=1e-6)
            )
            rf[index] = pulse
    return (
        time_grid_ms,
        rf[np.newaxis, :],
        np.zeros((1, time_grid_ms.size, 3), dtype=np.float32),
    )


def _build_readout_waveforms(
    config: BSSFPConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create per-line RF, balanced gradients, and ADC events."""
    config.validate()
    nx = config.n_readout_samples
    ny = config.n_phase_encode_lines
    center_y = config.n_lines_before_center
    dwell_ms = config.readout_duration_ms / nx
    readout_start_ms = config.te_ms - config.readout_duration_ms / 2.0
    readout_end_ms = readout_start_ms + config.readout_duration_ms
    rf_end_ms = config.rf_pulse_duration_ms
    prephase_last_ms = readout_start_ms - dwell_ms
    rewind_start_ms = readout_end_ms + config.gradient_ramp_ms
    total_time_ms = config.tr_ms

    sample_times = readout_start_ms + np.arange(nx, dtype=np.float64) * dwell_ms
    base_times = np.asarray(
        sorted(
            {
                0.0,
                config.rf_rise_time_ms,
                rf_end_ms - config.rf_rise_time_ms,
                rf_end_ms,
                prephase_last_ms,
                readout_start_ms,
                *sample_times.tolist(),
                readout_end_ms,
                rewind_start_ms,
                total_time_ms,
            }
        ),
        dtype=np.float64,
    )
    time_grid_ms = base_times.astype(np.float32)
    nx_time = time_grid_ms.size

    readout_gradient = (
        2.0
        * np.pi
        / (
            config.gamma_rad_per_ms_mt
            * (config.fov_x_mm / 1000.0)
            * dwell_ms
        )
    )
    prephase_duration = readout_start_ms - rf_end_ms
    prephase_integral_denominator = (
        config.rf_rise_time_ms / 2.0
        + prephase_duration
        - dwell_ms / 2.0
    )
    if prephase_integral_denominator <= 0.0:
        raise ValueError("Readout prephasing interval is too short.")

    kx = (
        np.arange(nx, dtype=np.float64) - nx // 2
    ) / (config.fov_x_mm / 1000.0)
    ky = (
        np.arange(ny, dtype=np.float64) - center_y
    ) / (config.fov_y_mm / 1000.0)
    readout_area_at_center = -readout_gradient * config.readout_duration_ms / 2.0
    rewind_denominator = (
        total_time_ms - readout_end_ms - config.gradient_ramp_ms / 2.0
    )
    if rewind_denominator <= 0.0:
        raise ValueError("Insufficient time remains in TR for gradient rewinding.")

    gradients = np.zeros((ny, nx_time, 3), dtype=np.float32)
    rf_waveforms = np.zeros((ny, nx_time), dtype=np.complex64)
    adc_events = np.zeros((ny, nx_time, 2), dtype=np.float32)
    sample_indices = np.searchsorted(base_times, sample_times)
    readout_start_index = int(np.searchsorted(base_times, readout_start_ms))
    rf_end_index = int(np.searchsorted(base_times, rf_end_ms))
    readout_end_index = int(np.searchsorted(base_times, readout_end_ms))
    rewind_start_index = int(np.searchsorted(base_times, rewind_start_ms))
    prephase_last_index = int(np.searchsorted(base_times, prephase_last_ms))
    rf_rise_index = int(np.searchsorted(base_times, config.rf_rise_time_ms))
    rf_fall_index = int(
        np.searchsorted(
            base_times,
            config.rf_pulse_duration_ms - config.rf_rise_time_ms,
        )
    )

    for line_index in range(ny):
        phase_deg = config.rf_phase_cycle_deg[
            line_index % len(config.rf_phase_cycle_deg)
        ]
        phase = np.deg2rad(phase_deg)
        pulse_amplitude = np.deg2rad(config.flip_angle_deg) / (
            config.gamma_rad_per_ms_mt
            * (config.rf_pulse_duration_ms - config.rf_rise_time_ms)
        )
        rf_value = pulse_amplitude * np.exp(1j * phase)
        rf_waveforms[line_index, rf_rise_index] = rf_value
        rf_waveforms[line_index, rf_fall_index] = rf_value

        ky_area = 2.0 * np.pi * ky[line_index] / config.gamma_rad_per_ms_mt
        gy_pre = ky_area / prephase_integral_denominator
        gx_pre = (
            readout_area_at_center - readout_gradient * dwell_ms / 2.0
        ) / prephase_integral_denominator
        gx_rewind_area = -(
            readout_area_at_center
            + readout_gradient * config.readout_duration_ms
        )
        gx_rewind = (
            gx_rewind_area - readout_gradient * config.gradient_ramp_ms / 2.0
        ) / rewind_denominator
        gy_rewind = -ky_area / rewind_denominator

        gradients[line_index, rf_end_index, 0] = gx_pre
        gradients[line_index, rf_end_index, 1] = gy_pre
        gradients[line_index, prephase_last_index, 0] = gx_pre
        gradients[line_index, prephase_last_index, 1] = gy_pre
        gradients[line_index, readout_start_index, 0] = readout_gradient
        gradients[line_index, readout_start_index, 1] = 0.0
        gradients[line_index, sample_indices, 0] = readout_gradient
        gradients[line_index, sample_indices, 1] = 0.0
        gradients[line_index, readout_end_index, 0] = readout_gradient
        gradients[line_index, readout_end_index, 1] = 0.0
        gradients[line_index, rewind_start_index, 0] = gx_rewind
        gradients[line_index, rewind_start_index, 1] = gy_rewind
        gradients[line_index, -1, 0] = gx_rewind
        gradients[line_index, -1, 1] = gy_rewind

        adc_events[line_index, sample_indices, 0] = 1.0
        adc_events[line_index, sample_indices, 1] = phase

    for line_index in range(ny):
        rf_waveforms[line_index, 0] = 0.0
    return (
        time_grid_ms,
        rf_waveforms,
        gradients,
        adc_events,
        kx.astype(np.float32),
        ky.astype(np.float32),
    )


def _run_lfa_train(
    prepared: PreparedParticles,
    config: BSSFPConfig,
    initial_magnetization: np.ndarray | None = None,
) -> np.ndarray:
    if config.n_lfa_pulses == 0:
        magnetization = (
            prepared.magnetization
            if initial_magnetization is None
            else initial_magnetization
        )
        magnetization = np.asarray(magnetization, dtype=np.complex64)
        if magnetization.shape != (prepared.T1.size, 3):
            raise ValueError("initial_magnetization must have shape (N, 3).")
        return magnetization.copy()

    time_grid_ms, rf, gradients = _build_lfa_waveforms(config)
    if initial_magnetization is None:
        initial_magnetization = prepared.magnetization
    initial_magnetization = np.asarray(initial_magnetization, dtype=np.complex64)
    if initial_magnetization.shape != (prepared.T1.size, 3):
        raise ValueError("initial_magnetization must have shape (N, 3).")
    submodules, off_res_mT = _off_resonance_submodules(config)
    operator = cmrsim.bloch.GeneralBlochOperator(
        name="t2stir_bssfp_lfa",
        gamma=config.gamma_rad_per_ms_mt,
        time_grid=tf.constant(time_grid_ms, dtype=tf.float32),
        rf_waveforms=tf.constant(rf, dtype=tf.complex64),
        gradient_waveforms=tf.constant(gradients, dtype=tf.float32),
        submodules=submodules,
        device=config.device,
    )
    output_chunks: list[np.ndarray] = []
    for start in range(0, prepared.T1.size, config.batch_size):
        stop = min(start + config.batch_size, prepared.T1.size)
        call_args = {
            "initial_position": tf.constant(
                prepared.initial_position[start:stop], dtype=tf.float32
            ),
            "magnetization": tf.constant(
                initial_magnetization[start:stop], dtype=tf.complex64
            ),
            "T1": tf.constant(prepared.T1[start:stop], dtype=tf.float32),
            "T2": tf.constant(prepared.T2[start:stop], dtype=tf.float32),
            "M0": tf.constant(prepared.M0[start:stop], dtype=tf.float32),
        }
        if off_res_mT != 0.0:
            call_args["off_res"] = tf.fill(
                (stop - start, 1),
                tf.constant(off_res_mT, dtype=tf.float32),
            )
        magnetization, _ = operator(**call_args)
        output_chunks.append(
            np.asarray(magnetization.numpy(), dtype=np.complex64).reshape(-1, 3)
        )
    return np.concatenate(output_chunks, axis=0)


def _run_readout(
    prepared: PreparedParticles,
    initial_magnetization: np.ndarray,
    config: BSSFPConfig,
) -> tuple[np.ndarray, np.ndarray]:
    (
        time_grid_ms,
        rf,
        gradients,
        adc_events,
        _,
        _,
    ) = _build_readout_waveforms(config)
    submodules, off_res_mT = _off_resonance_submodules(config)
    operator = cmrsim.bloch.GeneralBlochOperator(
        name="t2stir_bssfp_readout",
        gamma=config.gamma_rad_per_ms_mt,
        time_grid=tf.constant(time_grid_ms, dtype=tf.float32),
        rf_waveforms=tf.constant(rf, dtype=tf.complex64),
        gradient_waveforms=tf.constant(gradients, dtype=tf.float32),
        adc_events=tf.constant(adc_events, dtype=tf.float32),
        submodules=submodules,
        device=config.device,
    )

    current_magnetization = np.asarray(initial_magnetization, dtype=np.complex64)
    if current_magnetization.shape != (prepared.T1.size, 3):
        raise ValueError("initial_magnetization must have shape (N, 3).")
    kspace = np.zeros(
        (config.n_phase_encode_lines, config.n_readout_samples),
        dtype=np.complex64,
    )
    for line_index in range(config.n_phase_encode_lines):
        next_chunks: list[np.ndarray] = []
        for start in range(0, prepared.T1.size, config.batch_size):
            stop = min(start + config.batch_size, prepared.T1.size)
            call_args = {
                "initial_position": tf.constant(
                    prepared.initial_position[start:stop], dtype=tf.float32
                ),
                "magnetization": tf.constant(
                    current_magnetization[start:stop], dtype=tf.complex64
                ),
                "T1": tf.constant(prepared.T1[start:stop], dtype=tf.float32),
                "T2": tf.constant(prepared.T2[start:stop], dtype=tf.float32),
                "M0": tf.constant(prepared.M0[start:stop], dtype=tf.float32),
                "repetition_index": line_index,
            }
            if off_res_mT != 0.0:
                call_args["off_res"] = tf.fill(
                    (stop - start, 1),
                    tf.constant(off_res_mT, dtype=tf.float32),
                )
            magnetization, _ = operator(**call_args)
            next_chunks.append(
                np.asarray(magnetization.numpy(), dtype=np.complex64).reshape(
                    -1, 3
                )
            )
        current_magnetization = np.concatenate(next_chunks, axis=0)
        kspace[line_index] = np.asarray(
            operator.time_signal_acc[line_index].numpy(), dtype=np.complex64
        )
    return kspace, current_magnetization


def _load_phantom_grid(
    phantom_path: str | Path,
    prepared: PreparedParticles,
    config: BSSFPConfig,
) -> np.ndarray:
    path = Path(phantom_path)
    if not path.is_file():
        raise FileNotFoundError(f"Could not find cardiac phantom grid: {path}")
    with np.load(path) as archive:
        required = ("tissue_labels", "X_m", "Y_m")
        missing = set(required).difference(archive.files)
        if missing:
            raise KeyError(f"Missing arrays in cardiac phantom grid: {sorted(missing)}")
        labels = np.asarray(archive["tissue_labels"], dtype=np.uint8)
        x_m = np.asarray(archive["X_m"], dtype=np.float32)
        y_m = np.asarray(archive["Y_m"], dtype=np.float32)
    if labels.ndim != 2 or x_m.shape != labels.shape or y_m.shape != labels.shape:
        raise ValueError("Cardiac grid labels and coordinates must share a 2D shape.")
    mask = labels != 0
    if int(np.count_nonzero(mask)) != prepared.tissue_labels.size:
        raise ValueError("Cardiac grid mask does not match the particle array length.")
    if not np.array_equal(labels[mask], prepared.tissue_labels):
        raise ValueError(
            "Particle labels do not match row-major non-background grid order."
        )
    particle_xy = prepared.initial_position[:, :2]
    grid_xy = np.column_stack((x_m[mask], y_m[mask]))
    if not np.allclose(particle_xy, grid_xy, rtol=0.0, atol=1e-7):
        raise ValueError(
            "Particle coordinates do not match row-major cardiac grid coordinates."
        )

    x_centers_m = (
        np.arange(config.n_readout_samples, dtype=np.float64)
        - (config.n_readout_samples - 1) / 2.0
    ) * (config.fov_x_mm / 1000.0 / config.n_readout_samples)
    y_centers_m = (
        np.arange(config.n_phase_encode_lines, dtype=np.float64)
        - (config.n_phase_encode_lines - 1) / 2.0
    ) * (config.fov_y_mm / 1000.0 / config.n_phase_encode_lines)
    source_x = x_m[0, :]
    source_y = y_m[:, 0]
    x_indices = np.abs(source_x[np.newaxis, :] - x_centers_m[:, np.newaxis]).argmin(
        axis=1
    )
    y_indices = np.abs(source_y[np.newaxis, :] - y_centers_m[:, np.newaxis]).argmin(
        axis=1
    )
    return labels[np.ix_(y_indices, x_indices)]


def reconstruct_image(kspace: np.ndarray) -> np.ndarray:
    """Reconstruct image data from CMRsim's positive-phase k-space convention."""
    data = np.asarray(kspace, dtype=np.complex128)
    if data.ndim != 2 or min(data.shape) == 0:
        raise ValueError("kspace must be a non-empty 2D array.")
    image = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(data)))
    return (image / data.size).astype(np.complex64)


def run_bssfp_readout(
    npz_path: str | Path = DEFAULT_PREPARED_PARTICLES_PATH,
    *,
    phantom_path: str | Path = DEFAULT_PHANTOM_GRID_PATH,
    config: BSSFPConfig = DEFAULT_CONFIG,
    ti_fill_override_ms: float | None = None,
) -> BSSFPReadoutResult:
    """Run LFA catalysis and a linearly ordered, single-shot bSSFP readout."""
    config.validate()
    prepared = load_prepared_particles(npz_path)
    wait_duration_ms = _get_pre_readout_wait_ms(
        prepared, config, ti_fill_override_ms=ti_fill_override_ms
    )
    tissue_labels = _load_phantom_grid(phantom_path, prepared, config)

    if prepared.mode == "T2STIR":
        initial_magnetization = _run_preparation_wait(
            prepared, wait_duration_ms, config
        )
    else:
        initial_magnetization = prepared.magnetization
    lfa_magnetization = _run_lfa_train(
        prepared, config, initial_magnetization
    )
    kspace, _ = _run_readout(prepared, lfa_magnetization, config)
    image = reconstruct_image(kspace)
    center_sample_time_ms = (
        wait_duration_ms
        + config.n_lfa_pulses * config.tr_ms
        + config.n_lines_before_center * config.tr_ms
        + config.te_ms
    )
    center_sample_offset_ms = center_sample_time_ms - prepared.ti_fat_ms
    return BSSFPReadoutResult(
        kspace=kspace,
        image_complex=image,
        image_magnitude=np.abs(image).astype(np.float32),
        tissue_labels=tissue_labels,
        kx_cycles_per_m=(
            np.arange(config.n_readout_samples, dtype=np.float32)
            - config.n_readout_samples // 2
        )
        / (config.fov_x_mm / 1000.0),
        ky_cycles_per_m=(
            np.arange(config.n_phase_encode_lines, dtype=np.float32)
            - config.n_lines_before_center
        )
        / (config.fov_y_mm / 1000.0),
        center_sample_time_ms=center_sample_time_ms,
        center_sample_offset_ms=center_sample_offset_ms,
        ti_fat_ms=prepared.ti_fat_ms,
        wait_duration_ms=wait_duration_ms,
        te_prep_ms=prepared.te_prep_ms,
        mode=prepared.mode,
        config=config,
    )


def save_result(
    result: BSSFPReadoutResult, output_path: str | Path
) -> Path:
    """Save reconstructed image, k-space, labels, and timing as a compressed NPZ."""
    path = Path(output_path)
    if path.suffix.lower() != ".npz":
        path = path.with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        kspace=result.kspace,
        image_complex=result.image_complex,
        image_magnitude=result.image_magnitude,
        tissue_labels=result.tissue_labels,
        kx_cycles_per_m=result.kx_cycles_per_m,
        ky_cycles_per_m=result.ky_cycles_per_m,
        te_prep_ms=np.float32(result.te_prep_ms),
        wait_duration_ms=np.float32(result.wait_duration_ms),
        ti_fat_ms=np.float32(result.ti_fat_ms),
        center_sample_time_ms=np.float32(result.center_sample_time_ms),
        center_sample_offset_ms=np.float32(result.center_sample_offset_ms),
        mode=np.asarray(result.mode),
        n_lfa_pulses=np.int32(result.config.n_lfa_pulses),
        n_lines_before_center=np.int32(result.config.n_lines_before_center),
        flip_angle_deg=np.float32(result.config.flip_angle_deg),
        tr_ms=np.float32(result.config.tr_ms),
        te_ms=np.float32(result.config.te_ms),
        fov_x_mm=np.float32(result.config.fov_x_mm),
        fov_y_mm=np.float32(result.config.fov_y_mm),
        phase_encoding_order=np.asarray(result.config.phase_encoding_order),
        n_phase_encode_lines=np.int32(result.config.n_phase_encode_lines),
        off_resonance_hz=np.float32(result.config.off_resonance_hz),
    )
    return path


def save_overview_figure(
    result: BSSFPReadoutResult, output_path: str | Path
) -> Path:
    """Save phantom, reconstructed image, k-space, and tissue-signal overview."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    config = result.config
    extent = (
        -config.fov_x_mm / 2.0,
        config.fov_x_mm / 2.0,
        -config.fov_y_mm / 2.0,
        config.fov_y_mm / 2.0,
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    label_cmap = ListedColormap(
        ("black", "royalblue", "gold", "orangered", "limegreen")
    )
    label_norm = BoundaryNorm(np.arange(-0.5, 5.5, 1.0), label_cmap.N)
    phantom_image = axes[0, 0].imshow(
        result.tissue_labels,
        origin="lower",
        extent=extent,
        interpolation="nearest",
        cmap=label_cmap,
        norm=label_norm,
        aspect="equal",
    )
    axes[0, 0].set_title("Tissue labels (readout grid)")
    axes[0, 0].set_xlabel("x (mm)")
    axes[0, 0].set_ylabel("y (mm)")
    fig.colorbar(phantom_image, ax=axes[0, 0], ticks=range(5), shrink=0.8)

    image_plot = axes[0, 1].imshow(
        result.image_magnitude,
        origin="lower",
        extent=extent,
        interpolation="nearest",
        cmap="gray",
        aspect="equal",
    )
    axes[0, 1].set_title(f"{result.mode}-bSSFP reconstructed magnitude")
    axes[0, 1].set_xlabel("x (mm)")
    axes[0, 1].set_ylabel("y (mm)")
    fig.colorbar(image_plot, ax=axes[0, 1], shrink=0.8)

    kspace_plot = axes[1, 0].imshow(
        np.log10(np.abs(result.kspace) + 1e-8),
        origin="lower",
        aspect="auto",
        cmap="magma",
    )
    axes[1, 0].set_title("log10 |k-space| (linear phase order)")
    axes[1, 0].set_xlabel("Readout sample")
    axes[1, 0].set_ylabel("Acquired phase-encoding line")
    fig.colorbar(kspace_plot, ax=axes[1, 0], shrink=0.8)

    tissue_names = {
        1: "LV blood",
        2: "Normal myocardium",
        3: "Edema",
        4: "Fat",
    }
    tissue_means = []
    tissue_ticks = []
    for label, name in tissue_names.items():
        mask = result.tissue_labels == label
        if np.any(mask):
            tissue_means.append(float(np.mean(result.image_magnitude[mask])))
            tissue_ticks.append(name)
    axes[1, 1].bar(tissue_ticks, tissue_means, color=("royalblue", "gold", "orangered", "limegreen")[:len(tissue_ticks)])
    axes[1, 1].set_title("Mean reconstructed magnitude by tissue")
    axes[1, 1].set_ylabel("Relative signal (a.u.)")
    axes[1, 1].tick_params(axis="x", rotation=20)
    fig.suptitle(
        f"Single-shot {result.mode}-bSSFP: "
        f"center sample {result.center_sample_time_ms:.2f} ms "
        f"after preparation"
    )
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def save_timing_figure(
    result: BSSFPReadoutResult, output_path: str | Path
) -> Path:
    """Save a timing diagram showing the prepared wait and center-line sample."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    config = result.config
    lfa_start_ms = result.wait_duration_ms
    lfa_end_ms = lfa_start_ms + config.n_lfa_pulses * config.tr_ms
    line_sample_times_ms = (
        lfa_end_ms
        + config.te_ms
        + np.arange(config.n_phase_encode_lines) * config.tr_ms
    )
    center_index = config.n_lines_before_center

    fig, axis = plt.subplots(figsize=(12, 4.5), constrained_layout=True)
    axis.broken_barh(
        [(0.0, result.wait_duration_ms)],
        (25, 8),
        facecolors="lightgray",
    )
    axis.broken_barh(
        [(lfa_start_ms, lfa_end_ms - lfa_start_ms)],
        (25, 8),
        facecolors="steelblue",
    )
    axis.scatter(
        line_sample_times_ms[:center_index],
        np.full(center_index, 12.0),
        color="darkorange",
        s=22,
        label="Lines before center",
        zorder=3,
    )
    axis.scatter(
        line_sample_times_ms[center_index + 1 :],
        np.full(config.n_phase_encode_lines - center_index - 1, 12.0),
        color="slategray",
        s=22,
        label="Lines after center",
        zorder=3,
    )
    axis.scatter(
        [result.center_sample_time_ms],
        [12.0],
        marker="*",
        color="crimson",
        s=180,
        label="K-space center sample",
        zorder=4,
    )
    if result.mode == "T2STIR":
        axis.axvline(
            result.ti_fat_ms,
            color="seagreen",
            linestyle="--",
            linewidth=1.8,
            label="Nominal TI_fat",
        )
    axis.axvline(
        result.center_sample_time_ms,
        color="crimson",
        linestyle=":",
        linewidth=1.2,
    )
    axis.set_yticks((12, 29), ("Readout echoes", "Preparation timing"))
    axis.set_xlabel(f"Time after the end of {result.mode} preparation (ms)")
    if result.mode == "T2STIR":
        axis.set_title("T2STIR-bSSFP timing: calculated TI_fill before LFA")
    else:
        axis.set_title("T2p-bSSFP timing: baseline has no post-preparation wait")
    axis.set_xlim(0.0, line_sample_times_ms[-1] + config.tr_ms)
    axis.grid(axis="x", alpha=0.25)
    center_label = (
        f"Center ADC = {result.center_sample_time_ms:.2f} ms "
        f"(offset {result.center_sample_offset_ms:+.2f} ms)"
        if result.mode == "T2STIR"
        else f"Center ADC = {result.center_sample_time_ms:.2f} ms"
    )
    legend_handles = [
        Patch(
            facecolor="lightgray",
            label=(
                "Calculated TI_fill"
                if result.mode == "T2STIR"
                else "Saved post-preparation wait"
            ),
        ),
        Patch(facecolor="steelblue", label="LFA train"),
        Line2D(
            [0],
            [0],
            marker="*",
            color="crimson",
            linestyle=":",
            markersize=11,
            label=center_label,
        ),
    ]
    if result.mode == "T2STIR":
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color="seagreen",
                linestyle="--",
                label=f"TI_fat = {result.ti_fat_ms:.2f} ms",
            )
        )
    axis.legend(handles=legend_handles, loc="upper left", ncol=2, fontsize=8)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def save_comparison_figure(
    t2stir_result: BSSFPReadoutResult,
    t2p_result: BSSFPReadoutResult,
    output_path: str | Path,
) -> Path:
    """Save matched-scale T2STIR/T2p images and tissue-signal comparison."""
    if t2stir_result.mode != "T2STIR" or t2p_result.mode != "T2p":
        raise ValueError("Comparison requires T2STIR first and T2p second.")
    if t2stir_result.config != t2p_result.config:
        raise ValueError("T2STIR and T2p results must use identical readout settings.")
    if t2stir_result.image_magnitude.shape != t2p_result.image_magnitude.shape:
        raise ValueError("T2STIR and T2p image matrices must match.")
    if not np.array_equal(t2stir_result.tissue_labels, t2p_result.tissue_labels):
        raise ValueError("T2STIR and T2p tissue-label grids must match.")

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    extent = (
        -t2stir_result.config.fov_x_mm / 2.0,
        t2stir_result.config.fov_x_mm / 2.0,
        -t2stir_result.config.fov_y_mm / 2.0,
        t2stir_result.config.fov_y_mm / 2.0,
    )
    tissue_names = {
        1: "LV blood",
        2: "Normal myocardium",
        3: "Edema",
        4: "Fat",
    }
    vmax = max(
        float(np.max(t2stir_result.image_magnitude)),
        float(np.max(t2p_result.image_magnitude)),
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    for axis, result in zip(
        axes[0], (t2stir_result, t2p_result), strict=True
    ):
        image_plot = axis.imshow(
            result.image_magnitude,
            origin="lower",
            extent=extent,
            interpolation="nearest",
            cmap="gray",
            vmin=0.0,
            vmax=vmax,
            aspect="equal",
        )
        axis.set_title(
            f"{result.mode} (wait {result.wait_duration_ms:.2f} ms)"
        )
        axis.set_xlabel("x (mm)")
        axis.set_ylabel("y (mm)")
    fig.colorbar(image_plot, ax=axes[0, :], label="Magnitude (a.u.)", shrink=0.85)

    labels = t2stir_result.tissue_labels
    present_tissues = [
        label for label in tissue_names if np.any(labels == label)
    ]
    x_positions = np.arange(len(present_tissues), dtype=np.float64)
    width = 0.36
    for offset, result, name in (
        (-width / 2.0, t2stir_result, "T2STIR"),
        (width / 2.0, t2p_result, "T2p"),
    ):
        means = [
            float(np.mean(result.image_magnitude[labels == label]))
            for label in present_tissues
        ]
        axes[1, 0].bar(
            x_positions + offset,
            means,
            width,
            label=name,
            color="royalblue" if name == "T2STIR" else "darkorange",
        )
    axes[1, 0].set_xticks(
        x_positions,
        [tissue_names[label] for label in present_tissues],
        rotation=20,
        ha="right",
    )
    axes[1, 0].set_ylabel("Mean magnitude (a.u.)")
    axes[1, 0].set_title("Mean signal by tissue (shared scale)")
    axes[1, 0].legend()
    axes[1, 1].axis("off")
    axes[1, 1].text(
        0.0,
        0.95,
        "Same bSSFP readout settings for both preparations.\n"
        f"T2STIR center sample: "
        f"{t2stir_result.center_sample_time_ms:.2f} ms after preparation.\n"
        f"T2p center sample: {t2p_result.center_sample_time_ms:.2f} ms "
        "after preparation.\n"
        "T2STIR TI_fill is calculated from its readout settings.\n"
        "T2p uses its saved zero-wait baseline; no TI_fill is added.\n"
        "Differences include the distinct preparation-to-readout delays.",
        va="top",
        transform=axes[1, 1].transAxes,
    )
    fig.suptitle("T2STIR-bSSFP vs T2p-bSSFP")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def save_phase_line_comparison_figure(
    results: Sequence[BSSFPReadoutResult],
    output_path: str | Path,
) -> Path:
    """Save shared-scale T2STIR images and signal summaries across line counts."""
    if len(results) < 2:
        raise ValueError("At least two readout results are required.")
    if any(result.mode != "T2STIR" for result in results):
        raise ValueError("Phase-line comparison requires T2STIR readout results.")
    line_counts = [result.config.n_phase_encode_lines for result in results]
    if len(set(line_counts)) != len(line_counts):
        raise ValueError("Each comparison result must use a unique line count.")

    reference_config = results[0].config
    for result in results:
        config = result.config
        if (
            replace(
                config,
                n_phase_encode_lines=reference_config.n_phase_encode_lines,
                n_lines_before_center=reference_config.n_lines_before_center,
            )
            != reference_config
        ):
            raise ValueError(
                "Comparison results must share all settings except phase-line "
                "count and lines before center."
            )
        if result.image_magnitude.shape != (
            config.n_phase_encode_lines,
            config.n_readout_samples,
        ):
            raise ValueError("Image shape does not match its readout settings.")

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    extent = (
        -reference_config.fov_x_mm / 2.0,
        reference_config.fov_x_mm / 2.0,
        -reference_config.fov_y_mm / 2.0,
        reference_config.fov_y_mm / 2.0,
    )
    def area_normalized_magnitude(result: BSSFPReadoutResult) -> np.ndarray:
        pixel_area_mm2 = (
            result.config.fov_x_mm
            / result.config.n_readout_samples
            * result.config.fov_y_mm
            / result.config.n_phase_encode_lines
        )
        return result.image_magnitude / pixel_area_mm2

    display_images = [area_normalized_magnitude(result) for result in results]
    vmax = max(float(np.max(image)) for image in display_images)
    fig = plt.figure(
        figsize=(6.0 * len(results), 9.0),
        constrained_layout=True,
    )
    grid = fig.add_gridspec(
        2,
        len(results),
        height_ratios=(1.35, 1.0),
    )
    image_axes = [
        fig.add_subplot(grid[0, index]) for index in range(len(results))
    ]
    signal_axis = fig.add_subplot(grid[1, :])
    tissue_names = {
        1: "LV blood",
        2: "Normal myocardium",
        3: "Edema",
        4: "Fat",
    }
    image_plots = []
    for axis, result, display_image in zip(
        image_axes, results, display_images, strict=True
    ):
        config = result.config
        image_plots.append(
            axis.imshow(
                display_image,
                origin="lower",
                extent=extent,
                interpolation="nearest",
                cmap="gray",
                vmin=0.0,
                vmax=vmax,
                aspect="equal",
            )
        )
        pixel_x_mm = config.fov_x_mm / config.n_readout_samples
        pixel_y_mm = config.fov_y_mm / config.n_phase_encode_lines
        axis.set_title(
            f"{config.n_phase_encode_lines} phase lines "
            f"({pixel_x_mm:.2f} x {pixel_y_mm:.2f} mm pixels)\n"
            f"TI_fill {result.wait_duration_ms:.2f} ms"
        )
        axis.set_xlabel("x (mm)")
        axis.set_ylabel("y (mm)")
    fig.colorbar(
        image_plots[0],
        ax=image_axes,
        label="Area-normalized magnitude (a.u./mm^2)",
        shrink=0.85,
    )

    x_positions = np.arange(len(tissue_names), dtype=np.float64)
    width = 0.8 / len(results)
    colors = plt.get_cmap("viridis")(np.linspace(0.12, 0.88, len(results)))
    for result_index, (result, color) in enumerate(zip(results, colors, strict=True)):
        offset = (result_index - (len(results) - 1) / 2.0) * width
        means = [
            float(
                np.mean(
                    display_images[result_index][result.tissue_labels == label]
                )
            )
            if np.any(result.tissue_labels == label)
            else 0.0
            for label in tissue_names
        ]
        signal_axis.bar(
            x_positions + offset,
            means,
            width,
            label=f"{result.config.n_phase_encode_lines} lines",
            color=color,
        )
    signal_axis.set_xticks(
        x_positions,
        list(tissue_names.values()),
        rotation=15,
        ha="right",
    )
    signal_axis.set_ylabel("Mean magnitude / pixel area (a.u./mm^2)")
    signal_axis.set_title("Mean signal by tissue")
    signal_axis.legend()
    fig.suptitle("T2STIR-bSSFP phase-encode resolution comparison")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def compute_tissue_contrast_ratios(
    result: BSSFPReadoutResult,
) -> dict[str, float]:
    """Compute tissue mean-signal ratios; these are not noise-normalized CNRs."""
    if result.image_magnitude.shape != result.tissue_labels.shape:
        raise ValueError("Image and tissue-label grids must have matching shapes.")

    labels = {
        "normal myocardium": 2,
        "edema": 3,
        "fat": 4,
        "blood": 1,
    }
    means = {}
    for tissue, label in labels.items():
        mask = result.tissue_labels == label
        if not np.any(mask):
            raise ValueError(f"No pixels are available for tissue {tissue!r}.")
        means[tissue] = float(np.mean(result.image_magnitude[mask]))
    normal_signal = means["normal myocardium"]
    if normal_signal <= 0.0:
        raise ValueError("Normal-myocardium mean signal must be positive.")
    return {
        "Edema / normal myocardium": means["edema"] / normal_signal,
        "Fat / normal myocardium": means["fat"] / normal_signal,
        "Blood / normal myocardium": means["blood"] / normal_signal,
    }


def save_phase_line_contrast_figure(
    results: Sequence[BSSFPReadoutResult],
    output_path: str | Path,
) -> Path:
    """Save tissue signal ratios for each T2STIR phase-line configuration."""
    if len(results) < 2:
        raise ValueError("At least two readout results are required.")
    if any(result.mode != "T2STIR" for result in results):
        raise ValueError("Contrast comparison requires T2STIR readout results.")
    line_counts = [result.config.n_phase_encode_lines for result in results]
    if len(set(line_counts)) != len(line_counts):
        raise ValueError("Each comparison result must use a unique line count.")

    metrics = [compute_tissue_contrast_ratios(result) for result in results]
    metric_names = tuple(metrics[0])
    if any(tuple(item) != metric_names for item in metrics[1:]):
        raise ValueError("Contrast metrics must match across results.")

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    positions = np.arange(len(metric_names), dtype=np.float64)
    width = 0.8 / len(results)
    colors = plt.get_cmap("viridis")(np.linspace(0.12, 0.88, len(results)))
    fig, axis = plt.subplots(figsize=(11, 6), constrained_layout=True)
    for result_index, (result, values, color) in enumerate(
        zip(results, metrics, colors, strict=True)
    ):
        offset = (result_index - (len(results) - 1) / 2.0) * width
        bars = axis.bar(
            positions + offset,
            [values[name] for name in metric_names],
            width,
            label=f"{result.config.n_phase_encode_lines} lines",
            color=color,
        )
        axis.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    axis.axhline(1.0, color="black", linestyle="--", linewidth=1.0, alpha=0.6)
    axis.set_xticks(positions, metric_names, rotation=12, ha="right")
    axis.set_ylabel("Mean signal ratio (unitless)")
    axis.set_title("Mean signal ratios (not CNR)")
    axis.legend(title="Phase-encode lines")
    fig.suptitle("T2STIR-bSSFP tissue contrast by phase-line count")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


__all__ = [
    "PreparedParticles",
    "BSSFPReadoutResult",
    "load_prepared_particles",
    "reconstruct_image",
    "run_bssfp_readout",
    "save_result",
    "save_overview_figure",
    "save_timing_figure",
    "save_comparison_figure",
    "save_phase_line_comparison_figure",
    "compute_tissue_contrast_ratios",
    "save_phase_line_contrast_figure",
]
