"""CMRsim execution, phantom handling, and tissue-wise summaries."""

from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from time import perf_counter

import cmrsim
import numpy as np
import tensorflow as tf
from cmrsim.bloch.submodules import OffResonance

from .config import (
    DEFAULT_B1_MAX_MT,
    DEFAULT_DEVICE,
    DEFAULT_DT_MS,
    DEFAULT_N_LINES_BEFORE_CENTER,
    DEFAULT_PHANTOM_PARTICLES_PATH,
    DEFAULT_R_LFA,
    DEFAULT_SPOILER_AXIS,
    DEFAULT_SPOILER_DURATION_MS,
    DEFAULT_SPOILER_GRAD_MT_M,
    DEFAULT_TE_PREP_MS,
    DEFAULT_TR_BSSFP_MS,
    GAMMA_RAD_PER_MS_MT,
    LABEL_EDEMA,
    LABEL_FAT,
    LABEL_LV_BLOOD,
    LABEL_NORMAL_MYO,
    TISSUE_NAMES,
    TISSUE_PARAMS_3T,
)
from .sequence import T2STIRSequenceWaveforms, build_t2stir_waveforms


@dataclass(frozen=True)
class TissueStats:
    """Magnetization summary for one tissue label."""

    label: int
    name: str
    count: int
    mz_mean: float
    mz_std: float
    mz_abs_mean: float
    mxy_mean: float
    mxy_std: float
    mean_mxy_vec_mag: float


@dataclass
class T2STIRSimulationResult:
    """Prepared particle states and metadata from a T2STIR simulation."""

    waveforms: T2STIRSequenceWaveforms
    final_magnetization: np.ndarray
    final_position: np.ndarray
    tissue_labels: np.ndarray
    T1: np.ndarray
    T2: np.ndarray
    M0: np.ndarray
    tissue_stats: dict[str, TissueStats]
    elapsed_seconds: float


_PARTICLE_KEYS = (
    "initial_position",
    "magnetization",
    "T1",
    "T2",
    "M0",
    "tissue_labels",
)


def _real_scalar(name: str, value: Real, *, positive: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    if positive and result <= 0.0:
        raise ValueError(f"{name} must be greater than zero.")
    return result


def _validate_particles(particles: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    missing = set(_PARTICLE_KEYS).difference(particles)
    if missing:
        raise KeyError(f"Missing particle arrays: {sorted(missing)}")
    arrays = {
        "initial_position": np.asarray(particles["initial_position"], dtype=np.float32),
        "magnetization": np.asarray(particles["magnetization"], dtype=np.complex64),
        "T1": np.asarray(particles["T1"], dtype=np.float32),
        "T2": np.asarray(particles["T2"], dtype=np.float32),
        "M0": np.asarray(particles["M0"], dtype=np.float32),
        "tissue_labels": np.asarray(particles["tissue_labels"], dtype=np.uint8),
    }
    n_particles = arrays["T1"].size
    expected_shapes = {
        "initial_position": (n_particles, 3),
        "magnetization": (n_particles, 3),
        "T1": (n_particles,),
        "T2": (n_particles,),
        "M0": (n_particles,),
        "tissue_labels": (n_particles,),
    }
    for key, expected_shape in expected_shapes.items():
        if arrays[key].shape != expected_shape:
            raise ValueError(
                f"{key} must have shape {expected_shape}, got {arrays[key].shape}."
            )
    for key in ("initial_position", "magnetization", "T1", "T2", "M0"):
        if not np.all(np.isfinite(arrays[key])):
            raise ValueError(f"{key} must contain only finite values.")
    if np.any(arrays["T1"] <= 0.0) or np.any(arrays["T2"] <= 0.0):
        raise ValueError("All particle T1 and T2 values must be positive.")
    if n_particles == 0:
        raise ValueError("At least one particle is required.")
    return arrays


def load_phantom_particles(
    npz_path: str | Path = DEFAULT_PHANTOM_PARTICLES_PATH,
) -> dict[str, np.ndarray]:
    """Load and validate the exported Phase 2 CMRsim particle arrays."""
    path = Path(npz_path)
    if not path.is_file():
        raise FileNotFoundError(f"Could not find phantom particle file: {path}")
    with np.load(path) as archive:
        missing = set(_PARTICLE_KEYS).difference(archive.files)
        if missing:
            raise KeyError(f"Missing arrays in phantom file: {sorted(missing)}")
        particles = {key: archive[key] for key in _PARTICLE_KEYS}
    return _validate_particles(particles)


def make_single_spin_particles(
    t1_ms: float,
    t2_ms: float,
    m0: float = 1.0,
    position: tuple[float, float, float] = (0.0, 0.0, 0.0),
    label: int = 0,
    initial_mz: float = 1.0,
    initial_mplus: complex = 0.0 + 0.0j,
) -> dict[str, np.ndarray]:
    """Create one validated particle using CMRsim's [M+, M-, Mz] convention."""
    t1_ms = _real_scalar("t1_ms", t1_ms, positive=True)
    t2_ms = _real_scalar("t2_ms", t2_ms, positive=True)
    m0 = _real_scalar("m0", m0)
    initial_mz = _real_scalar("initial_mz", initial_mz)
    position_array = np.asarray(position, dtype=np.float64)
    if position_array.shape != (3,) or not np.all(np.isfinite(position_array)):
        raise ValueError("position must contain three finite coordinates.")
    if isinstance(label, (bool, np.bool_)) or not isinstance(
        label, (Integral, np.integer)
    ):
        raise TypeError("label must be an integer in the uint8 range.")
    if not 0 <= int(label) <= np.iinfo(np.uint8).max:
        raise ValueError("label must be in the uint8 range.")
    initial_mplus = complex(initial_mplus)
    if not np.isfinite(initial_mplus.real) or not np.isfinite(initial_mplus.imag):
        raise ValueError("initial_mplus must be finite.")
    return {
        "initial_position": position_array.astype(np.float32)[np.newaxis, :],
        "magnetization": np.array(
            [[initial_mplus, np.conj(initial_mplus), initial_mz]],
            dtype=np.complex64,
        ),
        "T1": np.array([t1_ms], dtype=np.float32),
        "T2": np.array([t2_ms], dtype=np.float32),
        "M0": np.array([m0], dtype=np.float32),
        "tissue_labels": np.array([label], dtype=np.uint8),
    }


def make_reference_4tissue_particles() -> dict[str, np.ndarray]:
    """Create one origin particle for each modeled Phase 2 tissue."""
    labels = (
        LABEL_LV_BLOOD,
        LABEL_NORMAL_MYO,
        LABEL_EDEMA,
        LABEL_FAT,
    )
    tissue_names = ("lv_blood", "normal_myo", "edema", "fat")
    particles = {
        name: [] for name in _PARTICLE_KEYS
    }
    for label, name in zip(labels, tissue_names):
        params = TISSUE_PARAMS_3T[name]
        one = make_single_spin_particles(
            t1_ms=params["T1_ms"],
            t2_ms=params["T2_ms"],
            m0=params["M0"],
            label=label,
        )
        for key in _PARTICLE_KEYS:
            particles[key].append(one[key])
    return {
        key: np.concatenate(parts, axis=0)
        for key, parts in particles.items()
    }


def sample_phantom_particles(
    particles: dict[str, np.ndarray],
    labels: tuple[int, ...] | list[int] | np.ndarray | None = None,
    max_per_tissue: int = 64,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Select a deterministic, spatially distributed random subset per label."""
    arrays = _validate_particles(particles)
    if isinstance(max_per_tissue, (bool, np.bool_)) or not isinstance(
        max_per_tissue, (Integral, np.integer)
    ):
        raise TypeError("max_per_tissue must be a positive integer.")
    if max_per_tissue <= 0:
        raise ValueError("max_per_tissue must be positive.")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(
        seed, (Integral, np.integer)
    ):
        raise TypeError("seed must be an integer.")
    selected_labels = (
        sorted(int(value) for value in np.unique(arrays["tissue_labels"]) if value != 0)
        if labels is None
        else [int(value) for value in labels]
    )
    if not selected_labels:
        raise ValueError("No tissue labels were selected.")
    rng = np.random.default_rng(int(seed))
    selected_indices: list[int] = []
    for label in selected_labels:
        if not 0 <= label <= np.iinfo(np.uint8).max:
            raise ValueError(f"Invalid tissue label: {label}")
        indices = np.flatnonzero(arrays["tissue_labels"] == label)
        if indices.size == 0:
            raise ValueError(f"No particles found for tissue label {label}.")
        if indices.size > max_per_tissue:
            indices = np.sort(
                rng.choice(indices, size=int(max_per_tissue), replace=False)
            )
        selected_indices.extend(indices.tolist())
    indices = np.asarray(sorted(selected_indices), dtype=np.int64)
    return {key: value[indices] for key, value in arrays.items()}


def run_bloch_waveforms(
    particles: dict[str, np.ndarray],
    waveforms: T2STIRSequenceWaveforms,
    device: str = DEFAULT_DEVICE,
    gamma: float = GAMMA_RAD_PER_MS_MT,
    batch_size: int | None = None,
    off_resonance_hz: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run CMRsim for a particle set and return final magnetization/position."""
    arrays = _validate_particles(particles)
    gamma = _real_scalar("gamma", gamma, positive=True)
    if batch_size is not None:
        if isinstance(batch_size, (bool, np.bool_)) or not isinstance(
            batch_size, (Integral, np.integer)
        ):
            raise TypeError("batch_size must be a positive integer or None.")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        batch_size = int(batch_size)
    off_resonance_hz = (
        waveforms.off_resonance_hz
        if off_resonance_hz is None
        else _real_scalar("off_resonance_hz", off_resonance_hz)
    )
    if not device:
        raise ValueError("device must be a non-empty TensorFlow device name.")

    n_particles = arrays["T1"].size
    n_t = waveforms.time_grid_ms.size
    if waveforms.rf_waveforms_mt.shape != (1, n_t):
        raise ValueError("RF waveform shape must be (1, len(time_grid_ms)).")
    if waveforms.gradient_waveforms_mt_m.shape != (1, n_t, 3):
        raise ValueError(
            "Gradient waveform shape must be (1, len(time_grid_ms), 3)."
        )
    if not np.all(np.diff(waveforms.time_grid_ms) > 0.0):
        raise ValueError("time_grid_ms must be strictly increasing.")

    submodules = ()
    off_res_mT = 0.0
    if off_resonance_hz != 0.0:
        gamma_cycles_per_ms_mT = gamma / (2.0 * np.pi)
        off_res_mT = off_resonance_hz / (
            1000.0 * gamma_cycles_per_ms_mT
        )
        submodules = (
            OffResonance(
                gamma=gamma_cycles_per_ms_mT,
                device=device,
            ),
        )
    operator = cmrsim.bloch.GeneralBlochOperator(
        name=f"t2stir_{waveforms.mode.lower()}",
        gamma=gamma,
        time_grid=tf.constant(waveforms.time_grid_ms, dtype=tf.float32),
        rf_waveforms=tf.constant(waveforms.rf_waveforms_mt, dtype=tf.complex64),
        gradient_waveforms=tf.constant(
            waveforms.gradient_waveforms_mt_m, dtype=tf.float32
        ),
        submodules=submodules,
        device=device,
    )

    chunk_size = n_particles if batch_size is None else batch_size
    magnetization_chunks: list[np.ndarray] = []
    position_chunks: list[np.ndarray] = []
    for start in range(0, n_particles, chunk_size):
        stop = min(start + chunk_size, n_particles)
        call_args = {
            "initial_position": tf.constant(
                arrays["initial_position"][start:stop], dtype=tf.float32
            ),
            "magnetization": tf.constant(
                arrays["magnetization"][start:stop], dtype=tf.complex64
            ),
            "T1": tf.constant(arrays["T1"][start:stop], dtype=tf.float32),
            "T2": tf.constant(arrays["T2"][start:stop], dtype=tf.float32),
            "M0": tf.constant(arrays["M0"][start:stop], dtype=tf.float32),
        }
        if off_resonance_hz != 0.0:
            call_args["off_res"] = tf.fill(
                (stop - start, 1),
                tf.constant(off_res_mT, dtype=tf.float32),
            )
        final_magnetization, final_position = operator(**call_args)
        magnetization_chunks.append(
            np.asarray(final_magnetization.numpy(), dtype=np.complex64).reshape(
                stop - start, 3
            )
        )
        position_chunks.append(
            np.asarray(final_position.numpy(), dtype=np.float32).reshape(
                stop - start, 3
            )
        )
    return (
        np.concatenate(magnetization_chunks, axis=0),
        np.concatenate(position_chunks, axis=0),
    )


def summarize_by_tissue(
    magnetization: np.ndarray, tissue_labels: np.ndarray
) -> dict[str, TissueStats]:
    """Summarize longitudinal and transverse magnetization by tissue label."""
    magnetization = np.asarray(magnetization, dtype=np.complex64)
    tissue_labels = np.asarray(tissue_labels, dtype=np.uint8)
    if magnetization.ndim != 2 or magnetization.shape[1] != 3:
        raise ValueError("magnetization must have shape (N, 3).")
    if tissue_labels.shape != (magnetization.shape[0],):
        raise ValueError("tissue_labels must have shape (N,).")
    stats: dict[str, TissueStats] = {}
    for label in np.unique(tissue_labels):
        mask = tissue_labels == label
        name = TISSUE_NAMES.get(int(label), f"label_{int(label)}")
        mz = magnetization[mask, 2].real.astype(np.float64)
        mxy = np.abs(magnetization[mask, 0]).astype(np.float64)
        mean_mplus = np.mean(magnetization[mask, 0])
        stats[name] = TissueStats(
            label=int(label),
            name=name,
            count=int(np.count_nonzero(mask)),
            mz_mean=float(np.mean(mz)),
            mz_std=float(np.std(mz)),
            mz_abs_mean=float(np.mean(np.abs(mz))),
            mxy_mean=float(np.mean(mxy)),
            mxy_std=float(np.std(mxy)),
            mean_mxy_vec_mag=float(np.abs(mean_mplus)),
        )
    return stats


def run_t2stir_preparation(
    particles: dict[str, np.ndarray] | None = None,
    npz_path: str | Path = DEFAULT_PHANTOM_PARTICLES_PATH,
    *,
    te_prep_ms: float = DEFAULT_TE_PREP_MS,
    wait_ms: float | None = None,
    use_ti_fill: bool = False,
    mode: str = "T2STIR",
    include_spoiler: bool = True,
    spoiler_duration_ms: float = DEFAULT_SPOILER_DURATION_MS,
    spoiler_grad_mt_m: float = DEFAULT_SPOILER_GRAD_MT_M,
    spoiler_axis: str = DEFAULT_SPOILER_AXIS,
    dt_ms: float = DEFAULT_DT_MS,
    b1_max_mt: float = DEFAULT_B1_MAX_MT,
    phase_offsets_rad: tuple[float, ...] | None = None,
    fm_sign: float = 1.0,
    off_resonance_hz: float = 0.0,
    compact_delays: bool = True,
    r_lfa: int = DEFAULT_R_LFA,
    n_lines_before_center: int = DEFAULT_N_LINES_BEFORE_CENTER,
    tr_bssfp_ms: float = DEFAULT_TR_BSSFP_MS,
    device: str = DEFAULT_DEVICE,
    gamma: float = GAMMA_RAD_PER_MS_MT,
    batch_size: int | None = None,
) -> T2STIRSimulationResult:
    """Build and execute a full preparation sequence and return its results."""
    particles = (
        load_phantom_particles(npz_path)
        if particles is None
        else _validate_particles(particles)
    )
    waveforms = build_t2stir_waveforms(
        te_prep_ms=te_prep_ms,
        wait_ms=wait_ms,
        use_ti_fill=use_ti_fill,
        mode=mode,
        include_spoiler=include_spoiler,
        spoiler_duration_ms=spoiler_duration_ms,
        spoiler_grad_mt_m=spoiler_grad_mt_m,
        spoiler_axis=spoiler_axis,
        dt_ms=dt_ms,
        b1_max_mt=b1_max_mt,
        phase_offsets_rad=phase_offsets_rad,
        fm_sign=fm_sign,
        off_resonance_hz=off_resonance_hz,
        compact_delays=compact_delays,
        r_lfa=r_lfa,
        n_lines_before_center=n_lines_before_center,
        tr_bssfp_ms=tr_bssfp_ms,
    )
    start_time = perf_counter()
    final_magnetization, final_position = run_bloch_waveforms(
        particles=particles,
        waveforms=waveforms,
        device=device,
        gamma=gamma,
        batch_size=batch_size,
        off_resonance_hz=off_resonance_hz,
    )
    elapsed_seconds = perf_counter() - start_time
    tissue_stats = summarize_by_tissue(
        final_magnetization, particles["tissue_labels"]
    )
    return T2STIRSimulationResult(
        waveforms=waveforms,
        final_magnetization=final_magnetization,
        final_position=final_position,
        tissue_labels=particles["tissue_labels"],
        T1=particles["T1"].copy(),
        T2=particles["T2"].copy(),
        M0=particles["M0"].copy(),
        tissue_stats=tissue_stats,
        elapsed_seconds=elapsed_seconds,
    )


def save_prepared_particles(
    result: T2STIRSimulationResult, output_path: str | Path
) -> Path:
    """Save prepared particle states and sequence metadata to a compressed NPZ."""
    path = Path(output_path)
    if path.suffix.lower() != ".npz":
        path = path.with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        initial_position=result.final_position.astype(np.float32),
        magnetization=result.final_magnetization.astype(np.complex64),
        tissue_labels=result.tissue_labels.astype(np.uint8),
        T1=result.T1.astype(np.float32),
        T2=result.T2.astype(np.float32),
        M0=result.M0.astype(np.float32),
        te_prep_ms=np.float32(result.waveforms.te_prep_ms),
        wait_duration_ms=np.float32(result.waveforms.wait_duration_ms),
        ti_fat_ms=np.float32(result.waveforms.timing_plan.ti_fat_ms),
        ti_fill_ms=np.float32(result.waveforms.timing_plan.ti_fill_ms),
        mode=np.asarray(result.waveforms.mode),
        r_lfa=np.int32(result.waveforms.timing_plan.r_lfa),
        n_lines_before_center=np.int32(
            result.waveforms.timing_plan.n_lines_before_center
        ),
        tr_bssfp_ms=np.float32(result.waveforms.timing_plan.tr_bssfp_ms),
        spoiler_duration_ms=np.float32(
            result.waveforms.spoiler_duration_ms
        ),
    )
    return path


__all__ = [
    "T2STIRSimulationResult",
    "TissueStats",
    "load_phantom_particles",
    "make_reference_4tissue_particles",
    "make_single_spin_particles",
    "run_bloch_waveforms",
    "run_t2stir_preparation",
    "sample_phantom_particles",
    "save_prepared_particles",
    "summarize_by_tissue",
]
