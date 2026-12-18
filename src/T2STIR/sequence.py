"""Chronological T2STIR waveform assembly for CMRsim."""

from dataclasses import dataclass, replace
from numbers import Real

import numpy as np

from .config import (
    AFP_DURATION_MS,
    AHP_DURATION_MS,
    DEFAULT_B1_MAX_MT,
    DEFAULT_DT_MS,
    DEFAULT_N_LINES_BEFORE_CENTER,
    DEFAULT_R_LFA,
    DEFAULT_SPOILER_AXIS,
    DEFAULT_SPOILER_DURATION_MS,
    DEFAULT_SPOILER_GRAD_MT_M,
    DEFAULT_TE_PREP_MS,
    DEFAULT_TR_BSSFP_MS,
    DELTA_OMEGA_MAX_RAD_PER_MS,
    PHASE_OFFSETS_BY_MODE_RAD,
    RAHP_DURATION_MS,
    TAN_KAPPA,
    TANH_XI,
)
from .pulses import AdiabaticPulseSegment, build_afp, build_ahp, build_rahp
from .timing import T2STIRTimingPlan, build_t2stir_timing_plan


@dataclass(frozen=True)
class T2STIRSequenceWaveforms:
    """Waveforms and timing metadata for one T2STIR preparation."""

    mode: str
    te_prep_ms: float
    spoiler_duration_ms: float
    wait_duration_ms: float
    dt_ms: float
    compact_delays: bool
    time_grid_ms: np.ndarray
    rf_waveforms_mt: np.ndarray
    gradient_waveforms_mt_m: np.ndarray
    b1_amp_envelope_mt: np.ndarray
    freq_offset_khz: np.ndarray
    stage_boundaries_ms: dict[str, tuple[float, float]]
    timing_plan: T2STIRTimingPlan
    off_resonance_hz: float = 0.0


_STAGE_NAMES = (
    "rAHP",
    "gap1",
    "AFP1",
    "gap2",
    "AFP2",
    "gap3",
    "AHP",
    "spoiler",
    "wait",
)


def _finite_real(name: str, value: Real) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite.")
    return value


def _positive_real(name: str, value: Real) -> float:
    value = _finite_real(name, value)
    if value <= 0.0:
        raise ValueError(f"{name} must be greater than zero.")
    return value


def _interval_lengths(
    duration_ms: float, dt_ms: float, compact: bool
) -> np.ndarray:
    if duration_ms <= 0.0:
        return np.empty(0, dtype=np.float64)
    if compact:
        return np.array([duration_ms], dtype=np.float64)
    n_full_steps = int(np.floor(duration_ms / dt_ms + 1e-10))
    lengths = np.full(n_full_steps, dt_ms, dtype=np.float64)
    remainder = duration_ms - n_full_steps * dt_ms
    if remainder > 1e-9:
        lengths = np.append(lengths, remainder)
    elif lengths.size == 0:
        lengths = np.array([duration_ms], dtype=np.float64)
    return lengths


def _segment_part(
    name: str, segment: AdiabaticPulseSegment, off_resonance_hz: float
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_intervals = segment.time_ms.size
    return (
        name,
        np.full(n_intervals, segment.dt_ms, dtype=np.float64),
        segment.rf_complex_mt.astype(np.complex128),
        np.zeros((n_intervals, 3), dtype=np.float64),
        segment.b1_amp_mt,
        segment.delta_omega_rad_per_ms / (2.0 * np.pi)
        + off_resonance_hz / 1000.0,
    )


def _zero_part(
    name: str,
    duration_ms: float,
    dt_ms: float,
    compact: bool,
    off_resonance_hz: float,
    gradient_axis: int | None = None,
    gradient_mt_m: float = 0.0,
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lengths = _interval_lengths(duration_ms, dt_ms, compact)
    n_intervals = lengths.size
    rf = np.zeros(n_intervals, dtype=np.complex128)
    gradient = np.zeros((n_intervals, 3), dtype=np.float64)
    if gradient_axis is not None:
        gradient[:, gradient_axis] = gradient_mt_m
    b1 = np.zeros(n_intervals, dtype=np.float64)
    frequency = np.full(
        n_intervals, off_resonance_hz / 1000.0, dtype=np.float64
    )
    return name, lengths, rf, gradient, b1, frequency


def _intervals_to_knots(interval_values: np.ndarray) -> np.ndarray:
    """Encode interval averages as CMRsim's trapezoid-integrated knot values."""
    values = np.asarray(interval_values)
    if values.shape[0] == 0:
        return np.zeros((1, *values.shape[1:]), dtype=values.dtype)
    knots = np.empty((values.shape[0] + 1, *values.shape[1:]), dtype=values.dtype)
    knots[0] = values[0]
    for index in range(values.shape[0]):
        knots[index + 1] = 2.0 * values[index] - knots[index]
    return knots


def _assemble_waveforms(
    parts: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    timing_plan: T2STIRTimingPlan,
    mode: str,
    dt_ms: float,
    compact_delays: bool,
    spoiler_duration_ms: float,
    wait_duration_ms: float,
    off_resonance_hz: float,
) -> T2STIRSequenceWaveforms:
    interval_durations = np.concatenate([part[1] for part in parts])
    interval_rf = np.concatenate([part[2] for part in parts])
    interval_gradient = np.concatenate([part[3] for part in parts], axis=0)
    b1_envelope = np.concatenate([part[4] for part in parts])
    frequency_offset = np.concatenate([part[5] for part in parts])

    boundaries: dict[str, tuple[float, float]] = {}
    current_time_ms = 0.0
    for name, durations, *_ in parts:
        end_time_ms = current_time_ms + float(np.sum(durations))
        boundaries[name] = (current_time_ms, end_time_ms)
        current_time_ms = end_time_ms
    for name in _STAGE_NAMES:
        boundaries.setdefault(name, (current_time_ms, current_time_ms))

    time_grid_ms = np.concatenate(
        ([0.0], np.cumsum(interval_durations, dtype=np.float64))
    ).astype(np.float32)
    if time_grid_ms.size < 2 or not np.all(np.diff(time_grid_ms) > 0.0):
        raise ValueError("The assembled time grid must be strictly increasing.")
    rf_knots = _intervals_to_knots(interval_rf).astype(np.complex64)
    gradient_knots = _intervals_to_knots(interval_gradient).astype(np.float32)
    return T2STIRSequenceWaveforms(
        mode=mode,
        te_prep_ms=timing_plan.mbir4.realized_te_prep_ms,
        spoiler_duration_ms=spoiler_duration_ms,
        wait_duration_ms=wait_duration_ms,
        dt_ms=dt_ms,
        compact_delays=compact_delays,
        time_grid_ms=time_grid_ms,
        rf_waveforms_mt=rf_knots[np.newaxis, :],
        gradient_waveforms_mt_m=gradient_knots[np.newaxis, :, :],
        b1_amp_envelope_mt=b1_envelope.astype(np.float64),
        freq_offset_khz=frequency_offset.astype(np.float64),
        stage_boundaries_ms=boundaries,
        timing_plan=timing_plan,
        off_resonance_hz=off_resonance_hz,
    )


def _make_mbir4_parts(
    te_prep_ms: float,
    mode: str,
    dt_ms: float,
    b1_max_mt: float,
    phase_offsets_rad: tuple[float, ...] | None,
    fm_sign: float,
    off_resonance_hz: float,
    compact_delays: bool,
    xi: float = TANH_XI,
    kappa_rad: float = TAN_KAPPA,
) -> tuple[
    list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    T2STIRTimingPlan,
]:
    if mode not in PHASE_OFFSETS_BY_MODE_RAD:
        raise ValueError("mode must be either 'T2STIR' or 'T2p'.")
    if phase_offsets_rad is None:
        phase_offsets = PHASE_OFFSETS_BY_MODE_RAD[mode]
    else:
        phase_offsets = tuple(
            _finite_real("phase offset", value) for value in phase_offsets_rad
        )
        if len(phase_offsets) != 4:
            raise ValueError("phase_offsets_rad must contain four phase offsets.")
    dt_ms = _positive_real("dt_ms", dt_ms)
    b1_max_mt = _positive_real("b1_max_mt", b1_max_mt)
    fm_sign = _finite_real("fm_sign", fm_sign)
    off_resonance_hz = _finite_real("off_resonance_hz", off_resonance_hz)
    if not isinstance(compact_delays, (bool, np.bool_)):
        raise TypeError("compact_delays must be a boolean.")

    timing_plan = build_t2stir_timing_plan(
        te_prep_ms=te_prep_ms,
        dt_ms=dt_ms,
        rahp_ms=RAHP_DURATION_MS,
        afp_ms=AFP_DURATION_MS,
        ahp_ms=AHP_DURATION_MS,
        r_lfa=DEFAULT_R_LFA if mode == "T2STIR" else 0,
        n_lines_before_center=(
            DEFAULT_N_LINES_BEFORE_CENTER if mode == "T2STIR" else 0
        ),
    )
    common = {
        "dt_ms": dt_ms,
        "b1_max_mt": b1_max_mt,
        "delta_omega_max_rad_per_ms": DELTA_OMEGA_MAX_RAD_PER_MS,
        "xi": xi,
        "kappa_rad": kappa_rad,
        "fm_sign": fm_sign,
    }
    rahp = build_rahp(
        phase_offset_rad=phase_offsets[0], **common
    )
    afp1 = build_afp(
        phase_offset_rad=phase_offsets[1], **common
    )
    afp2 = build_afp(
        phase_offset_rad=phase_offsets[2], **common
    )
    ahp = build_ahp(
        phase_offset_rad=phase_offsets[3], **common
    )

    parts = [
        _segment_part("rAHP", rahp, off_resonance_hz),
        _zero_part(
            "gap1",
            timing_plan.mbir4.gap1_ms,
            dt_ms,
            compact_delays,
            off_resonance_hz,
        ),
        _segment_part("AFP1", afp1, off_resonance_hz),
        _zero_part(
            "gap2",
            timing_plan.mbir4.gap2_ms,
            dt_ms,
            compact_delays,
            off_resonance_hz,
        ),
        _segment_part("AFP2", afp2, off_resonance_hz),
        _zero_part(
            "gap3",
            timing_plan.mbir4.gap3_ms,
            dt_ms,
            compact_delays,
            off_resonance_hz,
        ),
        _segment_part("AHP", ahp, off_resonance_hz),
    ]
    return parts, timing_plan


def build_spoiler_waveform(
    duration_ms: float = DEFAULT_SPOILER_DURATION_MS,
    gradient_mt_m: float = DEFAULT_SPOILER_GRAD_MT_M,
    axis: str = DEFAULT_SPOILER_AXIS,
    dt_ms: float = DEFAULT_DT_MS,
    allow_z: bool = False,
    compact: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a constant spoiler gradient with zero RF.

    Returns ``(time_grid_ms, rf_waveforms_mt, gradient_waveforms_mt_m)``.
    Waveform columns are knot samples for CMRsim; each interval integrates to
    the requested constant gradient using its trapezoidal convention.
    """
    duration_ms = _positive_real("duration_ms", duration_ms)
    gradient_mt_m = _finite_real("gradient_mt_m", gradient_mt_m)
    dt_ms = _positive_real("dt_ms", dt_ms)
    if not isinstance(axis, str):
        raise TypeError("axis must be a string.")
    axis = axis.lower()
    if axis not in ("x", "y", "z"):
        raise ValueError("axis must be 'x', 'y', or 'z'.")
    if axis == "z" and not allow_z:
        raise ValueError(
            "Spoiler axis 'z' has no effect because Phase 2 particles lie at "
            "z=0; use 'x' or 'y'."
        )
    if not isinstance(compact, (bool, np.bool_)):
        raise TypeError("compact must be a boolean.")
    interval_lengths = _interval_lengths(duration_ms, dt_ms, compact)
    n_intervals = interval_lengths.size
    time_grid_ms = np.concatenate(
        ([0.0], np.cumsum(interval_lengths, dtype=np.float64))
    ).astype(np.float32)
    rf_waveforms_mt = np.zeros((1, n_intervals + 1), dtype=np.complex64)
    gradient_waveforms_mt_m = np.zeros(
        (1, n_intervals + 1, 3), dtype=np.float32
    )
    gradient_waveforms_mt_m[0, :, ("x", "y", "z").index(axis)] = gradient_mt_m
    return time_grid_ms, rf_waveforms_mt, gradient_waveforms_mt_m


def build_mbir4_waveforms(
    te_prep_ms: float = DEFAULT_TE_PREP_MS,
    mode: str = "T2STIR",
    dt_ms: float = DEFAULT_DT_MS,
    b1_max_mt: float = DEFAULT_B1_MAX_MT,
    phase_offsets_rad: tuple[float, ...] | None = None,
    fm_sign: float = 1.0,
    off_resonance_hz: float = 0.0,
    compact_delays: bool = True,
    xi: float = TANH_XI,
    kappa_rad: float = TAN_KAPPA,
) -> T2STIRSequenceWaveforms:
    """Build the nonselective mBIR-4 train with zero gradients."""
    parts, timing_plan = _make_mbir4_parts(
        te_prep_ms=te_prep_ms,
        mode=mode,
        dt_ms=dt_ms,
        b1_max_mt=b1_max_mt,
        phase_offsets_rad=phase_offsets_rad,
        fm_sign=fm_sign,
        off_resonance_hz=off_resonance_hz,
        compact_delays=compact_delays,
        xi=xi,
        kappa_rad=kappa_rad,
    )
    return _assemble_waveforms(
        parts=parts,
        timing_plan=replace(timing_plan, spoiler_duration_ms=0.0),
        mode=mode,
        dt_ms=dt_ms,
        compact_delays=compact_delays,
        spoiler_duration_ms=0.0,
        wait_duration_ms=0.0,
        off_resonance_hz=off_resonance_hz,
    )


def build_t2stir_waveforms(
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
    xi: float = TANH_XI,
    kappa_rad: float = TAN_KAPPA,
) -> T2STIRSequenceWaveforms:
    """Build mBIR-4, optional spoiler, and post-preparation wait waveforms."""
    if not isinstance(include_spoiler, (bool, np.bool_)):
        raise TypeError("include_spoiler must be a boolean.")
    parts, timing_plan = _make_mbir4_parts(
        te_prep_ms=te_prep_ms,
        mode=mode,
        dt_ms=dt_ms,
        b1_max_mt=b1_max_mt,
        phase_offsets_rad=phase_offsets_rad,
        fm_sign=fm_sign,
        off_resonance_hz=off_resonance_hz,
        compact_delays=compact_delays,
        xi=xi,
        kappa_rad=kappa_rad,
    )
    is_t2stir = mode == "T2STIR"
    timing_plan = build_t2stir_timing_plan(
        te_prep_ms=te_prep_ms,
        dt_ms=dt_ms,
        rahp_ms=RAHP_DURATION_MS,
        afp_ms=AFP_DURATION_MS,
        ahp_ms=AHP_DURATION_MS,
        spoiler_duration_ms=(
            _positive_real("spoiler_duration_ms", spoiler_duration_ms)
            if include_spoiler
            else DEFAULT_SPOILER_DURATION_MS
        ),
        r_lfa=r_lfa if is_t2stir else 0,
        n_lines_before_center=n_lines_before_center if is_t2stir else 0,
        tr_bssfp_ms=tr_bssfp_ms,
    )
    if not is_t2stir:
        timing_plan = replace(
            timing_plan,
            ti_fill_ms=0.0,
            r_lfa=r_lfa,
            n_lines_before_center=n_lines_before_center,
            tr_bssfp_ms=tr_bssfp_ms,
        )
    if include_spoiler:
        spoiler_duration_ms = _positive_real(
            "spoiler_duration_ms", spoiler_duration_ms
        )
        if not isinstance(spoiler_axis, str):
            raise TypeError("spoiler_axis must be a string.")
        axis = spoiler_axis.lower()
        if axis not in ("x", "y", "z"):
            raise ValueError("spoiler_axis must be 'x', 'y', or 'z'.")
        if axis == "z":
            raise ValueError(
                "Spoiler axis 'z' has no effect because Phase 2 particles lie at "
                "z=0; use 'x' or 'y'."
            )
        spoiler_grad_mt_m = _finite_real(
            "spoiler_grad_mt_m", spoiler_grad_mt_m
        )
        parts.append(
            _zero_part(
                "spoiler",
                spoiler_duration_ms,
                dt_ms,
                compact_delays,
                off_resonance_hz,
                gradient_axis=("x", "y", "z").index(axis),
                gradient_mt_m=spoiler_grad_mt_m,
            )
        )
    else:
        spoiler_duration_ms = 0.0

    if wait_ms is None:
        wait_duration_ms = (
            timing_plan.ti_fill_ms if use_ti_fill else timing_plan.ti_fat_ms
        )
    else:
        wait_duration_ms = _finite_real("wait_ms", wait_ms)
        if wait_duration_ms < 0.0:
            raise ValueError("wait_ms must be non-negative.")
    if wait_duration_ms > 0.0:
        parts.append(
            _zero_part(
                "wait",
                wait_duration_ms,
                dt_ms,
                compact_delays,
                off_resonance_hz,
            )
        )
    else:
        parts.append(
            _zero_part("wait", 0.0, dt_ms, compact_delays, off_resonance_hz)
        )

    if not include_spoiler:
        timing_plan = replace(timing_plan, spoiler_duration_ms=0.0)
    return _assemble_waveforms(
        parts=parts,
        timing_plan=timing_plan,
        mode=mode,
        dt_ms=dt_ms,
        compact_delays=compact_delays,
        spoiler_duration_ms=spoiler_duration_ms,
        wait_duration_ms=wait_duration_ms,
        off_resonance_hz=off_resonance_hz,
    )


__all__ = [
    "T2STIRSequenceWaveforms",
    "build_mbir4_waveforms",
    "build_spoiler_waveform",
    "build_t2stir_waveforms",
]
