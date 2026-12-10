"""NumPy waveform construction for the mBIR-4 adiabatic preparation pulses."""

from dataclasses import dataclass
from numbers import Real

import numpy as np

from .config import (
    AFP_DURATION_MS,
    AHP_DURATION_MS,
    DEFAULT_B1_MAX_MT,
    DEFAULT_DT_MS,
    DELTA_OMEGA_MAX_RAD_PER_MS,
    RAHP_DURATION_MS,
    TANH_XI,
    TAN_KAPPA,
)


@dataclass(frozen=True)
class AdiabaticPulseSegment:
    """One discretized adiabatic RF segment.

    Attributes
    ----------
    name : str
        Segment name.
    duration_ms : float
        Segment duration in milliseconds.
    dt_ms : float
        Sample interval in milliseconds.
    time_ms : numpy.ndarray
        Interval midpoint times in milliseconds.
    b1_amp_mt : numpy.ndarray
        RF amplitude envelope in millitesla.
    delta_omega_rad_per_ms : numpy.ndarray
        Frequency modulation in radians per millisecond.
    phase_mod_rad : numpy.ndarray
        Integrated frequency-modulation phase in radians.
    phase_offset_rad : float
        Constant RF phase offset in radians.
    rf_complex_mt : numpy.ndarray
        Complex RF waveform in millitesla.
    """

    name: str
    duration_ms: float
    dt_ms: float
    time_ms: np.ndarray
    b1_amp_mt: np.ndarray
    delta_omega_rad_per_ms: np.ndarray
    phase_mod_rad: np.ndarray
    phase_offset_rad: float
    rf_complex_mt: np.ndarray


def _finite_scalar(name: str, value: Real) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    return result


def _positive_scalar(name: str, value: Real) -> float:
    result = _finite_scalar(name, value)
    if result <= 0.0:
        raise ValueError(f"{name} must be greater than zero.")
    return result


def _real_array(name: str, values: np.ndarray) -> np.ndarray:
    array = np.asarray(values)
    if np.iscomplexobj(array) or not np.issubdtype(array.dtype, np.number):
        raise TypeError(f"{name} must contain real numeric values.")
    return array.astype(np.float64, copy=False)


def _validate_pulse_parameters(
    duration_ms: float,
    dt_ms: float,
    b1_max_mt: float,
    delta_omega_max_rad_per_ms: float,
    xi: float,
    kappa_rad: float,
    phase_offset_rad: float,
    fm_sign: float,
) -> tuple[float, float, float, float, float, float, float, float, int]:
    duration_ms = _positive_scalar("duration_ms", duration_ms)
    dt_ms = _positive_scalar("dt_ms", dt_ms)
    b1_max_mt = _positive_scalar("b1_max_mt", b1_max_mt)
    delta_omega_max_rad_per_ms = _positive_scalar(
        "delta_omega_max_rad_per_ms", delta_omega_max_rad_per_ms
    )
    xi = _positive_scalar("xi", xi)
    kappa_rad = _finite_scalar("kappa_rad", kappa_rad)
    if not 0.0 < kappa_rad < np.pi / 2.0:
        raise ValueError("kappa_rad must be between 0 and pi/2.")
    phase_offset_rad = _finite_scalar("phase_offset_rad", phase_offset_rad)
    fm_sign = _finite_scalar("fm_sign", fm_sign)

    n_steps = int(round(duration_ms / dt_ms))
    if n_steps < 1 or not np.isclose(
        n_steps * dt_ms, duration_ms, rtol=0.0, atol=1e-9
    ):
        raise ValueError("duration_ms must be an integer multiple of dt_ms.")
    return (
        duration_ms,
        dt_ms,
        b1_max_mt,
        delta_omega_max_rad_per_ms,
        xi,
        kappa_rad,
        phase_offset_rad,
        fm_sign,
        n_steps,
    )


def integrate_frequency_modulation(
    delta_omega_rad_per_ms: np.ndarray, dt_ms: float
) -> np.ndarray:
    """Integrate angular-frequency samples at interval midpoints.

    Parameters
    ----------
    delta_omega_rad_per_ms : numpy.ndarray
        One-dimensional angular-frequency samples in radians per millisecond.
    dt_ms : float
        Sample interval in milliseconds.

    Returns
    -------
    numpy.ndarray
        Integrated phase at each sample midpoint, in radians.
    """
    dt_ms = _positive_scalar("dt_ms", dt_ms)
    frequency = _real_array(
        "delta_omega_rad_per_ms", delta_omega_rad_per_ms
    )
    if frequency.ndim != 1:
        raise ValueError("delta_omega_rad_per_ms must be a one-dimensional array.")
    if not np.all(np.isfinite(frequency)):
        raise ValueError("delta_omega_rad_per_ms must contain only finite values.")
    return (np.cumsum(frequency) - 0.5 * frequency) * dt_ms


def make_complex_rf(
    b1_amp_mt: np.ndarray,
    phase_mod_rad: np.ndarray,
    phase_offset_rad: float = 0.0,
    fm_sign: float = 1.0,
) -> np.ndarray:
    """Combine RF amplitude and phase into a complex waveform.

    Parameters
    ----------
    b1_amp_mt : numpy.ndarray
        RF amplitude samples in millitesla.
    phase_mod_rad : numpy.ndarray
        Frequency-modulation phase samples in radians.
    phase_offset_rad : float, default=0.0
        Constant RF phase offset in radians.
    fm_sign : float, default=1.0
        Sign and scale applied to the frequency-modulation phase.

    Returns
    -------
    numpy.ndarray
        Complex RF samples in millitesla, with dtype ``complex64``.
    """
    amplitude = _real_array("b1_amp_mt", b1_amp_mt)
    phase = _real_array("phase_mod_rad", phase_mod_rad)
    if amplitude.ndim != 1 or phase.ndim != 1:
        raise ValueError("RF amplitude and phase inputs must be one-dimensional.")
    if amplitude.shape != phase.shape:
        raise ValueError("RF amplitude and phase arrays must have matching shapes.")
    if not np.all(np.isfinite(amplitude)) or np.any(amplitude < 0.0):
        raise ValueError("b1_amp_mt must contain finite non-negative values.")
    if not np.all(np.isfinite(phase)):
        raise ValueError("phase_mod_rad must contain only finite values.")
    phase_offset_rad = _finite_scalar("phase_offset_rad", phase_offset_rad)
    fm_sign = _finite_scalar("fm_sign", fm_sign)
    return (
        amplitude * np.exp(1j * (fm_sign * phase + phase_offset_rad))
    ).astype(np.complex64)


def _make_segment(
    name: str,
    duration_ms: float,
    dt_ms: float,
    b1_max_mt: float,
    delta_omega_max_rad_per_ms: float,
    xi: float,
    kappa_rad: float,
    phase_offset_rad: float,
    fm_sign: float,
    envelopes: tuple[np.ndarray, np.ndarray],
) -> AdiabaticPulseSegment:
    (
        duration_ms,
        dt_ms,
        b1_max_mt,
        delta_omega_max_rad_per_ms,
        xi,
        kappa_rad,
        phase_offset_rad,
        fm_sign,
        n_steps,
    ) = _validate_pulse_parameters(
        duration_ms,
        dt_ms,
        b1_max_mt,
        delta_omega_max_rad_per_ms,
        xi,
        kappa_rad,
        phase_offset_rad,
        fm_sign,
    )
    time_ms = (np.arange(n_steps, dtype=np.float64) + 0.5) * dt_ms
    b1_amp_mt, delta_omega_rad_per_ms = envelopes
    b1_amp_mt = np.asarray(b1_amp_mt, dtype=np.float64)
    delta_omega_rad_per_ms = np.asarray(delta_omega_rad_per_ms, dtype=np.float64)
    if b1_amp_mt.shape != (n_steps,) or delta_omega_rad_per_ms.shape != (n_steps,):
        raise ValueError("Pulse envelopes must have one sample per time interval.")
    if (
        not np.all(np.isfinite(b1_amp_mt))
        or np.any(b1_amp_mt < 0.0)
        or np.any(b1_amp_mt > b1_max_mt * (1.0 + 1e-12))
        or not np.all(np.isfinite(delta_omega_rad_per_ms))
    ):
        raise ValueError("Pulse envelopes contain invalid values.")
    phase_mod_rad = integrate_frequency_modulation(
        delta_omega_rad_per_ms, dt_ms
    )
    rf_complex_mt = make_complex_rf(
        b1_amp_mt, phase_mod_rad, phase_offset_rad, fm_sign
    )
    return AdiabaticPulseSegment(
        name=name,
        duration_ms=duration_ms,
        dt_ms=dt_ms,
        time_ms=time_ms,
        b1_amp_mt=b1_amp_mt,
        delta_omega_rad_per_ms=delta_omega_rad_per_ms,
        phase_mod_rad=phase_mod_rad,
        phase_offset_rad=phase_offset_rad,
        rf_complex_mt=rf_complex_mt,
    )


def build_rahp(
    duration_ms: float = RAHP_DURATION_MS,
    dt_ms: float = DEFAULT_DT_MS,
    b1_max_mt: float = DEFAULT_B1_MAX_MT,
    delta_omega_max_rad_per_ms: float = DELTA_OMEGA_MAX_RAD_PER_MS,
    xi: float = TANH_XI,
    kappa_rad: float = TAN_KAPPA,
    phase_offset_rad: float = 0.0,
    fm_sign: float = 1.0,
) -> AdiabaticPulseSegment:
    """Build the reverse adiabatic half-passage (rAHP) segment."""
    duration = _positive_scalar("duration_ms", duration_ms)
    # Validate grid and scalar parameters before evaluating the formula.
    _, dt_ms, b1_max_mt, delta_omega_max_rad_per_ms, xi, kappa_rad, _, _, n_steps = (
        _validate_pulse_parameters(
            duration,
            dt_ms,
            b1_max_mt,
            delta_omega_max_rad_per_ms,
            xi,
            kappa_rad,
            phase_offset_rad,
            fm_sign,
        )
    )
    t_ms = (np.arange(n_steps, dtype=np.float64) + 0.5) * dt_ms
    s = t_ms / duration
    b1 = b1_max_mt * np.tanh(xi * (1.0 - s))
    delta_omega = (
        -delta_omega_max_rad_per_ms
        * np.tan(kappa_rad * s)
        / np.tan(kappa_rad)
    )
    return _make_segment(
        "rAHP",
        duration,
        dt_ms,
        b1_max_mt,
        delta_omega_max_rad_per_ms,
        xi,
        kappa_rad,
        phase_offset_rad,
        fm_sign,
        (b1, delta_omega),
    )


def build_afp(
    duration_ms: float = AFP_DURATION_MS,
    dt_ms: float = DEFAULT_DT_MS,
    b1_max_mt: float = DEFAULT_B1_MAX_MT,
    delta_omega_max_rad_per_ms: float = DELTA_OMEGA_MAX_RAD_PER_MS,
    xi: float = TANH_XI,
    kappa_rad: float = TAN_KAPPA,
    phase_offset_rad: float = 0.0,
    fm_sign: float = 1.0,
) -> AdiabaticPulseSegment:
    """Build an adiabatic full-passage (AFP) segment."""
    duration = _positive_scalar("duration_ms", duration_ms)
    _, dt_ms, b1_max_mt, delta_omega_max_rad_per_ms, xi, kappa_rad, _, _, n_steps = (
        _validate_pulse_parameters(
            duration,
            dt_ms,
            b1_max_mt,
            delta_omega_max_rad_per_ms,
            xi,
            kappa_rad,
            phase_offset_rad,
            fm_sign,
        )
    )
    t_ms = (np.arange(n_steps, dtype=np.float64) + 0.5) * dt_ms
    u = 2.0 * (t_ms / duration) - 1.0
    b1 = b1_max_mt * np.tanh(xi * (1.0 - np.abs(u)))
    delta_omega = (
        delta_omega_max_rad_per_ms
        * np.tan(kappa_rad * u)
        / np.tan(kappa_rad)
    )
    return _make_segment(
        "AFP",
        duration,
        dt_ms,
        b1_max_mt,
        delta_omega_max_rad_per_ms,
        xi,
        kappa_rad,
        phase_offset_rad,
        fm_sign,
        (b1, delta_omega),
    )


def build_ahp(
    duration_ms: float = AHP_DURATION_MS,
    dt_ms: float = DEFAULT_DT_MS,
    b1_max_mt: float = DEFAULT_B1_MAX_MT,
    delta_omega_max_rad_per_ms: float = DELTA_OMEGA_MAX_RAD_PER_MS,
    xi: float = TANH_XI,
    kappa_rad: float = TAN_KAPPA,
    phase_offset_rad: float = 0.0,
    fm_sign: float = 1.0,
) -> AdiabaticPulseSegment:
    """Build the adiabatic half-passage (AHP) segment."""
    duration = _positive_scalar("duration_ms", duration_ms)
    _, dt_ms, b1_max_mt, delta_omega_max_rad_per_ms, xi, kappa_rad, _, _, n_steps = (
        _validate_pulse_parameters(
            duration,
            dt_ms,
            b1_max_mt,
            delta_omega_max_rad_per_ms,
            xi,
            kappa_rad,
            phase_offset_rad,
            fm_sign,
        )
    )
    t_ms = (np.arange(n_steps, dtype=np.float64) + 0.5) * dt_ms
    s = t_ms / duration
    b1 = b1_max_mt * np.tanh(xi * s)
    delta_omega = (
        delta_omega_max_rad_per_ms
        * np.tan(kappa_rad * (1.0 - s))
        / np.tan(kappa_rad)
    )
    return _make_segment(
        "AHP",
        duration,
        dt_ms,
        b1_max_mt,
        delta_omega_max_rad_per_ms,
        xi,
        kappa_rad,
        phase_offset_rad,
        fm_sign,
        (b1, delta_omega),
    )


__all__ = [
    "AdiabaticPulseSegment",
    "integrate_frequency_modulation",
    "make_complex_rf",
    "build_rahp",
    "build_afp",
    "build_ahp",
]
