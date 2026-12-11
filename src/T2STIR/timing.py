"""mBIR-4 timing calculations and analytical magnetization references."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from .config import (
    AFP_DURATION_MS,
    AHP_DURATION_MS,
    DEFAULT_DT_MS,
    DEFAULT_N_LINES_BEFORE_CENTER,
    DEFAULT_R_LFA,
    DEFAULT_SPOILER_DURATION_MS,
    DEFAULT_TE_PREP_MS,
    DEFAULT_TR_BSSFP_MS,
    RAHP_DURATION_MS,
    TISSUE_PARAMS_3T,
)


@dataclass(frozen=True)
class MBIR4Timing:
    """Quantized 1:2:1 mBIR-4 timing in milliseconds and sample steps."""

    requested_te_prep_ms: float
    realized_te_prep_ms: float
    dt_ms: float
    rahp_ms: float
    afp_ms: float
    ahp_ms: float
    gap1_ms: float
    gap2_ms: float
    gap3_ms: float
    gap1_steps: int
    gap2_steps: int
    gap3_steps: int


@dataclass(frozen=True)
class T2STIRTimingPlan:
    """Combined mBIR-4, fat-nulling, and bSSFP timing plan."""

    mbir4: MBIR4Timing
    spoiler_duration_ms: float
    ti_fat_ms: float
    ti_fill_ms: float
    r_lfa: int
    n_lines_before_center: int
    tr_bssfp_ms: float


def _finite_scalar(name: str, value: Real) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    return result


def _nonnegative_integer(name: str, value: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be a non-negative integer.")
    result = int(value)
    if result < 0:
        raise ValueError(f"{name} must be non-negative.")
    return result


def compute_mbir4_gaps(
    te_prep_ms: float,
    dt_ms: float = DEFAULT_DT_MS,
    rahp_ms: float = RAHP_DURATION_MS,
    afp_ms: float = AFP_DURATION_MS,
    ahp_ms: float = AHP_DURATION_MS,
) -> MBIR4Timing:
    """Compute quantized peak-to-peak gaps for the mBIR-4 1:2:1 timing.

    Parameters
    ----------
    te_prep_ms : float
        Requested preparation duration in milliseconds.
    dt_ms : float, default=0.01
        Gap quantization step in milliseconds.
    rahp_ms, afp_ms, ahp_ms : float
        Pulse durations in milliseconds.

    Returns
    -------
    MBIR4Timing
        Requested and realized preparation timing, including gap steps.
    """
    te_prep_ms = _finite_scalar("te_prep_ms", te_prep_ms)
    dt_ms = _finite_scalar("dt_ms", dt_ms)
    rahp_ms = _finite_scalar("rahp_ms", rahp_ms)
    afp_ms = _finite_scalar("afp_ms", afp_ms)
    ahp_ms = _finite_scalar("ahp_ms", ahp_ms)
    if te_prep_ms < 0.0:
        raise ValueError("te_prep_ms must be non-negative.")
    if dt_ms <= 0.0:
        raise ValueError("dt_ms must be greater than zero.")
    if min(rahp_ms, afp_ms, ahp_ms) <= 0.0:
        raise ValueError("Pulse durations must be greater than zero.")

    raw_gap1 = (te_prep_ms / 4.0) - (rahp_ms + 0.5 * afp_ms)
    raw_gap2 = (te_prep_ms / 2.0) - afp_ms
    raw_gap3 = (te_prep_ms / 4.0) - (0.5 * afp_ms + ahp_ms)
    raw_gaps = (raw_gap1, raw_gap2, raw_gap3)
    if any(gap < -1e-9 for gap in raw_gaps):
        minimum_te_ms = max(
            4.0 * (rahp_ms + 0.5 * afp_ms),
            2.0 * afp_ms,
            4.0 * (0.5 * afp_ms + ahp_ms),
        )
        raise ValueError(
            "TE_prep is too short for 1:2:1 refocusing; the minimum is "
            f"{minimum_te_ms:.2f} ms (20.48 ms for the default pulse durations)."
        )

    gap_steps = tuple(
        int(round(max(0.0, gap) / dt_ms)) for gap in raw_gaps
    )
    gap1_ms, gap2_ms, gap3_ms = (steps * dt_ms for steps in gap_steps)
    realized_te_prep_ms = (
        rahp_ms + gap1_ms + afp_ms + gap2_ms + afp_ms + gap3_ms + ahp_ms
    )
    return MBIR4Timing(
        requested_te_prep_ms=te_prep_ms,
        realized_te_prep_ms=realized_te_prep_ms,
        dt_ms=dt_ms,
        rahp_ms=rahp_ms,
        afp_ms=afp_ms,
        ahp_ms=ahp_ms,
        gap1_ms=gap1_ms,
        gap2_ms=gap2_ms,
        gap3_ms=gap3_ms,
        gap1_steps=gap_steps[0],
        gap2_steps=gap_steps[1],
        gap3_steps=gap_steps[2],
    )


def compute_ti_fat(
    te_prep_ms: float,
    t1_fat_ms: float = TISSUE_PARAMS_3T["fat"]["T1_ms"],
    t2_fat_ms: float = TISSUE_PARAMS_3T["fat"]["T2_ms"],
) -> float:
    """Compute the fat-nulling inversion time from Zhu et al. Eq. (2).

    Parameters
    ----------
    te_prep_ms : float
        T2STIR preparation duration in milliseconds.
    t1_fat_ms, t2_fat_ms : float
        Fat relaxation times in milliseconds.

    Returns
    -------
    float
        Fat-nulling inversion time in milliseconds.
    """
    te_prep_ms = _finite_scalar("te_prep_ms", te_prep_ms)
    t1_fat_ms = _finite_scalar("t1_fat_ms", t1_fat_ms)
    t2_fat_ms = _finite_scalar("t2_fat_ms", t2_fat_ms)
    if te_prep_ms < 0.0:
        raise ValueError("te_prep_ms must be non-negative.")
    if t1_fat_ms <= 0.0 or t2_fat_ms <= 0.0:
        raise ValueError("t1_fat_ms and t2_fat_ms must be greater than zero.")
    return float(t1_fat_ms * np.log1p(np.exp(-te_prep_ms / t2_fat_ms)))


def compute_ti_fill(
    ti_fat_ms: float,
    r_lfa: int = DEFAULT_R_LFA,
    n_lines_before_center: int = DEFAULT_N_LINES_BEFORE_CENTER,
    tr_ms: float = DEFAULT_TR_BSSFP_MS,
) -> float:
    """Compute the bSSFP fill interval from Zhu et al. Eq. (3).

    Parameters
    ----------
    ti_fat_ms : float
        Fat-nulling inversion time in milliseconds.
    r_lfa : int
        Number of linear flip angle (LFA) preparation TRs.
    n_lines_before_center : int
        Number of bSSFP lines before k-space center.
    tr_ms : float
        bSSFP repetition time in milliseconds.

    Returns
    -------
    float
        Remaining fill interval in milliseconds.
    """
    ti_fat_ms = _finite_scalar("ti_fat_ms", ti_fat_ms)
    r_lfa = _nonnegative_integer("r_lfa", r_lfa)
    n_lines_before_center = _nonnegative_integer(
        "n_lines_before_center", n_lines_before_center
    )
    tr_ms = _finite_scalar("tr_ms", tr_ms)
    if ti_fat_ms < 0.0:
        raise ValueError("ti_fat_ms must be non-negative.")
    if tr_ms <= 0.0:
        raise ValueError("tr_ms must be greater than zero.")
    ti_fill_ms = ti_fat_ms - (r_lfa + n_lines_before_center) * tr_ms
    if ti_fill_ms < 0.0:
        raise ValueError("TI_fill is negative; the selected timing is infeasible.")
    return float(ti_fill_ms)


def build_t2stir_timing_plan(
    te_prep_ms: float = DEFAULT_TE_PREP_MS,
    dt_ms: float = DEFAULT_DT_MS,
    rahp_ms: float = RAHP_DURATION_MS,
    afp_ms: float = AFP_DURATION_MS,
    ahp_ms: float = AHP_DURATION_MS,
    spoiler_duration_ms: float = DEFAULT_SPOILER_DURATION_MS,
    t1_fat_ms: float = TISSUE_PARAMS_3T["fat"]["T1_ms"],
    t2_fat_ms: float = TISSUE_PARAMS_3T["fat"]["T2_ms"],
    r_lfa: int = DEFAULT_R_LFA,
    n_lines_before_center: int = DEFAULT_N_LINES_BEFORE_CENTER,
    tr_bssfp_ms: float = DEFAULT_TR_BSSFP_MS,
) -> T2STIRTimingPlan:
    """Combine mBIR-4, fat-nulling, and bSSFP fill timing.

    Parameters
    ----------
    te_prep_ms : float
        Requested mBIR-4 preparation duration in milliseconds.
    dt_ms : float
        Timing-gap quantization step in milliseconds.
    rahp_ms, afp_ms, ahp_ms : float
        Adiabatic segment durations in milliseconds.
    spoiler_duration_ms : float
        Spoiler-gradient duration in milliseconds.
    t1_fat_ms, t2_fat_ms : float
        Fat relaxation times in milliseconds.
    r_lfa : int
        Number of Linear Flip Angle preparation TRs.
    n_lines_before_center : int
        Number of bSSFP lines before k-space center.
    tr_bssfp_ms : float
        bSSFP repetition time in milliseconds.

    Returns
    -------
    T2STIRTimingPlan
        Combined preparation, inversion-time, and readout timing.
    """
    spoiler_duration_ms = _finite_scalar(
        "spoiler_duration_ms", spoiler_duration_ms
    )
    if spoiler_duration_ms <= 0.0:
        raise ValueError("spoiler_duration_ms must be greater than zero.")
    mbir4 = compute_mbir4_gaps(
        te_prep_ms=te_prep_ms,
        dt_ms=dt_ms,
        rahp_ms=rahp_ms,
        afp_ms=afp_ms,
        ahp_ms=ahp_ms,
    )
    ti_fat_ms = compute_ti_fat(te_prep_ms, t1_fat_ms, t2_fat_ms)
    ti_fill_ms = compute_ti_fill(
        ti_fat_ms,
        r_lfa=r_lfa,
        n_lines_before_center=n_lines_before_center,
        tr_ms=tr_bssfp_ms,
    )
    return T2STIRTimingPlan(
        mbir4=mbir4,
        spoiler_duration_ms=spoiler_duration_ms,
        ti_fat_ms=ti_fat_ms,
        ti_fill_ms=ti_fill_ms,
        r_lfa=r_lfa,
        n_lines_before_center=n_lines_before_center,
        tr_bssfp_ms=tr_bssfp_ms,
    )


def analytical_mz_after_mbir4(
    te_prep_ms: float,
    t2_ms: float,
    m0: float = 1.0,
    mode: str = "T2STIR",
) -> float:
    """Return ideal transverse-relaxation-weighted Mz after mBIR-4.

    ``T2STIR`` uses the negative sign and ``T2p`` the positive sign, as in
    Zhu et al. Eq. (1).
    """
    te_prep_ms = _finite_scalar("te_prep_ms", te_prep_ms)
    t2_ms = _finite_scalar("t2_ms", t2_ms)
    m0 = _finite_scalar("m0", m0)
    if te_prep_ms < 0.0:
        raise ValueError("te_prep_ms must be non-negative.")
    if t2_ms <= 0.0:
        raise ValueError("t2_ms must be greater than zero.")
    if mode == "T2STIR":
        sign = -1.0
    elif mode == "T2p":
        sign = 1.0
    else:
        raise ValueError("mode must be either 'T2STIR' or 'T2p'.")
    return float(sign * m0 * np.exp(-te_prep_ms / t2_ms))


def analytical_mz_after_ti(
    te_prep_ms: float,
    ti_ms: float,
    t1_ms: float,
    t2_ms: float,
    m0: float = 1.0,
    mode: str = "T2STIR",
) -> float:
    """Return Mz after mBIR-4 followed by exact T1 recovery for ``ti_ms``."""
    ti_ms = _finite_scalar("ti_ms", ti_ms)
    t1_ms = _finite_scalar("t1_ms", t1_ms)
    if ti_ms < 0.0:
        raise ValueError("ti_ms must be non-negative.")
    if t1_ms <= 0.0:
        raise ValueError("t1_ms must be greater than zero.")
    mz0 = analytical_mz_after_mbir4(te_prep_ms, t2_ms, m0=m0, mode=mode)
    recovery = np.exp(-ti_ms / t1_ms)
    return float(m0 * (1.0 - recovery) + mz0 * recovery)


__all__ = [
    "MBIR4Timing",
    "T2STIRTimingPlan",
    "compute_mbir4_gaps",
    "compute_ti_fat",
    "compute_ti_fill",
    "build_t2stir_timing_plan",
    "analytical_mz_after_mbir4",
    "analytical_mz_after_ti",
]
