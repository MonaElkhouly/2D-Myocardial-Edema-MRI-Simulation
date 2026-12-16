"""Editable defaults for the Phase 5 bSSFP readout."""

from dataclasses import dataclass
from pathlib import Path

from src.T2STIR.config import (
    DEFAULT_DEVICE,
    DEFAULT_R_LFA,
    DEFAULT_TE_BSSFP_MS,
    DEFAULT_TR_BSSFP_MS,
    GAMMA_RAD_PER_MS_MT,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PREPARED_PARTICLES_PATH = (
    PROJECT_ROOT
    / "src"
    / "T2STIR"
    / "phase4_t2stir_outputs"
    / "t2stir_prepared_baseline.npz"
)
DEFAULT_T2P_PREPARED_PARTICLES_PATH = (
    PROJECT_ROOT
    / "src"
    / "T2STIR"
    / "phase4_t2stir_outputs"
    / "t2p_prepared_baseline.npz"
)
DEFAULT_PHANTOM_GRID_PATH = (
    PROJECT_ROOT
    / "src"
    / "phantom"
    / "phase2_phantom_outputs"
    / "cardiac_2d_phantom.npz"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "src" / "bSSFP" / "phase5_bssfp_outputs"

DEFAULT_BSSFP_FLIP_ANGLE_DEG: float = 60.0
DEFAULT_LFA_FLIP_ANGLES_DEG: tuple[float, ...] = tuple(
    DEFAULT_BSSFP_FLIP_ANGLE_DEG * index / DEFAULT_R_LFA
    for index in range(1, DEFAULT_R_LFA + 1)
)
DEFAULT_RF_PHASE_CYCLE_DEG: tuple[float, ...] = (0.0, 180.0)
DEFAULT_PHASE_ENCODING_ORDER: str = "linear"
DEFAULT_READOUT_SAMPLES: int = 128
DEFAULT_N_LINES_BEFORE_CENTER: int = 32
DEFAULT_PHASE_ENCODING_LINES: int = 2 * DEFAULT_N_LINES_BEFORE_CENTER
DEFAULT_FOV_X_MM: float = 200.0
DEFAULT_FOV_Y_MM: float = 200.0
DEFAULT_RF_PULSE_DURATION_MS: float = 0.1
DEFAULT_RF_RISE_TIME_MS: float = 0.01
DEFAULT_READOUT_DURATION_MS: float = DEFAULT_TE_BSSFP_MS
DEFAULT_GRADIENT_RAMP_MS: float = 0.05
DEFAULT_BATCH_SIZE: int = 2048
DEFAULT_GAMMA_RAD_PER_MS_MT: float = GAMMA_RAD_PER_MS_MT


@dataclass(frozen=True)
class BSSFPConfig:
    """Acquisition settings for the single-shot bSSFP readout."""

    n_lfa_pulses: int = DEFAULT_R_LFA
    lfa_flip_angles_deg: tuple[float, ...] = DEFAULT_LFA_FLIP_ANGLES_DEG
    n_lines_before_center: int = DEFAULT_N_LINES_BEFORE_CENTER
    n_phase_encode_lines: int = DEFAULT_PHASE_ENCODING_LINES
    n_readout_samples: int = DEFAULT_READOUT_SAMPLES
    flip_angle_deg: float = DEFAULT_BSSFP_FLIP_ANGLE_DEG
    tr_ms: float = DEFAULT_TR_BSSFP_MS
    te_ms: float = DEFAULT_TE_BSSFP_MS
    readout_duration_ms: float = DEFAULT_READOUT_DURATION_MS
    fov_x_mm: float = DEFAULT_FOV_X_MM
    fov_y_mm: float = DEFAULT_FOV_Y_MM
    rf_phase_cycle_deg: tuple[float, ...] = DEFAULT_RF_PHASE_CYCLE_DEG
    phase_encoding_order: str = DEFAULT_PHASE_ENCODING_ORDER
    rf_pulse_duration_ms: float = DEFAULT_RF_PULSE_DURATION_MS
    rf_rise_time_ms: float = DEFAULT_RF_RISE_TIME_MS
    gradient_ramp_ms: float = DEFAULT_GRADIENT_RAMP_MS
    gamma_rad_per_ms_mt: float = DEFAULT_GAMMA_RAD_PER_MS_MT
    off_resonance_hz: float = 0.0
    device: str = DEFAULT_DEVICE
    batch_size: int = DEFAULT_BATCH_SIZE

    def validate(self) -> None:
        """Raise clear errors for unsupported or inconsistent settings."""
        integer_values = {
            "n_lfa_pulses": self.n_lfa_pulses,
            "n_lines_before_center": self.n_lines_before_center,
            "n_phase_encode_lines": self.n_phase_encode_lines,
            "n_readout_samples": self.n_readout_samples,
            "batch_size": self.batch_size,
        }
        for name, value in integer_values.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            minimum = 0 if name == "n_lfa_pulses" else 1
            if value < minimum:
                requirement = (
                    "non-negative" if name == "n_lfa_pulses" else "greater than zero"
                )
                raise ValueError(f"{name} must be {requirement}.")
        if self.n_readout_samples < 2:
            raise ValueError("n_readout_samples must be at least two.")
        if len(self.lfa_flip_angles_deg) != self.n_lfa_pulses:
            raise ValueError(
                "lfa_flip_angles_deg must contain one angle per LFA pulse."
            )
        if not self.rf_phase_cycle_deg:
            raise ValueError("rf_phase_cycle_deg must not be empty.")
        for name, value in (
            ("flip_angle_deg", self.flip_angle_deg),
            ("tr_ms", self.tr_ms),
            ("te_ms", self.te_ms),
            ("readout_duration_ms", self.readout_duration_ms),
            ("fov_x_mm", self.fov_x_mm),
            ("fov_y_mm", self.fov_y_mm),
            ("rf_pulse_duration_ms", self.rf_pulse_duration_ms),
            ("rf_rise_time_ms", self.rf_rise_time_ms),
            ("gradient_ramp_ms", self.gradient_ramp_ms),
            ("gamma_rad_per_ms_mt", self.gamma_rad_per_ms_mt),
            ("off_resonance_hz", self.off_resonance_hz),
            *(
                (f"lfa_flip_angles_deg[{index}]", angle)
                for index, angle in enumerate(self.lfa_flip_angles_deg)
            ),
            *(
                (f"rf_phase_cycle_deg[{index}]", phase)
                for index, phase in enumerate(self.rf_phase_cycle_deg)
            ),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a real number.")
            if not float("-inf") < float(value) < float("inf"):
                raise ValueError(f"{name} must be finite.")
        if self.flip_angle_deg <= 0.0 or self.flip_angle_deg > 180.0:
            raise ValueError("flip_angle_deg must be in the range (0, 180].")
        if any(angle <= 0.0 or angle > 180.0 for angle in self.lfa_flip_angles_deg):
            raise ValueError("LFA flip angles must be in the range (0, 180].")
        if self.tr_ms <= 0.0 or self.te_ms <= 0.0:
            raise ValueError("tr_ms and te_ms must be greater than zero.")
        if self.te_ms >= self.tr_ms:
            raise ValueError("te_ms must be less than tr_ms.")
        if self.readout_duration_ms <= 0.0:
            raise ValueError("readout_duration_ms must be greater than zero.")
        if self.fov_x_mm <= 0.0 or self.fov_y_mm <= 0.0:
            raise ValueError("FOV dimensions must be greater than zero.")
        if self.rf_pulse_duration_ms <= 0.0:
            raise ValueError("rf_pulse_duration_ms must be greater than zero.")
        if self.rf_rise_time_ms * 2.0 >= self.rf_pulse_duration_ms:
            raise ValueError(
                "rf_rise_time_ms must be less than half the RF pulse duration."
            )
        if self.gradient_ramp_ms <= 0.0:
            raise ValueError("gradient_ramp_ms must be greater than zero.")
        if self.gamma_rad_per_ms_mt <= 0.0:
            raise ValueError("gamma_rad_per_ms_mt must be greater than zero.")
        if self.phase_encoding_order != "linear":
            raise ValueError(
                "Only linear phase encoding is currently implemented."
            )
        if self.n_phase_encode_lines % 2:
            raise ValueError("n_phase_encode_lines must be even.")
        if self.n_phase_encode_lines // 2 != self.n_lines_before_center:
            raise ValueError(
                "For linear ordering, n_phase_encode_lines // 2 must equal "
                "n_lines_before_center."
            )
        if self.readout_duration_ms != self.te_ms:
            raise ValueError(
                "readout_duration_ms must equal te_ms in the current readout model."
            )
        readout_start_ms = self.te_ms - self.readout_duration_ms / 2.0
        readout_end_ms = readout_start_ms + self.readout_duration_ms
        if self.rf_pulse_duration_ms >= readout_start_ms:
            raise ValueError("The RF pulse must finish before readout prephasing.")
        if readout_end_ms + self.gradient_ramp_ms >= self.tr_ms:
            raise ValueError(
                "The readout and gradient rewind must fit within one TR."
            )
        if not self.device:
            raise ValueError("device must be a non-empty TensorFlow device name.")


DEFAULT_CONFIG = BSSFPConfig()


__all__ = [
    "BSSFPConfig",
    "DEFAULT_CONFIG",
    "DEFAULT_PREPARED_PARTICLES_PATH",
    "DEFAULT_T2P_PREPARED_PARTICLES_PATH",
    "DEFAULT_PHANTOM_GRID_PATH",
    "DEFAULT_OUTPUT_DIR",
    "DEFAULT_BSSFP_FLIP_ANGLE_DEG",
    "DEFAULT_LFA_FLIP_ANGLES_DEG",
    "DEFAULT_RF_PHASE_CYCLE_DEG",
    "DEFAULT_PHASE_ENCODING_ORDER",
    "DEFAULT_READOUT_SAMPLES",
    "DEFAULT_PHASE_ENCODING_LINES",
    "DEFAULT_FOV_X_MM",
    "DEFAULT_FOV_Y_MM",
]
