"""Configuration constants for the Phase 4 T2STIR preparation."""

from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PHANTOM_PARTICLES_PATH = (
    PROJECT_ROOT
    / "src"
    / "phantom"
    / "phase2_phantom_outputs"
    / "cmrsim_particle_inputs.npz"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "src" / "T2STIR" / "phase4_t2stir_outputs"

GAMMA_RAD_PER_MS_MT: float = 267.522
DEFAULT_DT_MS: float = 0.01
DEFAULT_DEVICE: str = "CPU:0"

RAHP_DURATION_MS: float = 2.56
AFP_DURATION_MS: float = 5.12
AHP_DURATION_MS: float = 2.56
MIN_RF_TRAIN_DURATION_MS: float = (
    RAHP_DURATION_MS + 2.0 * AFP_DURATION_MS + AHP_DURATION_MS
)
MIN_TE_PREP_121_MS: float = 20.48
FREQ_SWEEP_KHZ: float = 4.88
HALF_FREQ_SWEEP_KHZ: float = FREQ_SWEEP_KHZ / 2.0
DELTA_OMEGA_MAX_RAD_PER_MS: float = 2.0 * np.pi * HALF_FREQ_SWEEP_KHZ
TANH_XI: float = 3.0
TAN_KAPPA: float = float(np.arctan(5.0))
DEFAULT_B1_MAX_MT: float = 0.025
DEFAULT_TE_PREP_MS: float = 60.0
TE_PREP_OPTIMIZATION_GRID_MS: tuple[float, ...] = (
    40.0,
    45.0,
    50.0,
    55.0,
    60.0,
    65.0,
    70.0,
)

# Exact phase alignment for CMRsim's sign convention will be verified in
# test_mbir4_prep.py.
PHASE_OFFSETS_T2P_RAD: tuple[float, ...] = (
    0.0,
    np.pi / 2.0,
    -np.pi / 2.0,
    0.0,
)
PHASE_OFFSETS_T2STIR_RAD: tuple[float, ...] = (
    0.0,
    np.pi / 2.0,
    -np.pi / 2.0,
    np.pi,
)
PHASE_OFFSETS_BY_MODE_RAD: dict[str, tuple[float, ...]] = {
    "T2STIR": PHASE_OFFSETS_T2STIR_RAD,
    "T2p": PHASE_OFFSETS_T2P_RAD,
}

DEFAULT_SPOILER_AXIS: str = "x"
DEFAULT_SPOILER_GRAD_MT_M: float = 20.0
DEFAULT_SPOILER_DURATION_MS: float = 5.0

DEFAULT_R_LFA: int = 10
DEFAULT_N_LINES_BEFORE_CENTER: int = 22
DEFAULT_TR_BSSFP_MS: float = 2.6
DEFAULT_TE_BSSFP_MS: float = 1.3

LABEL_BACKGROUND = 0
LABEL_LV_BLOOD = 1
LABEL_NORMAL_MYO = 2
LABEL_EDEMA = 3
LABEL_FAT = 4

TISSUE_NAMES: dict[int, str] = {
    LABEL_BACKGROUND: "background",
    LABEL_LV_BLOOD: "lv_blood",
    LABEL_NORMAL_MYO: "normal_myo",
    LABEL_EDEMA: "edema",
    LABEL_FAT: "fat",
}

TISSUE_PARAMS_3T: dict[str, dict[str, float]] = {
    "lv_blood": {"T1_ms": 2076.0, "T2_ms": 121.0, "M0": 1.0},
    "normal_myo": {"T1_ms": 1139.0, "T2_ms": 52.0, "M0": 1.0},
    "edema": {"T1_ms": 1434.0, "T2_ms": 75.0, "M0": 1.0},
    "fat": {"T1_ms": 449.0, "T2_ms": 53.0, "M0": 1.0},
}

__all__ = [
    "PROJECT_ROOT",
    "DEFAULT_PHANTOM_PARTICLES_PATH",
    "DEFAULT_OUTPUT_DIR",
    "GAMMA_RAD_PER_MS_MT",
    "DEFAULT_DT_MS",
    "DEFAULT_DEVICE",
    "RAHP_DURATION_MS",
    "AFP_DURATION_MS",
    "AHP_DURATION_MS",
    "MIN_RF_TRAIN_DURATION_MS",
    "MIN_TE_PREP_121_MS",
    "FREQ_SWEEP_KHZ",
    "HALF_FREQ_SWEEP_KHZ",
    "DELTA_OMEGA_MAX_RAD_PER_MS",
    "TANH_XI",
    "TAN_KAPPA",
    "DEFAULT_B1_MAX_MT",
    "DEFAULT_TE_PREP_MS",
    "TE_PREP_OPTIMIZATION_GRID_MS",
    "PHASE_OFFSETS_T2P_RAD",
    "PHASE_OFFSETS_T2STIR_RAD",
    "PHASE_OFFSETS_BY_MODE_RAD",
    "DEFAULT_SPOILER_AXIS",
    "DEFAULT_SPOILER_GRAD_MT_M",
    "DEFAULT_SPOILER_DURATION_MS",
    "DEFAULT_R_LFA",
    "DEFAULT_N_LINES_BEFORE_CENTER",
    "DEFAULT_TR_BSSFP_MS",
    "DEFAULT_TE_BSSFP_MS",
    "LABEL_BACKGROUND",
    "LABEL_LV_BLOOD",
    "LABEL_NORMAL_MYO",
    "LABEL_EDEMA",
    "LABEL_FAT",
    "TISSUE_NAMES",
    "TISSUE_PARAMS_3T",
]
