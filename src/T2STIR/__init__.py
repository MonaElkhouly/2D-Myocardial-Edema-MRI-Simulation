"""Phase 4 T2STIR pulse and timing utilities."""

from .config import *
from .config import __all__ as _config_all
from .pulses import (
    AdiabaticPulseSegment,
    build_afp,
    build_ahp,
    build_rahp,
    integrate_frequency_modulation,
    make_complex_rf,
)
from .timing import (
    MBIR4Timing,
    T2STIRTimingPlan,
    analytical_mz_after_mbir4,
    analytical_mz_after_ti,
    build_t2stir_timing_plan,
    compute_mbir4_gaps,
    compute_ti_fat,
    compute_ti_fill,
)
from .sequence import (
    T2STIRSequenceWaveforms,
    build_mbir4_waveforms,
    build_spoiler_waveform,
    build_t2stir_waveforms,
)
from .runner import (
    T2STIRSimulationResult,
    TissueStats,
    load_phantom_particles,
    make_reference_4tissue_particles,
    make_single_spin_particles,
    run_bloch_waveforms,
    run_t2stir_preparation,
    sample_phantom_particles,
    save_prepared_particles,
    summarize_by_tissue,
)

__all__ = [
    *_config_all,
    "AdiabaticPulseSegment",
    "build_afp",
    "build_ahp",
    "build_rahp",
    "integrate_frequency_modulation",
    "make_complex_rf",
    "MBIR4Timing",
    "T2STIRTimingPlan",
    "analytical_mz_after_mbir4",
    "analytical_mz_after_ti",
    "build_t2stir_timing_plan",
    "compute_mbir4_gaps",
    "compute_ti_fat",
    "compute_ti_fill",
    "T2STIRSequenceWaveforms",
    "build_mbir4_waveforms",
    "build_spoiler_waveform",
    "build_t2stir_waveforms",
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
