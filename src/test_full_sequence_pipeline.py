"""Tests for configurable Phase 6 pipeline timing and tissue metrics."""

from dataclasses import replace
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.bSSFP.config import DEFAULT_CONFIG
from src.bSSFP.readout import BSSFPReadoutResult
from src.full_sequence_pipeline import (
    FullSequenceConfig,
    PROJECT_ROOT,
    _repo_relative_path,
    _tissue_signal_rows,
    run_full_sequence,
)
from src.T2STIR.sequence import build_t2stir_waveforms


class FullSequencePipelineTests(unittest.TestCase):
    def test_phase6_paths_are_serialized_as_repository_relative(self) -> None:
        relative = _repo_relative_path(
            PROJECT_ROOT / "src" / "phantom" / "phase2_phantom_outputs"
        )
        self.assertEqual(relative, "src/phantom/phase2_phantom_outputs")
        self.assertFalse(Path(relative).is_absolute())

    def test_fill_time_tracks_phase_lines_and_lfa_count(self) -> None:
        expected_fill_ms = {
            44: 42.25988,
            64: 16.25988,
            76: 0.65988,
        }
        for line_count, expected in expected_fill_ms.items():
            with self.subTest(line_count=line_count):
                readout = replace(
                    DEFAULT_CONFIG,
                    n_phase_encode_lines=line_count,
                    n_lines_before_center=line_count // 2,
                )
                config = FullSequenceConfig(bssfp_config=readout)
                config.validate()
                self.assertAlmostEqual(config.ti_fill_ms, expected, places=4)

        lfa_angles = tuple(60.0 * index / 12 for index in range(1, 13))
        readout = replace(
            DEFAULT_CONFIG,
            n_lfa_pulses=12,
            lfa_flip_angles_deg=lfa_angles,
        )
        config = FullSequenceConfig(bssfp_config=readout)
        config.validate()
        self.assertAlmostEqual(config.ti_fill_ms, 11.05988, places=4)

    def test_infeasible_fill_time_is_rejected(self) -> None:
        readout = replace(
            DEFAULT_CONFIG,
            n_phase_encode_lines=128,
            n_lines_before_center=64,
        )
        with self.assertRaisesRegex(ValueError, "TI_fill is negative"):
            FullSequenceConfig(bssfp_config=readout).validate()

    def test_t2p_mode_disables_t2stir_timing_and_is_passed_to_preparation(self) -> None:
        config = FullSequenceConfig(
            preparation_mode="T2p",
            output_dir=None,
            noise_sigma_component_au=None,
        )
        config.validate()
        self.assertIsNone(config.ti_fat_ms)
        self.assertIsNone(config.ti_fill_ms)

        labels = np.array([[1, 2, 3, 4]], dtype=np.uint8)
        readout = BSSFPReadoutResult(
            kspace=np.zeros((1, 4), dtype=np.complex64),
            image_complex=np.zeros((1, 4), dtype=np.complex64),
            image_magnitude=np.array([[0.5, 1.0, 1.5, 0.25]], dtype=np.float32),
            tissue_labels=labels,
            kx_cycles_per_m=np.zeros(4, dtype=np.float32),
            ky_cycles_per_m=np.zeros(1, dtype=np.float32),
            center_sample_time_ms=100.0,
            center_sample_offset_ms=-25.0,
            ti_fat_ms=125.0,
            wait_duration_ms=0.0,
            te_prep_ms=60.0,
            mode="T2p",
            config=DEFAULT_CONFIG,
        )
        prepared = SimpleNamespace(
            waveforms=SimpleNamespace(
                timing_plan=SimpleNamespace(ti_fat_ms=125.0)
            )
        )
        with (
            patch(
                "src.full_sequence_pipeline.load_phantom_particles",
                return_value={"T1": np.ones(1)},
            ),
            patch(
                "src.full_sequence_pipeline.run_t2stir_preparation",
                return_value=prepared,
            ) as preparation_runner,
            patch("src.full_sequence_pipeline.save_prepared_particles"),
            patch(
                "src.full_sequence_pipeline.run_bssfp_readout",
                return_value=readout,
            ),
        ):
            result = run_full_sequence(config)

        self.assertEqual(preparation_runner.call_args.kwargs["mode"], "T2p")
        self.assertEqual(preparation_runner.call_args.kwargs["wait_ms"], 0.0)
        self.assertEqual(result.readout.mode, "T2p")

    def test_t2p_waveform_build_does_not_require_feasible_t2stir_ti_fill(self) -> None:
        waveforms = build_t2stir_waveforms(
            mode="T2p",
            wait_ms=0.0,
            r_lfa=10,
            n_lines_before_center=64,
        )
        self.assertEqual(waveforms.wait_duration_ms, 0.0)
        self.assertEqual(waveforms.timing_plan.ti_fill_ms, 0.0)

    def test_tissue_report_includes_noisy_means_when_provided(self) -> None:
        labels = np.array([[1, 2, 3, 4]], dtype=np.uint8)
        result = BSSFPReadoutResult(
            kspace=np.zeros((1, 4), dtype=np.complex64),
            image_complex=np.zeros((1, 4), dtype=np.complex64),
            image_magnitude=np.array([[2.0, 4.0, 6.0, 1.0]], dtype=np.float32),
            tissue_labels=labels,
            kx_cycles_per_m=np.zeros(4, dtype=np.float32),
            ky_cycles_per_m=np.zeros(1, dtype=np.float32),
            center_sample_time_ms=0.0,
            center_sample_offset_ms=0.0,
            ti_fat_ms=0.0,
            wait_duration_ms=0.0,
            te_prep_ms=60.0,
            mode="T2STIR",
            config=DEFAULT_CONFIG,
        )

        rows = _tissue_signal_rows(
            result, np.array([[2.5, 4.5, 6.5, 1.5]], dtype=np.float32)
        )
        self.assertEqual(rows[1]["noisy_mean_magnitude_au"], 4.5)
        self.assertEqual(rows[1]["ratio_to_normal_myo"], 1.0)


if __name__ == "__main__":
    unittest.main()
