"""Tests for configurable Phase 6 pipeline timing and tissue metrics."""

from dataclasses import replace
import unittest

import numpy as np

from src.bSSFP.config import DEFAULT_CONFIG
from src.bSSFP.readout import BSSFPReadoutResult
from src.full_sequence_pipeline import (
    FullSequenceConfig,
    _tissue_signal_rows,
)


class FullSequencePipelineTests(unittest.TestCase):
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
