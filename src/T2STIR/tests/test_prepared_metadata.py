"""Tests for Phase 4 preparation handoff metadata and CLI settings."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from src.T2STIR.runner import save_prepared_particles
from src.T2STIR.run_phantom_t2stir import _parse_args


class PreparedMetadataTests(unittest.TestCase):
    def test_saved_preparation_includes_readout_timing_metadata(self) -> None:
        timing_plan = SimpleNamespace(
            ti_fat_ms=125.0,
            ti_fill_ms=42.0,
            r_lfa=10,
            n_lines_before_center=22,
            tr_bssfp_ms=2.6,
        )
        result = SimpleNamespace(
            final_position=np.zeros((1, 3), dtype=np.float32),
            final_magnetization=np.zeros((1, 3), dtype=np.complex64),
            tissue_labels=np.array([2], dtype=np.uint8),
            T1=np.array([1000.0], dtype=np.float32),
            T2=np.array([50.0], dtype=np.float32),
            M0=np.ones(1, dtype=np.float32),
            waveforms=SimpleNamespace(
                mode="T2STIR",
                te_prep_ms=60.0,
                wait_duration_ms=0.0,
                spoiler_duration_ms=5.0,
                timing_plan=timing_plan,
            ),
        )

        with TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "prepared.npz"
            save_prepared_particles(result, output_path)
            with np.load(output_path) as saved:
                self.assertEqual(int(saved["r_lfa"]), 10)
                self.assertEqual(int(saved["n_lines_before_center"]), 22)
                self.assertAlmostEqual(float(saved["tr_bssfp_ms"]), 2.6, places=6)
                self.assertAlmostEqual(float(saved["spoiler_duration_ms"]), 5.0, places=6)

    def test_cli_accepts_sequence_timing_overrides(self) -> None:
        args = _parse_args(
            [
                "--te-prep",
                "50",
                "--n-lines",
                "22",
                "--r-lfa",
                "8",
                "--tr-bssfp",
                "2.5",
            ]
        )
        self.assertEqual(args.te_prep, 50.0)
        self.assertEqual(args.n_lines, 22)
        self.assertEqual(args.r_lfa, 8)
        self.assertEqual(args.tr_bssfp, 2.5)


if __name__ == "__main__":
    unittest.main()
