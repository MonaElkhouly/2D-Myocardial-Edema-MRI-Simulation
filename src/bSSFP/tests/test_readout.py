"""Focused tests for the T2STIR-prepared bSSFP readout."""

from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.bSSFP.config import (
    DEFAULT_CONFIG,
    DEFAULT_T2P_PREPARED_PARTICLES_PATH,
)
from src.bSSFP.readout import (
    BSSFPReadoutResult,
    PreparedParticles,
    _build_lfa_waveforms,
    _build_readout_waveforms,
    _get_pre_readout_wait_ms,
    _run_lfa_train,
    _run_preparation_wait,
    _run_readout,
    compute_tissue_contrast_ratios,
    load_prepared_particles,
    reconstruct_image,
)


class BSSFPReadoutTests(unittest.TestCase):
    def test_default_settings_match_paper_timing_and_linear_center(self) -> None:
        DEFAULT_CONFIG.validate()
        self.assertEqual(DEFAULT_CONFIG.n_lfa_pulses, 10)
        self.assertEqual(DEFAULT_CONFIG.n_lines_before_center, 32)
        self.assertEqual(DEFAULT_CONFIG.n_phase_encode_lines, 64)
        self.assertAlmostEqual(DEFAULT_CONFIG.tr_ms, 2.6)
        self.assertAlmostEqual(DEFAULT_CONFIG.te_ms, 1.3)

    def test_prepared_npz_timing_matches_readout_configuration(self) -> None:
        prepared = load_prepared_particles()
        wait_ms = _get_pre_readout_wait_ms(prepared, DEFAULT_CONFIG)
        self.assertEqual(prepared.mode, "T2STIR")
        self.assertEqual(prepared.wait_duration_ms, 0.0)
        self.assertAlmostEqual(wait_ms, 16.25988, places=4)
        self.assertEqual(prepared.T1.size, prepared.tissue_labels.size)

    def test_fill_time_tracks_readout_center_lines(self) -> None:
        prepared = load_prepared_particles()
        config = replace(
            DEFAULT_CONFIG,
            n_lines_before_center=32,
            n_phase_encode_lines=64,
        )
        self.assertAlmostEqual(
            _get_pre_readout_wait_ms(prepared, config), 16.25988, places=4
        )

    def test_ti_fill_override_and_zero_lfa_ablation_are_supported(self) -> None:
        config = replace(
            DEFAULT_CONFIG,
            n_lfa_pulses=0,
            lfa_flip_angles_deg=(),
        )
        config.validate()
        prepared = PreparedParticles(
            initial_position=np.zeros((1, 3), dtype=np.float32),
            magnetization=np.array(
                [[0.1 + 0.2j, 0.1 - 0.2j, 0.5 + 0.0j]],
                dtype=np.complex64,
            ),
            T1=np.array([1000.0], dtype=np.float32),
            T2=np.array([50.0], dtype=np.float32),
            M0=np.ones(1, dtype=np.float32),
            tissue_labels=np.array([2], dtype=np.uint8),
            te_prep_ms=60.0,
            wait_duration_ms=0.0,
            ti_fat_ms=125.46,
            ti_fill_ms=42.26,
            mode="T2STIR",
        )
        self.assertAlmostEqual(
            _get_pre_readout_wait_ms(
                prepared, config, ti_fill_override_ms=12.5
            ),
            12.5,
        )
        unchanged = _run_lfa_train(prepared, config)
        np.testing.assert_array_equal(unchanged, prepared.magnetization)

    def test_bssfp_off_resonance_setting_is_validated(self) -> None:
        replace(DEFAULT_CONFIG, off_resonance_hz=20.0).validate()
        with self.assertRaisesRegex(ValueError, "finite"):
            replace(DEFAULT_CONFIG, off_resonance_hz=float("nan")).validate()

    def test_t2p_baseline_keeps_its_zero_wait(self) -> None:
        prepared = load_prepared_particles(DEFAULT_T2P_PREPARED_PARTICLES_PATH)
        self.assertEqual(prepared.mode, "T2p")
        self.assertEqual(prepared.wait_duration_ms, 0.0)
        self.assertEqual(_get_pre_readout_wait_ms(prepared, DEFAULT_CONFIG), 0.0)
        self.assertAlmostEqual(prepared.ti_fill_ms, 42.25988, places=4)

    def test_lfa_and_readout_waveform_shapes(self) -> None:
        config = replace(
            DEFAULT_CONFIG,
            n_lfa_pulses=2,
            lfa_flip_angles_deg=(30.0, 60.0),
            n_lines_before_center=2,
            n_phase_encode_lines=4,
            n_readout_samples=8,
            fov_x_mm=200.0,
            fov_y_mm=200.0,
        )
        lfa_time, lfa_rf, lfa_grad = _build_lfa_waveforms(config)
        self.assertAlmostEqual(float(lfa_time[-1]), 2.0 * config.tr_ms, places=5)
        self.assertEqual(lfa_rf.shape, (1, lfa_time.size))
        self.assertEqual(lfa_grad.shape, (1, lfa_time.size, 3))

        readout = _build_readout_waveforms(config)
        time_grid, rf, gradients, adc, kx, ky = readout
        self.assertEqual(rf.shape, (4, time_grid.size))
        self.assertEqual(gradients.shape, (4, time_grid.size, 3))
        self.assertEqual(adc.shape, (4, time_grid.size, 2))
        self.assertEqual(int(np.count_nonzero(adc[:, :, 0])), 4 * 8)
        self.assertEqual(kx.size, 8)
        self.assertEqual(ky.size, 4)

        center_index = int(np.flatnonzero(np.isclose(time_grid, config.te_ms))[0])
        center_x_area = np.trapz(
            gradients[2, : center_index + 1, 0],
            time_grid[: center_index + 1],
        )
        self.assertAlmostEqual(
            config.gamma_rad_per_ms_mt * center_x_area / (2.0 * np.pi),
            0.0,
            places=4,
        )
        for axis in (0, 1):
            for line_index in range(4):
                net_area = np.trapz(
                    gradients[line_index, :, axis], time_grid
                )
                self.assertAlmostEqual(net_area, 0.0, places=4)
        for line_index in range(4):
            line_center_area = np.trapz(
                gradients[line_index, : center_index + 1, 1],
                time_grid[: center_index + 1],
            )
            self.assertAlmostEqual(
                config.gamma_rad_per_ms_mt
                * line_center_area
                / (2.0 * np.pi),
                float(ky[line_index]),
                places=3,
            )

    def test_invalid_center_line_configuration_is_rejected(self) -> None:
        config = replace(DEFAULT_CONFIG, n_phase_encode_lines=128)
        with self.assertRaisesRegex(ValueError, "n_phase_encode_lines // 2"):
            config.validate()

    def test_t2stir_state_with_baked_wait_is_rejected(self) -> None:
        prepared = PreparedParticles(
            initial_position=np.zeros((1, 3), dtype=np.float32),
            magnetization=np.zeros((1, 3), dtype=np.complex64),
            T1=np.ones(1, dtype=np.float32),
            T2=np.ones(1, dtype=np.float32),
            M0=np.ones(1, dtype=np.float32),
            tissue_labels=np.ones(1, dtype=np.uint8),
            te_prep_ms=60.0,
            wait_duration_ms=40.0,
            ti_fat_ms=125.46,
            ti_fill_ms=40.0,
            mode="T2STIR",
        )
        with self.assertRaisesRegex(ValueError, "zero-wait prepared baseline"):
            _get_pre_readout_wait_ms(prepared, DEFAULT_CONFIG)

    def test_negative_t2p_wait_is_rejected(self) -> None:
        prepared = PreparedParticles(
            initial_position=np.zeros((1, 3), dtype=np.float32),
            magnetization=np.zeros((1, 3), dtype=np.complex64),
            T1=np.ones(1, dtype=np.float32),
            T2=np.ones(1, dtype=np.float32),
            M0=np.ones(1, dtype=np.float32),
            tissue_labels=np.ones(1, dtype=np.uint8),
            te_prep_ms=60.0,
            wait_duration_ms=-1.0,
            ti_fat_ms=125.46,
            ti_fill_ms=42.26,
            mode="T2p",
        )
        with self.assertRaisesRegex(ValueError, "non-negative"):
            _get_pre_readout_wait_ms(prepared, DEFAULT_CONFIG)

    def test_ti_fill_wait_updates_magnetization(self) -> None:
        prepared = PreparedParticles(
            initial_position=np.zeros((1, 3), dtype=np.float32),
            magnetization=np.array(
                [[0.0j, 0.0j, 0.5 + 0.0j]], dtype=np.complex64
            ),
            T1=np.array([1000.0], dtype=np.float32),
            T2=np.array([50.0], dtype=np.float32),
            M0=np.ones(1, dtype=np.float32),
            tissue_labels=np.ones(1, dtype=np.uint8),
            te_prep_ms=60.0,
            wait_duration_ms=0.0,
            ti_fat_ms=125.46,
            ti_fill_ms=42.26,
            mode="T2STIR",
        )
        waited = _run_preparation_wait(prepared, 10.0, DEFAULT_CONFIG)
        expected_mz = 1.0 - 0.5 * np.exp(-10.0 / 1000.0)
        self.assertAlmostEqual(float(waited[0, 2].real), expected_mz, places=4)
        self.assertGreater(float(waited[0, 2].real), 0.5)

    def test_tissue_contrast_ratios_compare_each_tissue_to_normal(self) -> None:
        result = BSSFPReadoutResult(
            kspace=np.zeros((1, 4), dtype=np.complex64),
            image_complex=np.zeros((1, 4), dtype=np.complex64),
            image_magnitude=np.array([[2.0, 4.0, 6.0, 8.0]], dtype=np.float32),
            tissue_labels=np.array([[1, 2, 3, 4]], dtype=np.uint8),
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
        ratios = compute_tissue_contrast_ratios(result)
        self.assertAlmostEqual(ratios["Edema / normal myocardium"], 1.5)
        self.assertAlmostEqual(ratios["Fat / normal myocardium"], 2.0)
        self.assertAlmostEqual(ratios["Blood / normal myocardium"], 0.5)
        t2p_ratios = compute_tissue_contrast_ratios(
            replace(result, mode="T2p")
        )
        self.assertEqual(t2p_ratios, ratios)

    def test_reconstruction_preserves_a_centered_point(self) -> None:
        image = np.zeros((4, 8), dtype=np.complex64)
        image[2, 4] = 1.0
        kspace = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(image)))
        reconstructed = reconstruct_image(kspace)
        self.assertEqual(np.unravel_index(np.abs(reconstructed).argmax(), image.shape), (2, 4))

    def test_cmr_sim_readout_accumulates_finite_adc_samples(self) -> None:
        config = replace(
            DEFAULT_CONFIG,
            n_lfa_pulses=2,
            lfa_flip_angles_deg=(30.0, 60.0),
            n_lines_before_center=2,
            n_phase_encode_lines=4,
            n_readout_samples=8,
            batch_size=1,
        )
        prepared = PreparedParticles(
            initial_position=np.zeros((1, 3), dtype=np.float32),
            magnetization=np.array([[0.0j, 0.0j, 1.0 + 0.0j]], dtype=np.complex64),
            T1=np.array([1000.0], dtype=np.float32),
            T2=np.array([50.0], dtype=np.float32),
            M0=np.ones(1, dtype=np.float32),
            tissue_labels=np.ones(1, dtype=np.uint8),
            te_prep_ms=60.0,
            wait_duration_ms=0.0,
            ti_fat_ms=100.0 + (2 + 2) * config.tr_ms,
            ti_fill_ms=100.0,
            mode="T2STIR",
        )
        wait_ms = _get_pre_readout_wait_ms(prepared, config)
        initial_magnetization = _run_preparation_wait(
            prepared, wait_ms, config
        )
        lfa_magnetization = _run_lfa_train(
            prepared, config, initial_magnetization
        )
        kspace, final_magnetization = _run_readout(
            prepared, lfa_magnetization, config
        )
        self.assertEqual(kspace.shape, (4, 8))
        self.assertTrue(np.all(np.isfinite(kspace)))
        self.assertGreater(float(np.max(np.abs(kspace))), 0.0)
        self.assertTrue(np.all(np.isfinite(final_magnetization)))


if __name__ == "__main__":
    unittest.main()
