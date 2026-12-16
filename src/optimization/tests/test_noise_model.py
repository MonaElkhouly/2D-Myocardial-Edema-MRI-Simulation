"""Tests for complex MRI noise injection and CNR calculation."""

import unittest

import numpy as np

from src.bSSFP.config import DEFAULT_CONFIG
from src.bSSFP.readout import BSSFPReadoutResult
from src.optimization.experiment_utils import evaluate_readout
from src.optimization.noise import (
    add_kspace_noise,
    add_mri_noise,
    compute_cnr,
    estimate_noise_std,
)


class MRINoiseModelTests(unittest.TestCase):
    def test_signal_summary_reports_fat_to_normal_suppression_ratio(self) -> None:
        image_magnitude = np.array(
            [[0.0, 0.0], [2.0, 4.0], [1.0, 2.0]],
            dtype=np.float32,
        )
        labels = np.array(
            [[0, 0], [2, 3], [4, 2]],
            dtype=np.uint8,
        )
        result = BSSFPReadoutResult(
            kspace=np.zeros(image_magnitude.shape, dtype=np.complex64),
            image_complex=image_magnitude.astype(np.complex64),
            image_magnitude=image_magnitude,
            tissue_labels=labels,
            kx_cycles_per_m=np.arange(2, dtype=np.float32),
            ky_cycles_per_m=np.arange(3, dtype=np.float32),
            center_sample_time_ms=0.0,
            center_sample_offset_ms=0.0,
            ti_fat_ms=0.0,
            wait_duration_ms=0.0,
            te_prep_ms=60.0,
            mode="T2STIR",
            config=DEFAULT_CONFIG,
        )

        metrics = evaluate_readout(result, seed=3)

        self.assertAlmostEqual(metrics["fat_to_normal_ratio"], 0.5)

    def test_noise_is_reproducible_and_magnitude_comes_from_complex_image(self) -> None:
        image = np.array([[1.0 + 0.25j, 0.4 - 0.8j]], dtype=np.complex64)

        noisy_first, magnitude_first = add_mri_noise(image, sigma=0.05, seed=7)
        noisy_second, magnitude_second = add_mri_noise(image, sigma=0.05, seed=7)

        np.testing.assert_array_equal(noisy_first, noisy_second)
        np.testing.assert_array_equal(magnitude_first, np.abs(noisy_first))
        np.testing.assert_array_equal(magnitude_first, magnitude_second)
        self.assertTrue(np.iscomplexobj(noisy_first))

    def test_real_and_imaginary_noise_components_use_requested_sigma(self) -> None:
        sigma = 0.05
        zero_image = np.zeros(100_000, dtype=np.complex64)

        noisy, _ = add_mri_noise(zero_image, sigma=sigma, seed=11)

        self.assertAlmostEqual(float(np.std(noisy.real)), sigma, delta=0.001)
        self.assertAlmostEqual(float(np.std(noisy.imag)), sigma, delta=0.001)

    def test_cnr_matches_defined_signal_difference_formula(self) -> None:
        self.assertAlmostEqual(compute_cnr(0.75, 0.20, 0.05), 11.0)

    def test_kspace_noise_reconstructs_rayleigh_background_with_requested_sigma(self) -> None:
        shape = (96, 128)
        sigma_image = 0.05
        zero_kspace = np.zeros(shape, dtype=np.complex64)

        noisy_kspace, noisy_complex, magnitude, sigma_kspace = add_kspace_noise(
            zero_kspace,
            sigma_image_component_au=sigma_image,
            seed=19,
        )

        self.assertAlmostEqual(sigma_kspace, sigma_image * np.sqrt(np.prod(shape)))
        self.assertTrue(np.iscomplexobj(noisy_kspace))
        np.testing.assert_allclose(magnitude, np.abs(noisy_complex))
        self.assertAlmostEqual(float(np.std(noisy_complex.real)), sigma_image, delta=0.001)
        self.assertAlmostEqual(float(np.std(noisy_complex.imag)), sigma_image, delta=0.001)
        expected_rayleigh_std = sigma_image * np.sqrt((4.0 - np.pi) / 2.0)
        self.assertAlmostEqual(
            float(np.std(magnitude)), expected_rayleigh_std, delta=0.001
        )

    def test_noise_sd_is_measured_from_noise_roi(self) -> None:
        magnitude = np.array([[0.1, 0.2], [0.3, 0.4]])
        roi = np.array([[True, True], [False, False]])
        self.assertAlmostEqual(
            estimate_noise_std(magnitude, roi),
            float(np.std([0.1, 0.2], ddof=1)),
        )

    def test_invalid_noise_sigma_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            add_mri_noise(np.ones(1, dtype=np.complex64), sigma=0.0)
        with self.assertRaises(ValueError):
            compute_cnr(1.0, 0.0, sigma_noise=float("nan"))


if __name__ == "__main__":
    unittest.main()
