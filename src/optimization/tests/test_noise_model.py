"""Tests for complex MRI noise injection and CNR calculation."""

import unittest

import numpy as np

from src.optimization.noise import add_mri_noise, compute_cnr


class MRINoiseModelTests(unittest.TestCase):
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

    def test_invalid_noise_sigma_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            add_mri_noise(np.ones(1, dtype=np.complex64), sigma=0.0)
        with self.assertRaises(ValueError):
            compute_cnr(1.0, 0.0, sigma_noise=float("nan"))


if __name__ == "__main__":
    unittest.main()
