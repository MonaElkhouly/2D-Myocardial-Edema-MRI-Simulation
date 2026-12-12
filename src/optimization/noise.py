"""Complex-domain MRI noise and signal-difference CNR calculations."""

from numbers import Real

import numpy as np


def _positive_finite(name: str, value: Real) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")
    result = float(value)
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and greater than zero.")
    return result


def add_mri_noise(
    complex_image: np.ndarray,
    sigma: float,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Add independent Gaussian noise to complex image components.

    ``sigma`` is the standard deviation of each real/imaginary component,
    not the standard deviation of the resulting magnitude background.
    """
    image = np.asarray(complex_image)
    if not np.iscomplexobj(image):
        raise TypeError("complex_image must contain complex-valued data.")
    if image.size == 0:
        raise ValueError("complex_image must not be empty.")
    if not np.all(np.isfinite(image)):
        raise ValueError("complex_image must contain only finite values.")
    sigma = _positive_finite("sigma", sigma)

    rng = np.random.default_rng(seed)
    noise_real = rng.normal(0.0, sigma, size=image.shape)
    noise_imag = rng.normal(0.0, sigma, size=image.shape)
    noisy_complex = image.astype(np.complex128, copy=False) + (
        noise_real + 1j * noise_imag
    )
    return noisy_complex, np.abs(noisy_complex)


def compute_cnr(
    edema_mean: float,
    normal_mean: float,
    sigma_noise: float,
) -> float:
    """Compute absolute edema-normal signal difference divided by noise sigma."""
    edema_mean = float(edema_mean)
    normal_mean = float(normal_mean)
    if not np.isfinite(edema_mean) or not np.isfinite(normal_mean):
        raise ValueError("Tissue mean signals must be finite.")
    sigma_noise = _positive_finite("sigma_noise", sigma_noise)
    return abs(edema_mean - normal_mean) / sigma_noise


__all__ = ["add_mri_noise", "compute_cnr"]
