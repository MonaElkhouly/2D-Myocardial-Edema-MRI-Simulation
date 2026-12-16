"""Complex-domain MRI noise and signal-difference CNR calculations."""

from numbers import Real

import numpy as np

from src.bSSFP.readout import reconstruct_image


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


def add_kspace_noise(
    kspace: np.ndarray,
    sigma_image_component_au: float,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Add complex white noise in k-space and reconstruct a magnitude image.

    ``sigma_image_component_au`` is the target standard deviation of each
    real/imaginary component after the repository's size-normalized 2D IFFT.
    The corresponding k-space component sigma is scaled by ``sqrt(Npixels)``.
    """
    data = np.asarray(kspace)
    if data.ndim != 2 or min(data.shape) == 0:
        raise ValueError("kspace must be a non-empty 2D array.")
    if not np.iscomplexobj(data):
        raise TypeError("kspace must contain complex-valued data.")
    if not np.all(np.isfinite(data)):
        raise ValueError("kspace must contain only finite values.")
    sigma_image_component_au = _positive_finite(
        "sigma_image_component_au", sigma_image_component_au
    )

    sigma_kspace_component_au = sigma_image_component_au * np.sqrt(data.size)
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma_kspace_component_au, size=data.shape) + 1j * (
        rng.normal(0.0, sigma_kspace_component_au, size=data.shape)
    )
    noisy_kspace = data.astype(np.complex128, copy=False) + noise
    noisy_complex_image = reconstruct_image(noisy_kspace)
    noisy_magnitude_image = np.abs(noisy_complex_image)
    return (
        noisy_kspace,
        noisy_complex_image,
        noisy_magnitude_image,
        float(sigma_kspace_component_au),
    )


def estimate_noise_std(
    magnitude_image: np.ndarray,
    noise_roi_mask: np.ndarray,
) -> float:
    """Measure magnitude-noise SD within a background or noise-only ROI."""
    image = np.asarray(magnitude_image, dtype=np.float64)
    mask = np.asarray(noise_roi_mask, dtype=bool)
    if image.ndim != 2 or image.shape != mask.shape:
        raise ValueError("Magnitude image and noise ROI mask must match in 2D.")
    values = image[mask]
    if values.size < 2:
        raise ValueError("Noise ROI must contain at least two pixels.")
    if not np.all(np.isfinite(values)):
        raise ValueError("Noise ROI magnitude values must be finite.")
    noise_std = float(np.std(values, ddof=1))
    if noise_std <= 0.0 or not np.isfinite(noise_std):
        raise ValueError("Measured noise standard deviation must be positive.")
    return noise_std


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


__all__ = [
    "add_mri_noise",
    "add_kspace_noise",
    "estimate_noise_std",
    "compute_cnr",
]
