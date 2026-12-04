"""Noise calibration helpers for clipped noisy SGD.

The training code adds Gaussian noise to the *averaged* clipped gradient and
then multiplies the full update by the step size.  The functions in this file
therefore return the standard deviation in gradient space (``sigma * G`` in
the paper), not the standard deviation of the final parameter update.
"""

from __future__ import annotations

import numpy as np


def _positive_1d(values, name: str) -> np.ndarray:
    array = np.atleast_1d(np.asarray(values, dtype=float))
    if array.ndim != 1 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite one-dimensional array.")
    if np.any(array <= 0):
        raise ValueError(f"{name} must contain only positive values.")
    return array


def gaussian_noise_from_fixed_iterations(
    iterations,
    batch_sizes,
    gradient_clips,
    epsilons,
    *,
    delta: float,
    sample_size: int,
) -> np.ndarray:
    """Return the Proposition-1 noise grid for a fixed iteration count.

    The result has shape ``(iteration, batch, clip, epsilon)``.  Batch size is
    retained as an indexing axis, but every batch slice is identical because
    ``sigma^2 = 8 T log(1/delta) / (n^2 epsilon^2)`` does not depend on batch
    size when ``T`` is fixed.
    """

    iteration_array = _positive_1d(iterations, "iterations")
    batch_array = _positive_1d(batch_sizes, "batch_sizes")
    clip_array = _positive_1d(gradient_clips, "gradient_clips")
    epsilon_array = _positive_1d(epsilons, "epsilons")
    if sample_size <= 0:
        raise ValueError("sample_size must be positive.")
    if not 0 < delta < 1:
        raise ValueError("delta must lie strictly between zero and one.")

    by_iteration_clip_epsilon = np.sqrt(
        8.0
        * np.log(1.0 / delta)
        * iteration_array[:, None, None]
        * clip_array[None, :, None] ** 2
        / (sample_size**2 * epsilon_array[None, None, :] ** 2)
    )
    result = np.broadcast_to(
        by_iteration_clip_epsilon[:, None, :, :],
        (
            len(iteration_array),
            len(batch_array),
            len(clip_array),
            len(epsilon_array),
        ),
    ).copy()
    validate_noise_grid(result, epsilon_array, require_batch_invariance=True)
    return result


def gaussian_noise_from_epochs(
    epochs,
    batch_sizes,
    gradient_clips,
    epsilons,
    *,
    delta: float,
    sample_size: int,
) -> np.ndarray:
    """Return the Proposition-1 grid when epochs ``E=bT/n`` are fixed."""

    epoch_array = _positive_1d(epochs, "epochs")
    batch_array = _positive_1d(batch_sizes, "batch_sizes")
    clip_array = _positive_1d(gradient_clips, "gradient_clips")
    epsilon_array = _positive_1d(epsilons, "epsilons")
    if sample_size <= 0:
        raise ValueError("sample_size must be positive.")
    if not 0 < delta < 1:
        raise ValueError("delta must lie strictly between zero and one.")

    result = np.sqrt(
        8.0
        * np.log(1.0 / delta)
        * epoch_array[:, None, None, None]
        * clip_array[None, None, :, None] ** 2
        / (
            batch_array[None, :, None, None]
            * sample_size
            * epsilon_array[None, None, None, :] ** 2
        )
    )
    validate_noise_grid(result, epsilon_array)
    return result


def validate_noise_grid(
    noise_grid,
    epsilons,
    *,
    require_batch_invariance: bool = False,
) -> None:
    """Fail fast on invalid or privacy-budget-inconsistent noise grids."""

    noise = np.asarray(noise_grid, dtype=float)
    epsilon_array = _positive_1d(epsilons, "epsilons")
    if noise.ndim != 4:
        raise ValueError(
            "noise_grid must have shape (iteration_or_epoch, batch, clip, epsilon)."
        )
    if noise.shape[-1] != len(epsilon_array):
        raise ValueError("The last noise_grid axis must match epsilons.")
    if not np.all(np.isfinite(noise)) or np.any(noise <= 0):
        raise ValueError("Every calibrated noise standard deviation must be finite and positive.")

    epsilon_order = np.argsort(epsilon_array)
    ordered_noise = noise[..., epsilon_order]
    tolerance = 1e-12 * np.maximum(1.0, np.abs(ordered_noise[..., :-1]))
    if np.any(np.diff(ordered_noise, axis=-1) > tolerance):
        raise ValueError(
            "Noise must be non-increasing as epsilon increases for every fixed configuration."
        )

    if require_batch_invariance and noise.shape[1] > 1:
        reference = noise[:, :1, :, :]
        if not np.allclose(noise, reference, rtol=1e-12, atol=1e-15):
            raise ValueError(
                "Fixed-iteration Proposition-1 noise must be invariant to batch size."
            )
