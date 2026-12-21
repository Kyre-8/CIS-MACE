"""Energy-domain Gaussian-broadened absorption spectra."""

import numpy as np
import torch

HC_EV_NM = 1239.8419843320026


def gaussian_absorption(energy_grid_ev, excitation_energies_ev, oscillator_strengths, sigma_ev=0.10):
    """Oscillator-strength density per eV. ``sigma_ev`` is the Gaussian standard deviation.

    State arrays may have leading batch dimensions; the last axis indexes states.
    Every line integrates to its oscillator strength; no peak-height normalization is applied.
    """
    grid = np.asarray(energy_grid_ev, dtype=float)
    energies = np.asarray(excitation_energies_ev, dtype=float)
    strengths = np.asarray(oscillator_strengths, dtype=float)
    if not np.isfinite(sigma_ev) or sigma_ev <= 0:
        raise ValueError("Gaussian sigma must be positive")
    if grid.ndim != 1 or not np.isfinite(grid).all() or energies.ndim < 1 or energies.shape != strengths.shape:
        raise ValueError("Expected a finite one-dimensional grid and paired state energies/strengths")
    if not np.isfinite(energies).all() or not np.isfinite(strengths).all() or np.any(energies <= 0) or np.any(strengths < 0):
        raise ValueError("An absorption spectrum requires positive finite energies and nonnegative finite oscillator strengths")
    displacement = (grid - energies[..., :, None]) / sigma_ev
    kernels = np.exp(-0.5 * displacement ** 2) / (sigma_ev * np.sqrt(2 * np.pi))
    return (kernels * strengths[..., :, None]).sum(axis=-2)


def gaussian_fwhm(sigma_ev):
    return 2 * np.sqrt(2 * np.log(2)) * sigma_ev


def gaussian_spectrum_inner(energies_a, strengths_a, energies_b, strengths_b, sigma_ev=0.10):
    """Exact integrated product of two broadened spectra, one value per molecule.

    All input tensors have shape (batch, states). The calculation uses FP64 to
    resolve small spectral differences near convergence and retains autograd.
    """
    if not np.isfinite(sigma_ev) or sigma_ev <= 0:
        raise ValueError("Gaussian sigma must be positive")
    gaps = energies_a.double().unsqueeze(-1) - energies_b.double().unsqueeze(-2)
    overlap = torch.exp(-gaps.square() / (4 * sigma_ev ** 2)) / (2 * np.sqrt(np.pi) * sigma_ev)
    return (strengths_a.double().unsqueeze(-1) * strengths_b.double().unsqueeze(-2) * overlap).sum((-1, -2))


def gaussian_spectrum_squared_error(energies, strengths, target_energies, target_strengths, sigma_ev=0.10):
    """Integral of (predicted absorption - reference absorption)^2 over energy."""
    predicted = gaussian_spectrum_inner(energies, strengths, energies, strengths, sigma_ev)
    target = gaussian_spectrum_inner(target_energies, target_strengths, target_energies, target_strengths, sigma_ev)
    cross = gaussian_spectrum_inner(energies, strengths, target_energies, target_strengths, sigma_ev)
    return (predicted + target - 2 * cross).clamp_min(0)
