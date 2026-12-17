"""Dense operator emulation, reference source synthesis, and envelope weighting."""

import numpy as np
from scipy.signal import hilbert

from .study import PULSE_SIGMA_SAMPLES, RECEIVER_COUNT, T_FOCUS, T_MAX, target_pulse


class DenseAcquisition:
    """Forward and adjoint application of a dense matrix (e.g., R_x G_iso)."""

    def __init__(self, matrix):
        self.matrix = matrix

    def forward(self, b):
        return self.matrix @ b

    def adjoint(self, x):
        return self.matrix.T @ x


def apply_envelope(values, envelope):
    """Apply diag(x_bar_T) across rows stacked by receiver then time step."""
    weights = np.tile(envelope, RECEIVER_COUNT)
    if values.ndim == 1:
        return weights * values
    return weights[:, None] * values


def reference_source(
    matrix,
    t_focus=T_FOCUS,
    t_max=T_MAX,
    sigma_samples=PULSE_SIGMA_SAMPLES,
):
    """Compute the normalized source G^T e_* / ||G^T e_*||_2 in reduced coordinates."""
    if len(matrix) % RECEIVER_COUNT:
        raise ValueError("Expected operator rows stacked uniformly across receivers")
    n_steps = len(matrix) // RECEIVER_COUNT
    pulse = target_pulse(n_steps, t_focus, t_max, sigma_samples)
    row = np.zeros(matrix.shape[1])
    for receiver in range(RECEIVER_COUNT):
        start = receiver * n_steps
        row += pulse @ matrix[start : start + n_steps]
    norm = float(np.linalg.norm(row))
    if norm == 0 or not np.isfinite(norm):
        raise ValueError("Reference source must be finite and nonzero")
    return row / norm


def target_data(acquisition, b0=None):
    """Compute (b_0, x_0, x_bar_T, x_tilde_0) using the joint analytic Hilbert envelope."""
    if b0 is None:
        b0 = reference_source(acquisition.matrix)
    x0 = acquisition.forward(b0)
    analytic = hilbert(x0.reshape(RECEIVER_COUNT, -1), axis=1)
    envelope = np.linalg.norm(analytic, axis=0)
    peak = float(envelope.max())
    if peak == 0 or not np.isfinite(peak):
        raise ValueError("Measured response must be finite and nonzero")
    envelope /= peak
    return b0, x0, envelope, apply_envelope(x0, envelope)
