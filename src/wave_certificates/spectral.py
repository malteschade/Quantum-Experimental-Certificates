"""Truncated output-space projectors Q_lambda for spectral loss evaluation."""

import numpy as np
from scipy.linalg import eigh
from scipy.linalg.blas import dsyrk


def spectrum(matrix):
    """Return left singular vectors and singular values via the Gram matrix G G^T."""
    gram = dsyrk(1.0, np.asfortranarray(matrix), lower=0)
    eigvals, eigvecs = eigh(gram, lower=False, check_finite=True)
    order = np.argsort(eigvals)[::-1]
    return eigvecs[:, order], np.sqrt(np.maximum(0.0, eigvals[order]))


def project(spectral_data, vector, threshold):
    """Apply the orthogonal projector Q_threshold onto singular values > threshold."""
    left, values = spectral_data
    kept = left[:, values > threshold]
    return kept @ (kept.T @ vector)
