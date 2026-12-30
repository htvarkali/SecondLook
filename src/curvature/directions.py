"""Reproducible labels for the two Hessian directions used by the XOR pilot."""
import numpy as np


def lowest_two(hessians):
    """Return all eigenvalues and the first two sign-normalized eigenvectors.

    Flip each column so its largest-magnitude entry is positive. NumPy's
    argmax uses the first index in an exact tie. This rule fixes a sign,
    but cannot identify a unique direction in a repeated eigenspace.
    """
    values, vectors = np.linalg.eigh(hessians)
    tolerance = 1e-12 * np.maximum(1.0, np.max(np.abs(values), axis=-1, keepdims=True))
    if np.any(np.diff(values[..., :3], axis=-1) <= tolerance):
        raise ValueError("The two lowest eigendirections must be spectrally isolated")
    axes = vectors[..., :2]
    index = np.argmax(np.abs(axes), axis=-2, keepdims=True)
    pivots = np.take_along_axis(axes, index, axis=-2)
    return values, np.where(pivots < 0, -axes, axes)
