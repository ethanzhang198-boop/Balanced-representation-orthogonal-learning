"""Restricted cubic spline basis used by the dose-response analysis."""

import numpy as np


def restricted_cubic_spline_basis(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Harrell-style RCS basis: one linear and K-2 nonlinear columns."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    knots = np.asarray(knots, dtype=np.float64).reshape(-1)
    if len(knots) < 4 or not np.all(np.diff(knots) > 0):
        raise ValueError(f"RCS knots must be strictly increasing: {knots}")
    first, penultimate, last = knots[0], knots[-2], knots[-1]
    scale = (last - first) ** 2
    if scale <= 1e-12 or last - penultimate <= 1e-12:
        raise ValueError("Degenerate RCS knot range.")

    def cube_positive(values: np.ndarray, knot: float) -> np.ndarray:
        return np.maximum(values - knot, 0.0) ** 3

    columns = [x]
    for knot in knots[:-2]:
        nonlinear = (
            cube_positive(x, knot)
            - cube_positive(x, penultimate) * (last - knot) / (last - penultimate)
            + cube_positive(x, last) * (penultimate - knot) / (last - penultimate)
        ) / scale
        columns.append(nonlinear)
    return np.column_stack(columns)
