"""CPU-only gradient display mappings; stored gradients are never modified."""
import math
import numpy as np
from matplotlib.colors import Normalize, SymLogNorm

MODES = ("shared-symlog", "independent-linear", "shared-linear")
TITLES = {
    "shared-symlog": "shared symmetric-log scale",
    "independent-linear": "independent max-abs normalization (structure only)",
    "shared-linear": "shared linear scale",
}


def matrix_statistics(value):
    if value is None:
        return None
    if value.ndim != 2 or not np.isfinite(value).all():
        raise ValueError("Expected a finite 2-D matrix")
    absolute = np.abs(value)
    return {
        "count": int(value.size),
        "zero_count": int(np.count_nonzero(value == 0)),
        "min": float(value.min()), "max": float(value.max()),
        "max_abs": float(absolute.max()),
        "mean": float(np.mean(value, dtype=np.float64)),
        "rms": float(np.sqrt(np.mean(np.square(value, dtype=np.float64)))),
        "abs_p50": float(np.percentile(absolute, 50)),
        "abs_p99": float(np.percentile(absolute, 99)),
    }


def gradient_statistics(value):
    """Backward-compatible name for statistics over any finite matrix."""
    return matrix_statistics(value)


def display_mapping(arrays, mode, linthresh_ratio=1e-4):
    if mode not in MODES:
        raise ValueError("Unsupported normalization: " + str(mode))
    if not np.isfinite(linthresh_ratio) or not 1e-12 <= linthresh_ratio <= 1:
        raise ValueError("symlog linthresh ratio must be finite and in [1e-12, 1]")
    maxima = {stage: float(np.abs(value).max()) if value is not None else None
              for stage, value in arrays.items()}
    peak = max([value for value in maxima.values() if value is not None] or [0.])
    limit = peak or 1.
    metadata = {"mode": mode, "shared": mode != "independent-linear",
                "actual_max_abs": peak, "vmin": -limit, "vmax": limit,
                "linthresh": None, "base": None, "divisors": None}
    displayed = arrays
    if mode == "shared-symlog":
        metadata.update(linthresh=limit * linthresh_ratio, base=10)
        exponents = list(range(math.ceil(math.log10(metadata["linthresh"])), math.floor(math.log10(limit)) + 1))
        if len(exponents) > 5:
            exponents = [exponents[int(index)] for index in np.linspace(0, len(exponents) - 1, 5)]
        positive_ticks = [10. ** exponent for exponent in exponents] or [limit]
        metadata["ticks"] = [-value for value in reversed(positive_ticks)] + [0.] + positive_ticks
        norm = SymLogNorm(linthresh=metadata["linthresh"], linscale=1.,
                          vmin=-limit, vmax=limit, base=10)
    elif mode == "independent-linear":
        divisors = {stage: (value or 1.) if value is not None else None
                    for stage, value in maxima.items()}
        displayed = {stage: value / divisors[stage] if value is not None else None
                     for stage, value in arrays.items()}
        metadata.update(vmin=-1., vmax=1., divisors=divisors)
        norm = Normalize(vmin=-1., vmax=1.)
    else:
        norm = Normalize(vmin=-limit, vmax=limit)
    return displayed, norm, metadata


def matrix_difference(before, after, *, quantity="matrix"):
    """Subtract raw matrices before display scaling; missing data is not zero."""
    for value in (before, after):
        if value is not None and (value.ndim != 2 or not np.isfinite(value).all()):
            raise ValueError("Expected finite 2-D matrices")
    if before is None or after is None:
        return None
    if before.shape != after.shape:
        raise ValueError("Matrix shapes must match for after - before")
    difference = np.subtract(after, before)
    if not np.isfinite(difference).all():
        raise ValueError("Non-finite matrix difference")
    return difference


def gradient_difference(before, after):
    """Backward-compatible raw after-minus-before gradient subtraction."""
    return matrix_difference(before, after, quantity="gradient")
