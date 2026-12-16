"""Common JSON encoding for floating-point results."""

import math


def _json_float(value: float) -> float | str | None:
    """Keep finite values numeric, mark missing values and preserve infinity signs."""
    if math.isnan(value):
        return None
    return value if math.isfinite(value) else str(value)
