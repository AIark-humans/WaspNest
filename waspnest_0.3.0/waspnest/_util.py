"""Shared numeric validation and JSON helpers (accept NumPy scalars, reject bool)."""
from numbers import Integral, Real


def is_real(value) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool)


def is_int(value) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool)


def json_default(value):
    """json.dumps default hook that converts NumPy-style scalars to plain int/float."""
    if is_int(value):
        return int(value)
    if is_real(value):
        return float(value)
    raise TypeError(f"{type(value).__name__} is not JSON serializable")
