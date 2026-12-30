"""Static two-dimensional scalar fields for WaspNest experiments."""

from __future__ import annotations

from array import array
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from math import atan2, ceil, cos, exp, floor, fsum, hypot, isfinite, tau, ulp
from numbers import Real
from operator import add, mul, sub, truediv
from random import Random
from typing import Literal

__all__ = ["ScalarField"]
Point = tuple[float, float]
Span = float | tuple[float, float]


def _number(value, label="value"):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{label} must be a real number")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} is too large") from exc
    if not isfinite(value):
        raise ValueError(f"{label} must be finite")
    return value


def _positive(value, label):
    value = _number(value, label)
    if value <= 0:
        raise ValueError(f"{label} must be positive")
    return value


def _integer(value, label):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer")
    return value


def _snap(q):
    nearest = round(q)
    return nearest if abs(q - nearest) <= 8 * ulp(q) else q


def _count(length, spacing):
    q = length / spacing
    if not isfinite(q) or q < 0.5 or not isinstance(_snap(q), int):
        raise ValueError("each dimension must be a positive multiple of resolution")
    return round(q)


def _span(value, label, *, positive=False):
    lo, hi = value if isinstance(value, tuple) else (value, value)
    lo, hi = _number(lo, label), _number(hi, label)
    if lo > hi or (positive and lo <= 0):
        raise ValueError(f"invalid {label} interval")
    return lo, hi


def _roughness(value):
    value = _number(value, "roughness")
    if not 0 <= value <= 1:
        raise ValueError("roughness must lie in [0, 1]")
    return value


@dataclass(frozen=True, slots=True, eq=False, init=False)
class ScalarField:
    """A mutable raster with fixed geometry. In-place edits return None."""

    name: str
    width: float
    height: float
    resolution: float
    rows: int
    cols: int
    _data: array = field(repr=False)

    def __init__(self, name: str, *, width: float, height: float,
                 resolution: float, initial_value: float = 0.0) -> None:
        if not isinstance(name, str):
            raise TypeError("name must be a string")
        if not name.strip():
            raise ValueError("name must contain a non-whitespace character")
        width = _positive(width, "width")
        height = _positive(height, "height")
        resolution = _positive(resolution, "resolution")
        rows = _count(height, resolution)
        cols = _count(width, resolution)
        initial_value = _number(initial_value, "initial_value")

        # Store one double per cell in a contiguous, row-major buffer.
        # Only the buffer's contents are mutable, not the field's geometry.
        data = array("d", [initial_value]) * (rows * cols)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "width", width)
        object.__setattr__(self, "height", height)
        object.__setattr__(self, "resolution", resolution)
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "cols", cols)
        object.__setattr__(self, "_data", data)

    @property
    def shape(self) -> tuple[int, int]:
        return self.rows, self.cols

    @classmethod
    def from_rows(cls, name: str, values: Iterable[Iterable[float]], *,
                  resolution: float) -> ScalarField:
        resolution = _positive(resolution, "resolution")
        data = array("d")
        cols = None
        rows = 0
        for row in values:
            start = len(data)
            data.extend(_number(v) for v in row)
            size = len(data) - start
            if not size or (cols is not None and size != cols):
                raise ValueError("rows must be rectangular and nonempty")
            cols = size
            rows += 1
        if not rows:
            raise ValueError("expected at least one row")
        result = cls(name, width=cols * resolution, height=rows * resolution,
                     resolution=resolution)
        result._data[:] = data
        return result

    @classmethod
    def from_function(cls, name: str, fn: Callable[[float, float], float], *,
                      width: float, height: float, resolution: float) -> ScalarField:
        result = cls(name, width=width, height=height, resolution=resolution)
        for row in range(result.rows):
            for col in range(result.cols):
                x, y = result.center(row, col)
                result.set(row, col, fn(x, y))
        return result

    def to_rows(self) -> list[list[float]]:
        rows = []
        for row in range(self.rows):
            start = row * self.cols
            end = start + self.cols
            rows.append(self._data[start:end].tolist())
        return rows

    def copy(self, *, name: str | None = None) -> ScalarField:
        result = ScalarField(self.name if name is None else name, width=self.width,
                             height=self.height, resolution=self.resolution)
        result._data[:] = self._data
        return result

    def contains(self, x: float, y: float) -> bool:
        x, y = _number(x, "x"), _number(y, "y")
        return 0 <= x <= self.width and 0 <= y <= self.height

    def _coordinates(self, x, y):
        x, y = _number(x, "x"), _number(y, "y")
        if not self.contains(x, y):
            raise ValueError("point outside field")
        return x / self.resolution, y / self.resolution

    def index_at(self, x: float, y: float) -> tuple[int, int]:
        u, v = self._coordinates(x, y)
        # Internal boundaries belong to the upper/right cell, while the
        # outermost boundaries are included in the last row and column.
        row = min(self.rows - 1, floor(_snap(v)))
        col = min(self.cols - 1, floor(_snap(u)))
        return row, col

    def _offset(self, row, col):
        _integer(row, "row")
        _integer(col, "col")
        if not (0 <= row < self.rows and 0 <= col < self.cols):
            raise IndexError("cell outside field")
        return row * self.cols + col

    def center(self, row: int, col: int) -> Point:
        self._offset(row, col)
        x = (col + 0.5) * self.resolution
        y = (row + 0.5) * self.resolution
        return x, y

    def get(self, row: int, col: int) -> float:
        return self._data[self._offset(row, col)]

    def set(self, row: int, col: int, value: float) -> None:
        self._data[self._offset(row, col)] = _number(value)

    def sample(self, x: float, y: float, *,
               method: Literal["cell", "bilinear"] = "cell") -> float:
        if method == "cell":
            row, col = self.index_at(x, y)
            return self.get(row, col)
        if method != "bilinear":
            raise ValueError("method must be 'cell' or 'bilinear'")
        # Convert world coordinates to fractional cell-center indices.
        u, v = self._coordinates(x, y)
        u = max(0, min(self.cols - 1, _snap(u - 0.5)))
        v = max(0, min(self.rows - 1, _snap(v - 0.5)))

        left_col = floor(u)
        bottom_row = floor(v)
        right_col = min(left_col + 1, self.cols - 1)
        top_row = min(bottom_row + 1, self.rows - 1)
        x_fraction = u - left_col
        y_fraction = v - bottom_row

        bottom_left = self.get(bottom_row, left_col)
        bottom_right = self.get(bottom_row, right_col)
        top_left = self.get(top_row, left_col)
        top_right = self.get(top_row, right_col)

        # Interpolate horizontally along each row, then vertically.
        bottom = (1 - x_fraction) * bottom_left + x_fraction * bottom_right
        top = (1 - x_fraction) * top_left + x_fraction * top_right
        return _number((1 - y_fraction) * bottom + y_fraction * top)

    def fill(self, value: float) -> None:
        self._data[:] = array("d", [_number(value)]) * len(self._data)

    def _paint(self, center, reach, kernel):
        x, y = center
        cx, cy = self._coordinates(x, y)
        d = self.resolution

        def limits(q, n):
            if reach is None or reach / d >= n:
                return range(n)
            h = reach / d
            return range(max(0, floor(q-h)-1), min(n, ceil(q+h)+1))

        columns = limits(cx, self.cols)
        for r in limits(cy, self.rows):
            for c in columns:
                i = r * self.cols + c
                dx, dy = (c+0.5)*d - float(x), (r+0.5)*d - float(y)
                self._data[i] = _number(self._data[i] + kernel(dx, dy))

    def add_gaussian(self, center: Point, *, sigma: float,
                     amplitude: float = 1.0) -> None:
        sigma = _positive(sigma, "sigma")
        a = _number(amplitude, "amplitude")

        def kernel(x, y):
            distance = hypot(x, y)
            scaled_distance = distance / sigma
            return a * exp(-0.5 * scaled_distance * scaled_distance)

        self._paint(center, None, kernel)

    def _blob(self, center, radius, amplitude, roughness, rng):
        # Three smooth angular harmonics keep the support inside the radius.
        phases = []
        for _ in range(3):
            phases.append(tau * rng.random())

        def kernel(x, y):
            dist = hypot(x, y)
            if dist >= radius:
                return 0.0
            if dist == 0:
                return amplitude
            theta = atan2(y, x)
            wave = 0.0
            for frequency, phase in zip((2, 3, 5), phases):
                wave += cos(frequency * theta + phase)
            wave /= 3
            edge = radius * (1 - 0.4 * roughness * (1 - wave))
            if dist >= edge:
                return 0.0
            fraction = dist / edge
            taper = 1 - fraction * fraction
            return amplitude * taper ** 2

        self._paint(center, radius, kernel)

    def add_blob(self, center: Point, *, radius: float, seed: int,
                 amplitude: float = 1.0, roughness: float = 0.65) -> None:
        self._blob(center, _positive(radius, "radius"), _number(amplitude),
                   _roughness(roughness), Random(_integer(seed, "seed")))

    def add_blobs(self, count: int, *, radius: Span, seed: int,
                  amplitude: Span = 1.0, roughness: float = 0.65) -> None:
        if _integer(count, "count") < 0:
            raise ValueError("count cannot be negative")
        radii = _span(radius, "radius", positive=True)
        amplitudes = _span(amplitude, "amplitude")
        roughness = _roughness(roughness)
        rng = Random(_integer(seed, "seed"))

        def draw(lo, hi):
            t = rng.random()
            return (1-t)*lo + t*hi if lo != hi else lo

        for _ in range(count):
            x = rng.random() * self.width
            y = rng.random() * self.height
            blob_radius = draw(*radii)
            blob_amplitude = draw(*amplitudes)
            self._blob((x, y), blob_radius, blob_amplitude, roughness, rng)

    def add_noise(self, std: float, *, seed: int) -> None:
        std = _number(std, "std")
        if std < 0:
            raise ValueError("std cannot be negative")
        rng = Random(_integer(seed, "seed"))
        for i, value in enumerate(self._data):
            self._data[i] = _number(value + rng.gauss(0, std))

    def map_values(self, fn: Callable[[float], float]) -> ScalarField:
        result = self.copy()
        for i, value in enumerate(self._data):
            result._data[i] = _number(fn(value))
        return result

    def clip(self, low: float, high: float) -> ScalarField:
        low, high = _span((low, high), "clip")
        return self.map_values(lambda v: min(high, max(low, v)))

    def normalize(self) -> ScalarField:
        low, high = min(self._data), max(self._data)
        if low == high:
            return self.map_values(lambda v: 0.0)
        if not isfinite(high-low):
            return self.map_values(lambda v: (v/2-low/2)/(high/2-low/2))
        return self.map_values(lambda v: (v-low)/(high-low))

    def threshold(self, cutoff: float) -> ScalarField:
        cutoff = _number(cutoff, "cutoff")
        return self.map_values(lambda v: 1.0 if v >= cutoff else 0.0)

    def integral(self) -> float:
        return _number(fsum(self._data) * self.resolution * self.resolution)

    def _require_matching_grid(self, other: ScalarField) -> None:
        if not isinstance(other, ScalarField):
            raise TypeError("expected a ScalarField")
        if self.shape != other.shape or self.resolution != other.resolution:
            raise ValueError("fields must share shape and resolution")

    def overlaps(self, other: ScalarField) -> bool:
        """Return whether both fields have a nonzero value in any shared cell."""
        self._require_matching_grid(other)
        return any(a != 0.0 and b != 0.0 for a, b in zip(self._data, other._data))

    def superimpose(self, other: ScalarField) -> ScalarField:
        """Combine two fields pointwise; the default is linear addition.

        Override this method in a subclass to change the interaction. Return
        a new field on the same grid without editing either input. A scenario
        calls incoming_field.superimpose(accumulated_field) in field order.
        """
        self._require_matching_grid(other)
        return self + other

    @classmethod
    def _kind(cls) -> str:
        if cls is ScalarField:
            return "scalar"
        return f"{cls.__module__}.{cls.__qualname__}"

    def to_dict(self) -> dict:
        """Serialize the raster and identify custom field types explicitly."""
        return {"kind": type(self)._kind(), "name": self.name,
                "width": self.width, "height": self.height,
                "resolution": self.resolution, "values": self.to_rows()}

    @classmethod
    def from_dict(cls, data: dict) -> ScalarField:
        """Restore a raster; custom types must be loaded by their own class."""
        if data.get("kind", "scalar") != cls._kind():
            raise ValueError(f"cannot load field kind {data.get('kind')!r} as {cls._kind()!r}")
        raster = cls.from_rows(data["name"], data["values"], resolution=data["resolution"])
        result = cls(data["name"], width=data["width"], height=data["height"],
                     resolution=data["resolution"])
        result._require_matching_grid(raster)
        result._data[:] = raster._data
        return result

    def _combine(self, other, op):
        if isinstance(other, ScalarField):
            self._require_matching_grid(other)
            result = self.copy()
            for i, (a, b) in enumerate(zip(self._data, other._data)):
                result._data[i] = _number(op(a, b))
            return result
        value = _number(other, "operand")
        return self.map_values(lambda v: op(v, value))

    def __add__(self, other):
        return self._combine(other, add)

    __radd__ = __add__

    def __sub__(self, other):
        return self._combine(other, sub)

    def __rsub__(self, other):
        return self._combine(other, lambda a, b: b-a)

    def __mul__(self, other):
        return self._combine(other, mul)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self._combine(other, truediv)

    def __rtruediv__(self, other):
        return self._combine(other, lambda a, b: b/a)
