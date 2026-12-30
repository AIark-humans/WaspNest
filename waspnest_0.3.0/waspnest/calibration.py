"""Distance-dependent detection probabilities fitted from measurements."""
from collections.abc import Iterable
from dataclasses import dataclass, field
import math
from numbers import Real


def _measurement(value, name, *, upper=math.inf):
    """Convert a real measurement and enforce finite, nonnegative bounds."""
    if isinstance(value, Real) and not isinstance(value, bool) and 0 <= value <= upper:
        try:
            number = float(value)
        except OverflowError:
            pass
        else:
            if math.isfinite(number):
                return number
    raise ValueError(f"{name} must be finite and in [0, {upper}]")


def _log_ratio(distance, origin, reference):
    """Compute log(1 + (distance - origin) / reference) with finite intermediates."""
    delta = distance - origin
    ratio = delta / reference
    if math.isinf(ratio):
        return math.log(delta) - math.log(reference)
    return math.log1p(ratio)


def _fit_line(xs, ys):
    """Return the intercept and slope of an ordinary least-squares line."""
    x_mean = math.fsum(xs) / len(xs)
    y_mean = math.fsum(ys) / len(ys)
    centered_x = [x - x_mean for x in xs]
    covariance = math.fsum(dx * (y - y_mean) for dx, y in zip(centered_x, ys))
    variance = math.fsum(dx * dx for dx in centered_x)
    slope = covariance / variance
    return y_mean - slope * x_mean, slope


def _fit_decay(xs, ys):
    """Fit a bounded amplitude times an exponential decay on coordinates in [0, 1]."""
    def evaluate(rate):
        """At a given rate, solve for the amplitude that minimizes squared error."""
        weights = [math.exp(-rate * x) for x in xs]
        weighted_sum = math.fsum(weight * value for weight, value in zip(weights, ys))
        weight_squared_sum = math.fsum(weight * weight for weight in weights)
        amplitude = min(1.0, weighted_sum / weight_squared_sum)
        error = math.fsum((y - amplitude * w) ** 2 for w, y in zip(weights, ys))
        return error, rate, amplitude

    # Stop expanding once even the nearest non-anchor weight is negligible.
    nearest = min(x for x in xs if x > 0)
    candidates = [evaluate(0.0)]
    for exponent in range(-8, 55):
        rate = 2.0 ** exponent
        candidates.append(evaluate(rate))
        if rate * nearest >= 40:
            break
    best = min(candidates)
    winner = candidates.index(best)
    lower = candidates[max(0, winner - 1)][1]
    upper = candidates[min(len(candidates) - 1, winner + 1)][1]
    for _ in range(48):
        third = (upper - lower) / 3
        left = evaluate(lower + third)
        right = evaluate(upper - third)
        best = min(best, left, right)
        if left[0] <= right[0]:
            upper = right[1]
        else:
            lower = left[1]
    return best


def scan_probability(probability: float, calibration_dt_s: float | None, dt: float | None) -> float:
    """Convert between scan intervals under a constant detection hazard."""
    if calibration_dt_s is None or dt is None or calibration_dt_s == dt:
        return probability
    scan_ratio = dt / calibration_dt_s
    # Avoid losing small nonzero probabilities to rounding in 1 - (1 - p)**r.
    if scan_ratio == 0 or probability == 0:
        return 0.0
    if probability == 1:
        return 1.0
    return -math.expm1(scan_ratio * math.log1p(-probability))


@dataclass(frozen=True, slots=True, init=False)
class DetectionCurve:
    """Fit linear, exponential, or power-law probabilities from distance measurements. Outside the measured range, use the nearest fitted endpoint."""
    distances_m: tuple[float, ...]
    probabilities: tuple[float, ...]
    regression: str
    _reference: float = field(init=False, repr=False, compare=False)
    _span: float = field(init=False, repr=False, compare=False)
    _amplitude: float = field(init=False, repr=False, compare=False)
    _slope: float = field(init=False, repr=False, compare=False)

    def __init__(self, distances_m: Iterable[float], probabilities: Iterable[float], *,
                 regression: str = "power_law"):
        """Copy and validate the measurement arrays, then fit the selected model once."""
        if not isinstance(regression, str) or regression not in ("power_law", "linear", "exponential"):
            raise ValueError("regression must be 'power_law', 'linear', or 'exponential'")
        try:
            distances = tuple(_measurement(x, "distance_m") for x in distances_m)
            chances = tuple(_measurement(y, "probability", upper=1) for y in probabilities)
        except TypeError as exc:
            raise ValueError("distances_m and probabilities must be numeric iterables") from exc
        if len(distances) != len(chances):
            raise ValueError("distances_m and probabilities must have the same length")
        if len(set(distances)) < 2:
            raise ValueError("at least two distinct distances are required")
        distances, chances = zip(*sorted(zip(distances, chances)))
        origin = distances[0]
        reference = 0.0
        span = distances[-1] - origin
        if regression == "power_law":
            reference = origin or next(x for x in distances if x > 0)
            span = _log_ratio(distances[-1], origin, reference)
        object.__setattr__(self, "distances_m", distances)
        object.__setattr__(self, "probabilities", chances)
        object.__setattr__(self, "regression", regression)
        object.__setattr__(self, "_reference", reference)
        object.__setattr__(self, "_span", span)

        xs = tuple(self._coordinate(distance) for distance in distances)
        if all(y == chances[0] for y in chances):
            amplitude, slope = chances[0], 0.0
        elif regression == "linear":
            amplitude, slope = _fit_line(xs, chances)
        else:
            # Fit both slope directions with the peak anchored to the appropriate
            # endpoint so the exponential stays bounded over the calibrated domain.
            falling = _fit_decay(xs, chances)
            rising = _fit_decay(tuple(1 - x for x in xs), chances)
            if rising[0] < falling[0]:
                _, slope, amplitude = rising
            else:
                _, rate, amplitude = falling
                slope = -rate
        object.__setattr__(self, "_amplitude", amplitude)
        object.__setattr__(self, "_slope", slope)

    def _coordinate(self, distance_m):
        """Map an in-range distance to [0, 1] in the model's fit coordinates."""
        origin = self.distances_m[0]
        value = (_log_ratio(distance_m, origin, self._reference)
                 if self._reference else distance_m - origin)
        return value / self._span

    def __call__(self, distance_m: float) -> float:
        """Return the fitted per-scan probability at a finite nonnegative distance."""
        distance = _measurement(distance_m, "distance_m")
        x = self._coordinate(min(self.distances_m[-1], max(self.distances_m[0], distance)))
        if self.regression == "linear":
            return min(1.0, max(0.0, self._amplitude + self._slope * x))
        offset = x - 1 if self._slope > 0 else x
        return self._amplitude * math.exp(self._slope * offset)

    def to_dict(self) -> dict:
        """Return JSON-ready measurements and regression settings for reconstruction."""
        return {"distances_m": list(self.distances_m), "probabilities": list(self.probabilities),
                "regression": self.regression}
