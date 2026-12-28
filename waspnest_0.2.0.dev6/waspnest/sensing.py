"""Directional bearing measurements and localization helpers."""
from dataclasses import dataclass
import math
from random import Random

from ._geometry import angles, direction, dot, frame, in_cone, offset, rotate, wrap as _wrap
from .calibration import DetectionCurve, scan_probability
from .models import AgentState, Bearing, BearingHit, _number


@dataclass(frozen=True, slots=True)
class BearingCamera:
    """Report body-relative bearings at the end of a tick.

    Field of view is a full sector angle in 2D or a full cone angle in 3D.
    Mount yaw and pitch affect visibility but the reported angles stay body-relative.
    Set calibration_dt_s to the interval used to measure the probability or curve.
    """
    range_m: float
    fov_rad: float
    yaw_rad: float = 0.0
    probability: float = 1.0
    noise_rad: float = 0.0
    false_alarm_rate_hz: float = 0.0
    detection_curve: DetectionCurve | None = None
    calibration_dt_s: float | None = None
    pitch_rad: float = 0.0

    def __post_init__(self):
        _number(self.range_m, "camera range", low=0)
        _number(self.fov_rad, "field of view", low=0, high=math.tau)
        if not self.fov_rad or not self.range_m:
            raise ValueError("camera range and field of view must be positive")
        _number(self.yaw_rad, "camera yaw")
        _number(self.pitch_rad, "camera pitch", low=-math.pi/2, high=math.pi/2)
        _number(self.probability, "detection probability", low=0, high=1)
        _number(self.noise_rad, "bearing standard deviation", low=0)
        _number(self.false_alarm_rate_hz, "false alarm rate", low=0)
        if self.detection_curve is not None and not isinstance(self.detection_curve, DetectionCurve):
            raise TypeError("detection_curve must be a DetectionCurve or None")
        if self.calibration_dt_s is not None:
            _number(self.calibration_dt_s, "calibration interval", low=0)
            if not self.calibration_dt_s:
                raise ValueError("calibration interval must be positive")

    def observe_bearings(self, agent, objects, time_s, dt, rng, clutter_rng):
        spatial = agent.z is not None
        camera_axes = None
        if spatial:
            body_axes = frame(agent.heading, agent.pitch)
            camera_axes = frame(self.yaw_rad, self.pitch_rad)
        elif self.pitch_rad:
            raise ValueError("camera pitch requires a 3D world")
        hits = []
        half_fov = self.fov_rad/2
        for obj in objects:
            displacement = offset(agent, obj)
            range_m = math.hypot(*displacement)
            if not 0 < range_m <= self.range_m:
                continue
            elevation = None
            if spatial:
                local = tuple(dot(displacement, axis) for axis in body_axes)
                if not in_cone(local, camera_axes[0], self.fov_rad):
                    continue
                angle, elevation = angles(local)
            else:
                dx, dy = displacement
                angle = math.atan2(dy, dx) - agent.heading
                if abs(_wrap(angle-self.yaw_rad)) > half_fov + 1e-12:
                    continue
            if self.detection_curve:
                probability = self.detection_curve(range_m)
            else:
                probability = self.probability
            probability = scan_probability(probability, self.calibration_dt_s, dt)
            if hasattr(rng, 'for_object'):
                draw = rng.for_object(obj.id)
            else:
                draw = rng
            if draw.random() >= probability:
                continue
            if self.noise_rad:
                noise = draw.gauss(0, self.noise_rad)
            else:
                noise = 0.0
            angle = _wrap(angle+noise)
            if spatial and self.noise_rad:
                angle, elevation = angles(direction(angle, elevation + draw.gauss(0, self.noise_rad)))
            hits.append(BearingHit(Bearing(angle, time_s, elevation), obj.id))
        hits.extend(self._clutter_hits(time_s, dt, clutter_rng, camera_axes))
        # shuffle separately to keep clutter draws independent
        Random(clutter_rng.getrandbits(64)).shuffle(hits)
        return tuple(hits)

    def _clutter_hits(self, time_s, dt, rng, camera_axes):
        if not self.false_alarm_rate_hz:
            return
        exposure = self.false_alarm_rate_hz * dt
        if not math.isfinite(exposure):
            raise ValueError("nonfinite camera exposure")

        half_fov = self.fov_rad/2
        # unit rate arrivals give a poisson count
        arrival = rng.expovariate(1.0)
        while arrival < exposure:
            if camera_axes is None:
                angle = _wrap(self.yaw_rad + rng.uniform(-half_fov, half_fov))
                elevation = None
            else:
                # uniform cosine samples solid angle uniformly
                forward = rng.uniform(math.cos(half_fov), 1.0)
                rotation = rng.uniform(0.0, math.tau)
                radius = math.sqrt(1.0-forward**2)
                ray = (forward, radius*math.cos(rotation), radius*math.sin(rotation))
                angle, elevation = angles(rotate(ray, camera_axes))
            yield BearingHit(Bearing(angle, time_s, elevation), None)
            arrival += rng.expovariate(1.0)

    def to_dict(self):
        data = {"kind": "bearing_camera", "range_m": self.range_m, "fov_rad": self.fov_rad,
                "yaw_rad": self.yaw_rad, "probability": self.probability, "noise_rad": self.noise_rad,
                "false_alarm_rate_hz": self.false_alarm_rate_hz}
        if self.detection_curve is not None:
            data["detection_curve"] = self.detection_curve.to_dict()
        if self.calibration_dt_s is not None:
            data["calibration_dt_s"] = self.calibration_dt_s
        if self.pitch_rad:
            data["pitch_rad"] = self.pitch_rad
        return data


def triangulate(a: AgentState, first: Bearing, b: AgentState, second: Bearing, *,
                min_crossing_rad: float = 1e-6) -> tuple[float, float] | tuple[float, float, float] | None:
    """Intersect simultaneous 2D bearings or find the midpoint of closest 3D approach.

    Return None for nearly parallel rays or a solution behind either observer.
    """
    _number(min_crossing_rad, "minimum crossing angle", low=0, high=math.pi/2)
    if first.time_s != second.time_s:
        raise ValueError("bearings must share a scan time")
    if a.id == b.id:
        raise ValueError("two distinct observers are required")
    spatial = a.z is not None
    dimensions = (
        b.z is not None,
        first.elevation_rad is not None,
        second.elevation_rad is not None,
    )
    if any(spatial != present for present in dimensions):
        raise ValueError("observer poses and bearings must have matching dimensions")
    if spatial:
        return _triangulate_spatial(a, first, b, second, min_crossing_rad)
    return _triangulate_planar(a, first, b, second, min_crossing_rad)


def _triangulate_planar(a, first, b, second, min_crossing_rad):
    alpha, beta = a.heading + first.angle_rad, b.heading + second.angle_rad
    ax, ay = math.cos(alpha), math.sin(alpha)
    bx, by = math.cos(beta), math.sin(beta)
    determinant = ax*by-ay*bx
    if abs(determinant) <= 1e-14 or abs(determinant) < math.sin(min_crossing_rad)-1e-14:
        return None
    dx, dy = b.x-a.x, b.y-a.y
    forward_a = (dx*by-dy*bx)/determinant
    forward_b = (dx*ay-dy*ax)/determinant
    if forward_a <= 0 or forward_b <= 0:
        return None
    return a.x + forward_a*ax, a.y + forward_a*ay


def _triangulate_spatial(a, first, b, second, minimum):
    first_ray = rotate(direction(first.angle_rad, first.elevation_rad), frame(a.heading, a.pitch))
    second_ray = rotate(direction(second.angle_rad, second.elevation_rad), frame(b.heading, b.pitch))
    ux, uy, uz = first_ray
    vx, vy, vz = second_ray
    cross = (uy*vz-uz*vy, uz*vx-ux*vz, ux*vy-uy*vx)
    crossing_sine = math.hypot(*cross)
    if crossing_sine <= 1e-14 or crossing_sine < math.sin(minimum)-1e-14:
        return None
    baseline = offset(a, b)
    alignment = dot(first_ray, second_ray)
    projection_a = dot(baseline, first_ray)
    projection_b = dot(baseline, second_ray)
    denominator = crossing_sine**2
    # closest approach is perpendicular to both rays
    distance_a = (projection_a - alignment*projection_b)/denominator
    distance_b = (alignment*projection_a - projection_b)/denominator
    if distance_a <= 0 or distance_b <= 0:
        return None
    midpoint = []
    origin = (a.x, a.y, a.z)
    for coordinate, gap, u, v in zip(origin, baseline, first_ray, second_ray):
        offset_to_midpoint = (gap + distance_a * u + distance_b * v) / 2
        midpoint.append(coordinate + offset_to_midpoint)
    return tuple(midpoint)
