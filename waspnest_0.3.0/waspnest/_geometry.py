"""Coordinate and direction operations shared by the engine and built-in models."""
import math


def coordinates(point):
    z = getattr(point, "z", None)
    return (point.x, point.y) if z is None else (point.x, point.y, z)


def offset(start, end):
    x, y = end.x - start.x, end.y - start.y
    z0, z1 = getattr(start, "z", None), getattr(end, "z", None)
    if z0 is None and z1 is None:
        return x, y
    if z0 is None or z1 is None:
        raise ValueError("cannot mix planar and 3D coordinates")
    return x, y, z1 - z0


def distance(a, b):
    return math.hypot(*offset(a, b))


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def interpolate(start, end, fraction):
    return tuple(x + fraction*(y-x) for x, y in zip(start, end, strict=True))


def open_box_interval(start, delta, bounds):
    """Find the segment fractions inside an open rectangle or box and its entry point."""
    intervals = []
    for value, change, (low, high) in zip(start, delta, bounds, strict=True):
        if change == 0:
            if not low < value < high:
                return None
            intervals.append((-math.inf, math.inf, value))
        else:
            near, far = (low, high) if change > 0 else (high, low)
            intervals.append(((near-value)/change, (far-value)/change, near))
    entries, exits, faces = zip(*intervals)
    entry = max(0.0, *entries)
    exit_ = min(1.0, *exits)
    if entry >= exit_:
        return None
    # Snap to the face so the next move starts outside the open interior.
    point = tuple(face if entry == axis_entry else value + entry*change
                  for face, axis_entry, value, change in zip(faces, entries, start, delta))
    return entry, exit_, point


def wrap(angle):
    return (angle + math.pi) % math.tau - math.pi


def direction(heading, pitch):
    horizontal = 0.0 if abs(pitch) == math.pi/2 else math.cos(pitch)
    return horizontal*math.cos(heading), horizontal*math.sin(heading), math.sin(pitch)


def frame(heading, pitch):
    """Forward, left and up unit vectors for a yaw/pitch pose."""
    forward = direction(heading, pitch)
    sin_h, cos_h = math.sin(heading), math.cos(heading)
    left = -sin_h, cos_h, 0.0
    up = -cos_h*forward[2], -sin_h*forward[2], math.hypot(*forward[:2])
    return forward, left, up


def rotate(vector, axes):
    """Express a vector given in a local frame in that frame's parent coordinates."""
    return tuple(dot(vector, axis) for axis in zip(*axes, strict=True))


def angles(vector):
    x, y, z = vector
    return wrap(math.atan2(y, x)), math.atan2(z, math.hypot(x, y))


def in_cone(vector, forward, opening):
    """Inclusive conical field of view with a full opening angle in (0, 2*pi]."""
    length = math.hypot(*vector)
    if not length or opening == math.tau:
        return True
    chord = math.hypot(*(value/length - axis for value, axis in zip(vector, forward)))
    return chord <= 2*math.sin(opening/4) + 1e-12
