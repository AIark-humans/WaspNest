"""Public, immutable inputs and outputs. Units are metres, seconds and radians."""
from dataclasses import asdict, dataclass, field, fields
from collections.abc import Callable, Iterable
import math
from random import Random
from typing import ClassVar, Literal, Protocol

from ._geometry import coordinates, distance, dot, interpolate, offset, open_box_interval
from ._util import is_int, is_real
from .calibration import DetectionCurve, scan_probability
from .network import Network, Topology, _topology_from_dict


def _number(value, name, *, low=None, high=None):
    if not is_real(value) or not math.isfinite(value):
        raise ValueError(f"invalid {name}: {value!r}")
    if (low is not None and value < low) or (high is not None and value > high):
        raise ValueError(f"invalid {name}: {value!r}")


def _id(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("IDs must be nonempty strings")


@dataclass(frozen=True, slots=True)
class RectangleObstacle:
    """A planar barrier with a passable perimeter. Its optional absolute top limits sight blockage."""
    min_x: float
    min_y: float
    max_x: float
    max_y: float
    top_elevation_m: float | None = None

    def __post_init__(self):
        for value in (self.min_x, self.min_y, self.max_x, self.max_y):
            _number(value, "obstacle coordinate")
        if self.min_x >= self.max_x or self.min_y >= self.max_y:
            raise ValueError("obstacle width and height must be positive")
        if self.top_elevation_m is not None:
            _number(self.top_elevation_m, "obstacle top elevation")

    def contains(self, x: float, y: float) -> bool:
        """Return whether the point is strictly inside the obstacle."""
        return self.min_x < x < self.max_x and self.min_y < y < self.max_y

    def _intersection(self, x, y, dx, dy):
        bounds = ((self.min_x, self.max_x), (self.min_y, self.max_y))
        hit = open_box_interval((x, y), (dx, dy), bounds)
        if hit is None:
            return None
        entry, exit_, point = hit
        return entry, exit_, *point


@dataclass(frozen=True, slots=True)
class TerrainGrid:
    """Bilinear terrain elevations in metres. Rows span y and columns span x."""
    elevations_m: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        rows = tuple(tuple(row) for row in self.elevations_m)
        if len(rows) < 2 or len(rows[0]) < 2 or any(len(row) != len(rows[0]) for row in rows):
            raise ValueError("terrain must be a rectangular grid of at least 2 by 2 elevations")
        for row in rows:
            for value in row:
                _number(value, "terrain elevation")
        object.__setattr__(self, "elevations_m", rows)

    def _elevation(self, column, row):
        rows = self.elevations_m
        left = min(int(column), len(rows[0])-2)
        bottom = min(int(row), len(rows)-2)
        across, up = column-left, row-bottom
        lower = (1-across)*rows[bottom][left] + across*rows[bottom][left+1]
        upper = (1-across)*rows[bottom+1][left] + across*rows[bottom+1][left+1]
        return (1-up)*lower + up*upper

    def _obstruction(self, start_column, start_row, start_z, end_column, end_row, end_z):
        """Bracket the first point where the ray penetrates the terrain."""
        column_step = end_column-start_column
        row_step = end_row-start_row
        cell_boundaries = {0.0, 1.0}
        for start, end, delta in ((start_column, end_column, column_step), (start_row, end_row, row_step)):
            if delta:
                low, high = sorted((start, end))
                cell_boundaries.update((index-start)/delta
                                       for index in range(math.floor(low)+1, math.ceil(high)))

        def clearance(fraction):
            ray_z = (1-fraction)*start_z + fraction*end_z
            column = start_column + fraction*column_step
            row = start_row + fraction*row_step
            return ray_z - self._elevation(column, row)

        fractions = sorted(cell_boundaries)
        start_clearance = clearance(0.0)
        for entry, exit_ in zip(fractions, fractions[1:]):
            end_clearance = clearance(exit_)
            if start_clearance < -1e-9:
                return entry, entry
            middle_clearance = clearance((entry+exit_)/2)
            # clearance within each bilinear terrain cell is quadratic
            quadratic = 2*(start_clearance+end_clearance-2*middle_clearance)
            linear = end_clearance-start_clearance-quadratic
            if quadratic > 0:
                minimum = -linear/(2*quadratic)
                if 0 < minimum < 1:
                    minimum_clearance = start_clearance + minimum * (linear + minimum * quadratic)
                    if minimum_clearance < -1e-9:
                        minimum_fraction = entry + minimum * (exit_ - entry)
                        return entry, minimum_fraction
            if end_clearance < -1e-9:
                return entry, exit_
            start_clearance = end_clearance
        return None

    def _occludes(self, *ray):
        return self._obstruction(*ray) is not None


class WorldModel(Protocol):
    """Planar world protocol. Optional sight lines use x, y, and height above ground."""

    def contains(self, x: float, y: float) -> bool:
        """Return whether a finite position in metres is allowed."""
        ...

    def resolve_move(self, x: float, y: float, target_x: float, target_y: float) -> tuple[float, float]:
        """Resolve a move from an allowed start to a finite, allowed endpoint in metres."""
        ...

    def to_dict(self) -> dict:
        """Return a fresh JSON-ready configuration for experiment manifests."""
        ...


class WorldModel3D(Protocol):
    """World protocol for absolute coordinates in metres with dimension set to 3.

    An optional line_of_sight hook receives two (x, y, z) points.
    """
    @property
    def dimension(self) -> Literal[3]: ...

    def contains(self, x: float, y: float, z: float) -> bool: ...

    def resolve_move(self, x: float, y: float, z: float, target_x: float, target_y: float,
                     target_z: float) -> tuple[float, float, float]:
        """Return an allowed endpoint from an allowed start and a proposed target."""
        ...

    def to_dict(self) -> dict: ...


@dataclass(frozen=True, slots=True)
class World:
    """A closed planar rectangle with motion obstacles and optional terrain for visibility."""
    dimension: ClassVar[Literal[2]] = 2
    width: float
    height: float
    obstacles: tuple[RectangleObstacle, ...] = ()
    terrain: TerrainGrid | None = None

    def __post_init__(self):
        for value in (self.width, self.height):
            _number(value, "world size", low=0)
            if not value:
                raise ValueError("world dimensions must be positive")
        obstacles = tuple(self.obstacles)
        for obstacle in obstacles:
            if not isinstance(obstacle, RectangleObstacle):
                raise TypeError("obstacles must be RectangleObstacle instances")
            if (not 0 <= obstacle.min_x < obstacle.max_x <= self.width
                    or not 0 <= obstacle.min_y < obstacle.max_y <= self.height):
                raise ValueError("obstacles must be within world bounds")
        object.__setattr__(self, "obstacles", obstacles)
        if self.terrain is not None and not isinstance(self.terrain, TerrainGrid):
            raise TypeError("terrain must be a TerrainGrid instance or None")

    def clip(self, x, y):
        """Clamp a point to the outer rectangle."""
        return max(0.0, min(self.width, x)), max(0.0, min(self.height, y))

    def contains(self, x: float, y: float) -> bool:
        """Return whether the point is within the world and outside obstacle interiors."""
        return (0 <= x <= self.width and 0 <= y <= self.height
                and not any(obstacle.contains(x, y) for obstacle in self.obstacles))

    def resolve_move(self, x: float, y: float, target_x: float, target_y: float) -> tuple[float, float]:
        """Clip the proposed endpoint to the outer rectangle, then stop at the first
        obstacle boundary that the resulting segment would cross into.
        """
        target_x, target_y = self.clip(target_x, target_y)
        if not self.obstacles:
            return target_x, target_y
        dx, dy = target_x - x, target_y - y
        if dx == dy == 0:
            return target_x, target_y
        stop_fraction = 1.0
        endpoint = (target_x, target_y)
        for obstacle in self.obstacles:
            hit = obstacle._intersection(x, y, dx, dy)
            if hit is None:
                continue
            entry, _, hit_x, hit_y = hit
            if entry < stop_fraction:
                stop_fraction = entry
                endpoint = (hit_x, hit_y)
        return endpoint

    def _terrain_indices(self, x, y):
        """Map world coordinates to fractional indices in the configured grid."""
        rows = self.terrain.elevations_m
        x, y = self.clip(x, y)
        return x/self.width*(len(rows[0])-1), y/self.height*(len(rows)-1)

    def elevation_at(self, x: float, y: float) -> float:
        """Return ground elevation in metres, using zero without terrain and the
        nearest world edge for finite coordinates outside the rectangle.
        """
        if self.terrain is None:
            return 0.0
        return self.terrain._elevation(*self._terrain_indices(x, y))

    def line_of_sight(self, start: tuple[float, float, float],
                      end: tuple[float, float, float]) -> bool:
        """Check a straight sight line between in-bounds (x, y, height above ground)
        triples in metres. Touching terrain within 1e-9 m or grazing an obstacle's
        outer edge or top leaves the ray clear.
        """
        start_x, start_y, start_z = start
        end_x, end_y, end_z = end
        if self.terrain is not None:
            start_indices = self._terrain_indices(start_x, start_y)
            end_indices = self._terrain_indices(end_x, end_y)
            start_z += self.terrain._elevation(*start_indices)
            end_z += self.terrain._elevation(*end_indices)
            if self.terrain._occludes(*start_indices, start_z, *end_indices, end_z):
                return False
        dx, dy = end_x-start_x, end_y-start_y
        for obstacle in self.obstacles:
            hit = obstacle._intersection(start_x, start_y, dx, dy)
            if hit is None:
                continue
            top = obstacle.top_elevation_m
            if top is None:
                return False
            entry, exit_, _, _ = hit
            if start_z <= end_z:
                lowest_fraction = entry
            else:
                lowest_fraction = exit_
            lowest_elevation = (1-lowest_fraction)*start_z + lowest_fraction*end_z
            if lowest_elevation < top:
                return False
        return True

    def to_dict(self) -> dict:
        """Return dimensions and any obstacle and terrain specifications."""
        data = {"width": self.width, "height": self.height}
        if self.obstacles:
            data["obstacles"] = [asdict(obstacle) for obstacle in self.obstacles]
        if self.terrain is not None:
            data["terrain"] = {"elevations_m": [list(row) for row in self.terrain.elevations_m]}
        return data

    @classmethod
    def from_dict(cls, data):
        """Load serialized configuration. Supply loaders for custom world or neighbor topology implementations."""
        attrs = dict(data)
        if attrs.pop("dimension", 2) != 2:
            raise ValueError("expected a planar world configuration")
        obstacles = tuple(RectangleObstacle(**item) for item in attrs.pop("obstacles", ()))
        terrain = attrs.pop("terrain", None)
        return cls(**attrs, obstacles=obstacles, terrain=TerrainGrid(**terrain) if terrain is not None else None)


@dataclass(frozen=True, slots=True)
class AgentState:
    """An agent pose with heading counterclockwise from +x.

    In 2D, height_agl_m sets sight height above terrain. In 3D, z is absolute
    elevation and pitch is the angle above horizontal.
    """
    id: str
    x: float
    y: float
    heading: float = 0.0
    height_agl_m: float = 0.0
    z: float | None = None
    pitch: float = 0.0

    def __post_init__(self):
        _id(self.id)
        for value in (self.x, self.y, self.heading):
            _number(value, "agent coordinate or heading")
        _number(self.height_agl_m, "agent height above ground", low=0)
        if self.z is not None:
            _number(self.z, "agent z")
        _number(self.pitch, "agent pitch", low=-math.pi/2, high=math.pi/2)


@dataclass(frozen=True, slots=True)
class RescueObject:
    """A civilian observation subject moving at its commanded velocity within world constraints."""
    id: str
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    height_agl_m: float = 0.0
    z: float | None = None
    vz: float = 0.0

    def __post_init__(self):
        _id(self.id)
        for value in (self.x, self.y, self.vx, self.vy, self.vz):
            _number(value, "object coordinate or velocity")
        _number(self.height_agl_m, "object height above ground", low=0)
        if self.z is not None:
            _number(self.z, "object z")


@dataclass(frozen=True, slots=True)
class Detection:
    """An identified coordinate reading. In 3D, z is the measured absolute elevation."""
    object_id: str
    x: float
    y: float
    time_s: float
    z: float | None = None


@dataclass(frozen=True, slots=True)
class Bearing:
    """Anonymous body-relative azimuth and optional elevation, in radians."""
    angle_rad: float
    time_s: float
    elevation_rad: float | None = None

    def __post_init__(self):
        _number(self.angle_rad, "angle")
        _number(self.time_s, "scan time", low=0)
        if self.elevation_rad is not None:
            _number(self.elevation_rad, "bearing elevation", low=-math.pi/2, high=math.pi/2)


@dataclass(frozen=True, slots=True)
class BearingHit:
    """An evaluator-only bearing association. A missing object ID denotes clutter."""
    measurement: Bearing
    object_id: str | None


class BearingSensor(Protocol):
    """A deep-copyable bearing sensor. Policies receive the bearing without its association."""
    def observe_bearings(self, agent: AgentState, objects: tuple[RescueObject, ...],
                         time_s: float, dt: float, rng: Random,
                         clutter_rng: Random) -> tuple[BearingHit, ...]:
        """Produce a tuple of BearingHit from the true end-of-step agent and object states
        at time_s. dt is active exposure in seconds. rng supplies signal randomness;
        clutter_rng supplies false alarms and shuffling. None association denotes
        clutter. This method is called only on enabled scans.
        """
        ...
    def to_dict(self) -> dict:
        """Return a JSON-serializable configuration dict with a kind discriminator. Custom
        sensor reconstruction is the caller's responsibility.
        """
        ...


class Sensor(Protocol):
    """A deep-copyable coordinate sensor. Implement observe_segment for optional swept scans."""
    def observe(self, agent: AgentState, objects: tuple[RescueObject, ...],
                time_s: float, rng: Random) -> tuple[Detection, ...]:
        """Return a tuple of Detection from true end-of-step agent/object states and the
        scan timestamp, using the supplied per-agent sensor RNG. Observations become
        available at the next policy call.
        """
        ...
    def to_dict(self) -> dict:
        """Return a JSON-serializable configuration dict with a kind discriminator.
        Built-in kinds round trip; custom kinds need reconstruction by the caller.
        """
        ...


@dataclass(frozen=True, slots=True)
class IdealSensor:
    """Report true coordinates within the inclusive radius at the end of a tick."""
    radius_m: float = 10.0

    def __post_init__(self):
        _number(self.radius_m, "sensor radius", low=0)

    def observe(self, agent, objects, time_s, rng):
        detections = []
        for obj in objects:
            if distance(agent, obj) <= self.radius_m:
                detection = Detection(obj.id, obj.x, obj.y, time_s, obj.z)
                detections.append(detection)
        return tuple(detections)

    def to_dict(self):
        return {"kind": "ideal", **asdict(self)}


def _sight_position(entity):
    """Return x/y with absolute z in 3D or sight height above ground in 2D."""
    return (entity.x, entity.y, entity.height_agl_m if entity.z is None else entity.z)


def _sight_point(start, end, fraction):
    return interpolate(_sight_position(start), _sight_position(end), fraction)


@dataclass(frozen=True, slots=True)
class SweptSensor(IdealSensor):
    """Detect along resolved paths. Range entry is exact. If blocked, sample the
    in-range interval and refine the first visible probe.
    """
    visibility_samples: int = 32

    def __post_init__(self):
        IdealSensor.__post_init__(self)
        if not is_int(self.visibility_samples) or self.visibility_samples < 1:
            raise ValueError("visibility_samples must be a positive integer")
        object.__setattr__(self, "visibility_samples", int(self.visibility_samples))

    def observe_segment(self, start, end, before, after, time_s, dt, rng, *, line_of_sight=None):
        """Report the first visible in-range point along each object path.

        before and after must contain the objects in matching order. time_s is
        the start of the interval and dt is its duration, both in seconds.
        """
        hits = []
        for object_start, object_end in zip(before, after, strict=True):
            start_offset = offset(start, object_start)
            end_offset = offset(end, object_end)
            relative_motion = tuple(last-first for first, last in zip(start_offset, end_offset, strict=True))
            range_equation_offset = dot(start_offset, start_offset) - self.radius_m**2
            entry = 0.0
            if range_equation_offset > 0:
                motion_squared = dot(relative_motion, relative_motion)
                approach = -dot(start_offset, relative_motion)
                discriminant = approach**2 - motion_squared*range_equation_offset
                if approach <= 0 or discriminant < 0:
                    continue
                # avoid cancellation when computing the entry root
                entry = range_equation_offset / (approach + math.sqrt(discriminant))
                if entry > 1:
                    continue

            fraction = entry
            if line_of_sight is not None and not line_of_sight(
                    _sight_point(start, end, entry), _sight_point(object_start, object_end, entry)):
                range_exit = self._range_exit(start_offset, relative_motion, range_equation_offset)
                fraction = self._first_visible(start, end, object_start, object_end, entry, range_exit,
                                               line_of_sight)
                if fraction is None:
                    continue
            x, y, height = _sight_point(object_start, object_end, fraction)
            if object_start.z is not None:
                z = height
            else:
                z = None
            hits.append(Detection(object_start.id, x, y, time_s + fraction*dt, z))
        return tuple(hits)

    @staticmethod
    def _range_exit(start_offset, relative_motion, range_equation_offset):
        motion_squared = dot(relative_motion, relative_motion)
        if not motion_squared:
            return 1.0
        approach = -dot(start_offset, relative_motion)
        discriminant = max(0.0, approach**2-motion_squared*range_equation_offset)
        return min(1.0, (approach+math.sqrt(discriminant))/motion_squared)

    def _first_visible(self, start, end, before, after, entry, exit_, line_of_sight):
        if exit_ <= entry:
            return None

        def visible(fraction):
            return line_of_sight(_sight_point(start, end, fraction), _sight_point(before, after, fraction))

        lo = entry
        for i in range(1, self.visibility_samples+1):
            hi = entry + (exit_-entry)*(i/self.visibility_samples)
            if visible(hi):
                for _ in range(24):
                    mid = (lo+hi)/2
                    if visible(mid):
                        hi = mid
                    else:
                        lo = mid
                return hi
            lo = hi
        return None

    def to_dict(self):
        return {"kind": "swept", **asdict(self)}


@dataclass(frozen=True, slots=True)
class DetectionSensor:
    """Report noisy coordinates with a per-object detection probability.

    Set calibration_dt_s to the interval used to measure the probability or curve.
    """
    radius_m: float = 10.0
    probability: float = 0.8
    position_noise_m: float = 0.0
    detection_curve: DetectionCurve | None = None
    calibration_dt_s: float | None = None

    def __post_init__(self):
        _number(self.radius_m, "sensor radius", low=0)
        _number(self.probability, "detection probability", low=0, high=1)
        _number(self.position_noise_m, "position noise", low=0)
        if self.detection_curve is not None and not isinstance(self.detection_curve, DetectionCurve):
            raise TypeError("detection_curve must be a DetectionCurve or None")
        if self.calibration_dt_s is not None:
            _number(self.calibration_dt_s, "calibration interval", low=0)
            if not self.calibration_dt_s:
                raise ValueError("calibration interval must be positive")

    def observe(self, agent, objects, time_s, rng, dt=None):
        detections = []
        for obj in objects:
            range_m = distance(agent, obj)
            if range_m > self.radius_m:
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
            if not draw.random() < probability:
                continue
            x, y, z = obj.x, obj.y, obj.z
            noise = self.position_noise_m
            if noise:
                x += draw.gauss(0, noise)
                y += draw.gauss(0, noise)
                if z is not None:
                    z += draw.gauss(0, noise)
            detections.append(Detection(obj.id, x, y, time_s, z))
        return tuple(detections)

    def to_dict(self):
        data = {"kind": "bernoulli", "radius_m": self.radius_m, "probability": self.probability,
                "position_noise_m": self.position_noise_m}
        if self.detection_curve is not None:
            data["detection_curve"] = self.detection_curve.to_dict()
        if self.calibration_dt_s is not None:
            data["calibration_dt_s"] = self.calibration_dt_s
        return data


@dataclass(frozen=True, slots=True)
class RangeLink:
    """A legacy range-limited link with send-time eligibility and optional delivery delay."""
    radius_m: float
    delay_steps: int = 0
    loss: float = 0.0

    def __post_init__(self):
        _number(self.radius_m, "link radius", low=0)
        _number(self.loss, "packet loss", low=0, high=1)
        if not is_int(self.delay_steps) or self.delay_steps < 0:
            raise ValueError("delay_steps must be a nonnegative integer")
        object.__setattr__(self, "delay_steps", int(self.delay_steps))


def _recipient_ids(value):
    """Normalize a single ID or collection to a deterministic immutable tuple."""
    if value is None:
        return None
    if isinstance(value, str):
        value = (value,)
    try:
        ids = tuple(value)
    except TypeError as exc:
        raise ValueError("recipient_ids must be an ID or an iterable of IDs") from exc
    for agent_id in ids:
        _id(agent_id)
    return tuple(sorted(set(ids)))


@dataclass(frozen=True, slots=True)
class Message:
    """A transmission, with its send tick, effective range and optional targeting.

    recipient_ids is the requested audience (None means all eligible peers),
    not a promise of delivery. request_id is an optional correlation identifier.
    """
    sender: str
    text: str
    sent_step: int
    radius_m: float | None = None
    recipient_ids: tuple[str, ...] | None = None
    request_id: str | None = None

    def __post_init__(self):
        if self.radius_m is not None:
            _number(self.radius_m, "message radius", low=0)
        object.__setattr__(self, "recipient_ids", _recipient_ids(self.recipient_ids))
        if self.request_id is not None:
            _id(self.request_id)

    @property
    def size_bytes(self) -> int:
        """Number of bytes in the UTF-8 payload."""
        return len(self.text.encode("utf-8"))


@dataclass(frozen=True, slots=True)
class NeighborMeasurement:
    """Range and body-frame azimuth/elevation to a peer. Elevation is absent in 2D."""
    id: str
    range_m: float
    bearing_rad: float
    elevation_rad: float | None = None

    def __post_init__(self):
        _id(self.id)
        _number(self.range_m, "neighbor range", low=0)
        _number(self.bearing_rad, "neighbor bearing", low=-math.pi, high=math.pi)
        if self.elevation_rad is not None:
            _number(self.elevation_rad, "neighbor elevation", low=-math.pi / 2, high=math.pi / 2)


@dataclass(frozen=True, slots=True)
class Observation:
    """Policy input at time_s, the start of tick step.

    Scans come from the previous tick. self_state is the pose estimate when
    configured. Neighbors are pre-move states in absolute mode. In relative
    mode only relative_neighbors is populated, expressed in the observer's
    body frame at the sample tick. neighbor_radius_m is the currently
    configured radius; neighbor_sample_step and neighbor_sample_radius_m
    describe the sample (which can be delayed). None as a radius means
    unbounded; a None sample step means no sample is available.
    """
    step: int
    time_s: float
    dt: float
    self_state: AgentState
    detections: tuple[Detection, ...]
    inbox: tuple[Message, ...]
    bearings: tuple[Bearing, ...] = ()
    neighbors: tuple[AgentState, ...] = ()
    relative_neighbors: tuple[NeighborMeasurement, ...] = ()
    neighbor_radius_m: float | None = None  # none means unbounded
    neighbor_sample_step: int | None = None
    neighbor_sample_radius_m: float | None = None


@dataclass(frozen=True, slots=True)
class PositionFix:
    """Estimated coordinates at the measurement time, for evaluator scoring."""
    x: float
    y: float
    time_s: float
    z: float | None = None

    def __post_init__(self):
        _number(self.x, "estimated x")
        _number(self.y, "estimated y")
        _number(self.time_s, "fix time", low=0)
        if self.z is not None:
            _number(self.z, "estimated z")


@dataclass(frozen=True, slots=True)
class Action:
    """Commands for this tick; heading/pitch None preserve the current angle.

    A finite neighbor_radius_m takes effect next tick and persists until
    changed (or reset_neighbor_radius restores the initial profile/scenario
    setting). broadcast_radius_m is a one-send override, and recipient_ids
    selects one or more eligible peers. request_id correlates text messages.
    """
    speed: float = 0.0
    heading: float | None = None
    scan: bool = True
    broadcast: str | None = None
    report: float | None = None
    fix: PositionFix | None = None
    pitch: float | None = None
    neighbor_radius_m: float | None = None  # persists from the next observation
    broadcast_radius_m: float | None = None  # replaces the network default for this send
    recipient_ids: Iterable[str] | str | None = None
    request_id: str | None = None
    reset_neighbor_radius: bool = False

    def __post_init__(self):
        _number(self.speed, "speed", low=0)
        if self.fix is not None and not isinstance(self.fix, PositionFix):
            raise TypeError("fix must be a PositionFix or None")
        if self.report is not None:
            _number(self.report, "reported value")
        if self.heading is not None:
            _number(self.heading, "heading")
        if self.pitch is not None:
            _number(self.pitch, "pitch", low=-math.pi/2, high=math.pi/2)
        if type(self.scan) is not bool:
            raise ValueError("scan must be boolean")
        if self.broadcast is not None and not isinstance(self.broadcast, str):
            raise ValueError("broadcast must be text or None")
        for label in ("neighbor_radius_m", "broadcast_radius_m"):
            value = getattr(self, label)
            if value is not None:
                _number(value, label, low=0)
        if type(self.reset_neighbor_radius) is not bool:
            raise ValueError("reset_neighbor_radius must be boolean")
        if self.reset_neighbor_radius and self.neighbor_radius_m is not None:
            raise ValueError("cannot set and reset neighbor_radius_m in the same action")
        object.__setattr__(self, "recipient_ids", _recipient_ids(self.recipient_ids))
        if self.request_id is not None:
            _id(self.request_id)
        if self.broadcast is None and any(value is not None for value in
                                         (self.broadcast_radius_m, self.recipient_ids, self.request_id)):
            raise ValueError("message metadata requires a broadcast payload")


@dataclass(frozen=True, slots=True)
class PoseNoise:
    """Independent Gaussian errors on the active position and orientation axes."""
    position_std_m: float = 0.0
    heading_std_rad: float = 0.0
    pitch_std_rad: float = 0.0

    def __post_init__(self):
        _number(self.position_std_m, "position standard deviation", low=0)
        _number(self.heading_std_rad, "heading standard deviation", low=0)
        _number(self.pitch_std_rad, "pitch standard deviation", low=0)

    def estimate(self, agent: AgentState, rng: Random) -> AgentState:
        """Draw independent errors on active pose coordinates, preserving the agent ID.
        Wrap yaw when heading noise is enabled and clamp estimated pitch to its domain."""
        x = agent.x + rng.gauss(0, self.position_std_m)
        y = agent.y + rng.gauss(0, self.position_std_m)
        theta = agent.heading + rng.gauss(0, self.heading_std_rad)
        if self.heading_std_rad:
            theta = (theta + math.pi) % math.tau - math.pi
        z, pitch = agent.z, agent.pitch
        if z is not None:
            z += rng.gauss(0, self.position_std_m)
            pitch = max(-math.pi/2, min(math.pi/2, pitch + rng.gauss(0, self.pitch_std_rad)))
        return AgentState(agent.id, x, y, theta, agent.height_agl_m, z, pitch)


@dataclass(frozen=True, slots=True)
class RelativeNoise:
    """Independent Gaussian range and angle errors for relative neighbor measurements.

    Range standard deviation combines the fixed and proportional terms in
    quadrature. The angle deviation applies to azimuth and, in 3D, elevation.
    """
    range_std_m: float = 0.0
    range_std_frac: float = 0.0
    bearing_std_rad: float = 0.0

    def __post_init__(self):
        _number(self.range_std_m, "neighbor range standard deviation", low=0)
        _number(self.range_std_frac, "neighbor fractional range standard deviation", low=0)
        _number(self.bearing_std_rad, "neighbor angle standard deviation", low=0)


@dataclass(frozen=True, slots=True)
class MotionNoise:
    """Execution noise applied after command caps and before world constraints. Random rates are per square-root second."""
    speed_scale: float = 1.0
    speed_noise_per_sqrt_s: float = 0.0
    heading_diffusion_rad_per_sqrt_s: float = 0.0
    position_diffusion_m_per_sqrt_s: float = 0.0
    wind_mps: tuple[float, float] = (0.0, 0.0)
    pitch_diffusion_rad_per_sqrt_s: float = 0.0
    vertical_wind_mps: float = 0.0

    def __post_init__(self):
        _number(self.speed_scale, "speed scale", low=0)
        _number(self.speed_noise_per_sqrt_s, "speed noise", low=0)
        _number(self.heading_diffusion_rad_per_sqrt_s, "heading diffusion", low=0)
        _number(self.pitch_diffusion_rad_per_sqrt_s, "pitch diffusion", low=0)
        _number(self.vertical_wind_mps, "vertical wind")
        _number(self.position_diffusion_m_per_sqrt_s, "position diffusion", low=0)
        wind = tuple(self.wind_mps)
        if len(wind) != 2:
            raise ValueError("wind_mps must have two components")
        for component in wind:
            _number(component, "wind component")
        object.__setattr__(self, "wind_mps", tuple(float(c) for c in wind))

    def to_dict(self):
        return {**asdict(self), "wind_mps": list(self.wind_mps)}


@dataclass(frozen=True, slots=True)
class PoseDrift:
    """Random-walk bias on pose estimates. Rates are per square-root second."""
    position_rw_m_per_sqrt_s: float = 0.0
    heading_rw_rad_per_sqrt_s: float = 0.0
    pitch_rw_rad_per_sqrt_s: float = 0.0

    def __post_init__(self):
        _number(self.position_rw_m_per_sqrt_s, "position drift rate", low=0)
        _number(self.heading_rw_rad_per_sqrt_s, "heading drift rate", low=0)
        _number(self.pitch_rw_rad_per_sqrt_s, "pitch drift rate", low=0)


@dataclass(frozen=True, slots=True)
class AgentProfile:
    """Per-agent overrides. Unset fields inherit the scenario values."""
    id: str
    max_speed: float | None = None
    max_turn_rate: float | None = None
    sensor: Sensor | BearingSensor | None = None
    pose_noise: PoseNoise | None = None
    motion_noise: MotionNoise | None = None
    pose_drift: PoseDrift | None = None
    neighbor_radius_m: float | None = None

    def __post_init__(self):
        _id(self.id)
        for label in ("max_speed", "max_turn_rate", "neighbor_radius_m"):
            value = getattr(self, label)
            if value is not None:
                _number(value, label, low=0)
        if self.pose_noise is not None and not isinstance(self.pose_noise, PoseNoise):
            raise TypeError("pose_noise must be a PoseNoise instance or None")
        if self.motion_noise is not None and not isinstance(self.motion_noise, MotionNoise):
            raise TypeError("motion_noise must be a MotionNoise instance or None")
        if self.pose_drift is not None and not isinstance(self.pose_drift, PoseDrift):
            raise TypeError("pose_drift must be a PoseDrift instance or None")

    def to_dict(self):
        """Return a JSON-ready ID/limits/sensor/pose configuration, with null for inherited
        fields.
        """
        return {
            "id": self.id,
            "max_speed": self.max_speed,
            "max_turn_rate": self.max_turn_rate,
            "pose_noise": asdict(self.pose_noise) if self.pose_noise else None,
            "motion_noise": self.motion_noise.to_dict() if self.motion_noise else None,
            "pose_drift": asdict(self.pose_drift) if self.pose_drift else None,
            "sensor": None if self.sensor is None else self.sensor.to_dict(),
            "neighbor_radius_m": self.neighbor_radius_m,
        }


@dataclass(frozen=True, slots=True)
class Scenario:
    """Trial configuration shared by policies. The world selects 2D or 3D.

    dt and steps set the tick duration and horizon. Neighbor range, noise,
    field of view, and line of sight require a neighbor topology.
    min_separation_m enables best-effort endpoint separation after movement,
    subject to the world's movement constraints.
    Relative neighbor delay buffers the full observation geometry. The first
    neighbor_delay_steps observations carry no samples.
    """
    world: WorldModel | WorldModel3D
    agents: tuple[AgentState, ...]
    objects: tuple[RescueObject, ...] = ()
    sensor: Sensor | BearingSensor = field(default_factory=IdealSensor)
    communication: RangeLink | Network | None = None
    dt: float = 1.0
    steps: int = 60
    max_speed: float = 10.0
    max_turn_rate: float = math.pi
    collision_radius_m: float = 0.0
    stop_on_all_found: bool = True
    profiles: tuple[AgentProfile, ...] = ()
    pose_noise: PoseNoise | None = None
    neighbor_topology: Topology | None = None
    move_before_turn: bool = False
    neighbor_radius_m: float | None = None
    neighbor_noise: PoseNoise | None = None
    neighbor_fov_rad: float | None = None
    neighbor_line_of_sight: bool = False
    motion_noise: MotionNoise | None = None
    pose_drift: PoseDrift | None = None
    min_separation_m: float = 0.0
    neighbor_mode: Literal["absolute", "relative"] = "absolute"
    neighbor_range_noise: RelativeNoise | None = None
    neighbor_dropout: float = 0.0
    neighbor_delay_steps: int = 0

    def __post_init__(self):
        for label, value in (("dt", self.dt), ("max_speed", self.max_speed),
                             ("max_turn_rate", self.max_turn_rate),
                             ("collision radius", self.collision_radius_m),
                             ("minimum separation", self.min_separation_m)):
            _number(value, label, low=0)
        if self.dt == 0 or not is_int(self.steps) or self.steps <= 0:
            raise ValueError("dt and integer steps must be positive")
        if isinstance(self.communication, Network) and self.communication.delay_s is not None:
            self.communication._delivery_offset(self.dt)
        object.__setattr__(self, "steps", int(self.steps))
        if type(self.stop_on_all_found) is not bool:
            raise ValueError("stop_on_all_found must be boolean")
        if type(self.move_before_turn) is not bool:
            raise ValueError("move_before_turn must be boolean")
        if self.neighbor_topology is not None:
            Network(self.neighbor_topology)  # validate the shared topology protocol
        if self.pose_noise is not None and not isinstance(self.pose_noise, PoseNoise):
            raise TypeError("pose_noise must be a PoseNoise instance or None")
        if self.neighbor_radius_m is not None:
            _number(self.neighbor_radius_m, "neighbor radius", low=0)
        if self.neighbor_noise is not None and not isinstance(self.neighbor_noise, PoseNoise):
            raise TypeError("neighbor_noise must be a PoseNoise instance or None")
        if self.neighbor_fov_rad is not None:
            _number(self.neighbor_fov_rad, "neighbor field of view", low=0, high=math.tau)
            if not self.neighbor_fov_rad:
                raise ValueError("neighbor field of view must be positive")
        if type(self.neighbor_line_of_sight) is not bool:
            raise ValueError("neighbor_line_of_sight must be boolean")
        if self.neighbor_mode not in ("absolute", "relative"):
            raise ValueError("neighbor_mode must be 'absolute' or 'relative'")
        if self.neighbor_range_noise is not None and not isinstance(self.neighbor_range_noise, RelativeNoise):
            raise TypeError("neighbor_range_noise must be a RelativeNoise instance or None")
        _number(self.neighbor_dropout, "neighbor dropout", low=0, high=1)
        if not is_int(self.neighbor_delay_steps) or self.neighbor_delay_steps < 0:
            raise ValueError("neighbor_delay_steps must be a nonnegative integer")
        object.__setattr__(self, "neighbor_delay_steps", int(self.neighbor_delay_steps))
        relative = self.neighbor_mode == "relative"
        if relative and self.neighbor_noise is not None:
            raise ValueError("neighbor_noise applies only to absolute neighbor poses")
        if not relative and (self.neighbor_range_noise is not None or self.neighbor_dropout or self.neighbor_delay_steps):
            raise ValueError("neighbor range noise, dropout and delay require relative mode")
        if self.motion_noise is not None and not isinstance(self.motion_noise, MotionNoise):
            raise TypeError("motion_noise must be a MotionNoise instance or None")
        if self.pose_drift is not None and not isinstance(self.pose_drift, PoseDrift):
            raise TypeError("pose_drift must be a PoseDrift instance or None")
        if ((self.neighbor_radius_m is not None or self.neighbor_noise is not None
             or self.neighbor_fov_rad is not None or self.neighbor_line_of_sight or relative)
                and self.neighbor_topology is None):
            raise ValueError("neighbor observation settings require neighbor_topology")
        object.__setattr__(self, "agents", tuple(sorted(self.agents, key=lambda v: v.id)))
        object.__setattr__(self, "objects", tuple(sorted(self.objects, key=lambda v: v.id)))
        if not self.agents:
            raise ValueError("at least one agent is required")
        profiles = tuple(sorted(self.profiles, key=lambda v: v.id))
        ids = {p.id for p in profiles}
        if len(ids) != len(profiles) or ids - {a.id for a in self.agents}:
            raise ValueError("profile IDs must reference distinct agents")
        if self.neighbor_topology is None and any(p.neighbor_radius_m is not None for p in profiles):
            raise ValueError("profile neighbor radius requires neighbor_topology")
        object.__setattr__(self, "profiles", profiles)
        if self.dimension not in (2, 3):
            raise ValueError("world dimension must be 2 or 3")
        spatial = self.dimension == 3
        for group in (self.agents, self.objects):
            if len({x.id for x in group}) != len(group):
                raise ValueError("IDs must be unique within a group")
            if any((entity.z is not None) != spatial for entity in group):
                raise ValueError("all agents and objects need z coordinates in a 3D world only")
            if spatial and any(entity.height_agl_m for entity in group):
                raise ValueError("use absolute z for 3D worlds")
            if any(not self.world.contains(*coordinates(entity)) for entity in group):
                raise ValueError("initial entities must be within world bounds and outside blocked areas")
        if not spatial and (any(a.pitch for a in self.agents) or any(o.vz for o in self.objects)):
            raise ValueError("pitch and vertical velocity require a 3D world")

    @property
    def dimension(self) -> int:
        return getattr(self.world, "dimension", 2)

    def to_dict(self):
        """Serialize all scenario fields including nested world, sensor and network
        configs, profiles and pose models. Returns a fresh dict for manifests; custom
        to_dict implementations must themselves be JSON-ready.
        """
        state = {f.name: getattr(self, f.name) for f in fields(self)}
        if isinstance(self.communication, Network):
            communication = self.communication.to_dict()
            if self.communication.delay_s is not None:
                offset_steps = self.communication._delivery_offset(self.dt)
                communication.update(effective_delay_steps=offset_steps, effective_delay_s=offset_steps * self.dt)
        else:
            if self.communication:
                communication = asdict(self.communication)
            else:
                communication = None
        state["profiles"] = [profile.to_dict() for profile in self.profiles]
        for name in ("pose_noise", "neighbor_noise", "neighbor_range_noise"):
            model = getattr(self, name)
            if model:
                state[name] = asdict(model)
            else:
                state[name] = None

        if self.motion_noise:
            state["motion_noise"] = self.motion_noise.to_dict()
        else:
            state["motion_noise"] = None
        if self.pose_drift:
            state["pose_drift"] = asdict(self.pose_drift)
        else:
            state["pose_drift"] = None

        state["world"] = self.world.to_dict()
        state["agents"] = [asdict(agent) for agent in self.agents]
        state["objects"] = [asdict(obj) for obj in self.objects]
        state["sensor"] = self.sensor.to_dict()
        if self.neighbor_topology is not None:
            state["neighbor_topology"] = self.neighbor_topology.to_dict()
        else:
            state["neighbor_topology"] = None
        state["communication"] = communication
        return state

    @classmethod
    def from_dict(cls, data, *, world_loader: Callable[[dict], WorldModel | WorldModel3D] | None = None,
                  neighbor_topology_loader: Callable[[dict], Topology] | None = None):
        """Load serialized configuration. Supply loaders for custom world or neighbor topology implementations."""
        attrs = dict(data)
        from .sensing import BearingCamera
        sensors = {"ideal": IdealSensor, "bernoulli": DetectionSensor, "swept": SweptSensor,
                   "bearing_camera": BearingCamera}

        def decode_sensor(spec):
            sensor = dict(spec)
            kind = sensor.pop("kind")
            if kind not in sensors:
                raise ValueError(f"unknown sensor: {kind}")
            if kind in ("bernoulli", "bearing_camera") and sensor.get("detection_curve") is not None:
                sensor["detection_curve"] = DetectionCurve(**sensor["detection_curve"])
            return sensors[kind](**sensor)

        noise_models = {"pose_noise": PoseNoise, "motion_noise": MotionNoise, "pose_drift": PoseDrift}
        scenario_noise = {"pose_noise": PoseNoise, "neighbor_noise": PoseNoise,
                          "motion_noise": MotionNoise, "pose_drift": PoseDrift,
                          "neighbor_range_noise": RelativeNoise}
        for key, model_type in scenario_noise.items():
            if attrs.get(key) is not None:
                attrs[key] = model_type(**attrs[key])

        profiles = []
        for item in attrs.pop("profiles", ()):
            params = dict(item)
            for key, model_type in noise_models.items():
                if params.get(key) is not None:
                    params[key] = model_type(**params[key])
            if params.get("sensor") is not None:
                params["sensor"] = decode_sensor(params["sensor"])
            profiles.append(AgentProfile(**params))
        sensor = decode_sensor(attrs.pop("sensor"))
        comm = attrs.pop("communication")
        if comm is not None:
            if 'topology' in comm:
                comm = Network.from_dict(comm)
            else:
                comm = RangeLink(**comm)
        if attrs.get("neighbor_topology") is not None:
            if neighbor_topology_loader is None:
                load_topology = _topology_from_dict
            else:
                load_topology = neighbor_topology_loader
            attrs["neighbor_topology"] = load_topology(dict(attrs["neighbor_topology"]))
        world = dict(attrs.pop("world"))
        if world_loader is None:
            from .world3d import World3D
            dimension = world.get("dimension", 2)
            if dimension not in (2, 3):
                raise ValueError("world dimension must be 2 or 3")
            if dimension == 3:
                world_loader = World3D.from_dict
            else:
                world_loader = World.from_dict
        decoded_world = world_loader(world)
        agents = tuple(AgentState(**agent) for agent in attrs.pop("agents"))
        objects = tuple(RescueObject(**obj) for obj in attrs.pop("objects"))
        return cls(
            decoded_world,
            agents,
            objects,
            sensor=sensor,
            profiles=tuple(profiles),
            communication=comm,
            **attrs,
        )
