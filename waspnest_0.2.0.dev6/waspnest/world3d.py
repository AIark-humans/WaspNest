"""Volumetric worlds for the shared WaspNest simulation engine."""
from dataclasses import asdict, dataclass, field
from typing import ClassVar, Literal

from ._geometry import interpolate, open_box_interval
from .models import TerrainGrid, World, _number


@dataclass(frozen=True, slots=True)
class BoxObstacle:
    """An axis-aligned solid with a traversable boundary."""
    min_x: float
    min_y: float
    min_z: float
    max_x: float
    max_y: float
    max_z: float

    def __post_init__(self):
        for low, high in self._bounds():
            _number(low, "box coordinate")
            _number(high, "box coordinate")
            if low >= high:
                raise ValueError("box dimensions must be positive")

    def _bounds(self):
        return ((self.min_x, self.max_x), (self.min_y, self.max_y), (self.min_z, self.max_z))

    def contains(self, x, y, z):
        return (self.min_x < x < self.max_x and self.min_y < y < self.max_y
                and self.min_z < z < self.max_z)

    def _intersection(self, start, end):
        delta = tuple(y-x for x, y in zip(start, end, strict=True))
        return open_box_interval(start, delta, self._bounds())


@dataclass(frozen=True, slots=True)
class World3D:
    """A bounded volume with absolute elevations in metres and optional box obstacles and terrain."""
    dimension: ClassVar[Literal[3]] = 3
    width: float
    height: float
    depth: float
    obstacles: tuple[BoxObstacle, ...] = ()
    terrain: TerrainGrid | None = None
    min_z: float = 0.0
    _footprint: World = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        footprint = World(self.width, self.height, terrain=self.terrain)
        _number(self.min_z, "world minimum elevation")
        _number(self.depth, "world depth", low=0)
        _number(self.max_z, "world maximum elevation")
        if self.max_z <= self.min_z:
            raise ValueError("world depth must be positive and representable")
        obstacles = tuple(self.obstacles)
        world_bounds = ((0, self.width), (0, self.height), (self.min_z, self.max_z))
        for box in obstacles:
            if not isinstance(box, BoxObstacle):
                raise TypeError("3D obstacles must be BoxObstacle instances")
            for bounds, outer_bounds in zip(box._bounds(), world_bounds):
                low, high = bounds
                outer_low, outer_high = outer_bounds
                if low < outer_low or high > outer_high:
                    raise ValueError("obstacles must be within world bounds")
        object.__setattr__(self, "obstacles", obstacles)
        object.__setattr__(self, "_footprint", footprint)

    @property
    def max_z(self):
        return self.min_z + self.depth

    def clip(self, x, y, z):
        clipped_x, clipped_y = self._footprint.clip(x, y)
        clipped_z = max(self.min_z, min(self.max_z, z))
        return clipped_x, clipped_y, clipped_z

    def elevation_at(self, x, y):
        """Return terrain elevation, or the minimum world elevation in a flat world."""
        if self.terrain is None:
            return self.min_z
        return self._footprint.elevation_at(x, y)

    def _above_ground(self, x, y, z):
        return z - self.elevation_at(x, y) >= -1e-9

    def contains(self, x, y, z):
        return (self._footprint.contains(x, y) and self.min_z <= z <= self.max_z
                and self._above_ground(x, y, z)
                and not any(box.contains(x, y, z) for box in self.obstacles))

    def _terrain_obstruction(self, start, end):
        if self.terrain is None:
            return None
        start_x, start_y, start_z = start
        end_x, end_y, end_z = end
        start_column, start_row = self._footprint._terrain_indices(start_x, start_y)
        end_column, end_row = self._footprint._terrain_indices(end_x, end_y)
        return self.terrain._obstruction(start_column, start_row, start_z, end_column, end_row, end_z)

    def resolve_move(self, x, y, z, target_x, target_y, target_z):
        """Clip the endpoint to the volume, then stop at the first box or terrain entry."""
        start = (x, y, z)
        target = self.clip(target_x, target_y, target_z)
        if start == target:
            return target

        stop_fraction = 1.0
        endpoint = target
        for box in self.obstacles:
            intersection = box._intersection(start, target)
            if intersection is None:
                continue
            entry_fraction, _, entry_point = intersection
            if entry_fraction < stop_fraction:
                stop_fraction = entry_fraction
                endpoint = entry_point

        bracket = self._terrain_obstruction(start, target)
        if bracket is None or bracket[0] >= stop_fraction:
            return endpoint

        clear_fraction, blocked_fraction = bracket
        for _ in range(52):
            middle = (clear_fraction + blocked_fraction)/2
            point = interpolate(start, target, middle)
            if self._above_ground(*point):
                clear_fraction = middle
            else:
                blocked_fraction = middle
        if clear_fraction < stop_fraction:
            return interpolate(start, target, clear_fraction)
        return endpoint

    def line_of_sight(self, start, end):
        """Return whether the open segment between absolute 3D points is clear."""
        if self._terrain_obstruction(start, end) is not None:
            return False
        for box in self.obstacles:
            if box._intersection(start, end) is not None:
                return False
        return True

    def to_dict(self):
        data = {**self._footprint.to_dict(), "dimension": 3, "depth": self.depth,
                "min_z": self.min_z}
        if self.obstacles:
            data["obstacles"] = [asdict(box) for box in self.obstacles]
        return data

    @classmethod
    def from_dict(cls, data):
        attrs = dict(data)
        if attrs.pop("dimension", 3) != 3:
            raise ValueError("expected a 3D world configuration")
        terrain = attrs.pop("terrain", None)
        boxes = tuple(BoxObstacle(**item) for item in attrs.pop("obstacles", ()))
        return cls(**attrs, obstacles=boxes, terrain=TerrainGrid(**terrain) if terrain is not None else None)
