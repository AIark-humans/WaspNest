"""Pairwise, world-level agent interactions (separate from agent policies)."""
from dataclasses import dataclass, field
import math
from random import Random
from typing import TYPE_CHECKING, Callable

from ._geometry import coordinates
from ._util import is_real

if TYPE_CHECKING:
    from .models import AgentState


def _finite(value, name):
    if not is_real(value) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _radius(value):
    if value is not None and _finite(value, "interaction radius") < 0:
        raise ValueError("interaction radius must be nonnegative")


@dataclass(frozen=True, slots=True)
class InteractionContext:
    """True tick-end geometry, with an independent seeded RNG for this law/pair."""
    step: int
    time_s: float
    dt: float
    distance_m: float
    closest_distance_m: float
    rng: Random = field(repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class InteractionAgent:
    """Read-only pose plus commands valid during the interaction phase.

    ``delete()`` queues removal at tick end; ``displace(dx, dy[, dz])``
    contributes metres to the simultaneous position change. ``push`` accepts
    an equivalent velocity in m/s (not a Newtonian force or stored momentum).
    """
    state: "AgentState"
    previous_state: "AgentState"
    _effects: object = field(repr=False, compare=False)
    _dt: float = field(repr=False, compare=False)

    @property
    def id(self):
        return self.state.id

    @property
    def x(self):
        return self.state.x

    @property
    def y(self):
        return self.state.y

    @property
    def z(self):
        return self.state.z

    @property
    def position(self):
        return coordinates(self.state)

    def delete(self):
        self._effects.delete(self.id)

    def displace(self, *delta_m):
        self._effects.displace(self.id, delta_m)

    def push(self, *velocity_mps):
        self.displace(*(_finite(value, "interaction velocity") * self._dt for value in velocity_mps))


@dataclass(frozen=True, slots=True)
class InteractionLaw:
    """Wrap a callback ``law(first, second, context)`` for unordered agent pairs.

    ``radius_m=None`` checks every pair. By default eligibility uses resolved
    endpoint distance; ``swept=True`` uses closest approach along the paths.
    Custom callbacks require an explicit loader when reconstructing scenarios.
    """
    callback: Callable[[InteractionAgent, InteractionAgent, InteractionContext], None]
    radius_m: float | None = None
    name: str = "custom"
    swept: bool = False

    def __post_init__(self):
        if not callable(self.callback):
            raise TypeError("interaction callback must be callable")
        _radius(self.radius_m)
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("interaction name must be nonempty")
        if type(self.swept) is not bool:
            raise ValueError("swept must be boolean")

    def apply(self, first, second, context):
        self.callback(first, second, context)

    def to_dict(self):
        return {"kind": "custom", "name": self.name, "radius_m": self.radius_m, "swept": self.swept}


@dataclass(frozen=True, slots=True)
class NeighborhoodContext:
    step: int
    time_s: float
    dt: float
    rng: Random = field(repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class NeighborhoodInteraction:
    """Apply a callback to each agent and its true, radius-limited neighbors.

    Neighbors exclude the focal agent. All callbacks observe the same poses
    before queued displacements and deletions are applied.
    """
    callback: Callable[[InteractionAgent, tuple[InteractionAgent, ...], NeighborhoodContext], None]
    radius_m: float
    name: str = "neighborhood"

    def __post_init__(self):
        if not callable(self.callback):
            raise TypeError("neighborhood callback must be callable")
        if self.radius_m is None:
            raise ValueError("neighborhood radius is required")
        _radius(self.radius_m)
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("interaction name must be nonempty")

    def to_dict(self):
        return {"kind": "neighborhood", "name": self.name, "radius_m": self.radius_m}


@dataclass(frozen=True, slots=True)
class RadialInteraction:
    """Equal-and-opposite radial displacement rate, fading linearly to zero.

    Positive ``strength_mps`` attracts; negative repels. This is an overdamped
    kinematic interaction, not an inertial force integrator.
    """
    radius_m: float
    strength_mps: float

    def __post_init__(self):
        if _finite(self.radius_m, "interaction radius") <= 0:
            raise ValueError("radial interaction radius must be positive")
        _finite(self.strength_mps, "interaction strength")

    @property
    def swept(self):
        return False

    def apply(self, first, second, context):
        gap = context.distance_m
        if gap >= self.radius_m:
            return
        if gap == 0:
            if self.strength_mps >= 0:
                return
            # Deterministic axis for colocated repelling particles.
            axis = (1.0,) + (0.0,) * (len(first.position)-1)
        else:
            axis = tuple((b-a)/gap for a, b in zip(first.position, second.position, strict=True))
        rate = self.strength_mps * (1.0-gap/self.radius_m)
        # Avoid two attracting agents crossing through one another.
        if rate > 0:
            rate = min(rate, gap/(2*context.dt))
        velocity = tuple(rate*v for v in axis)
        first.push(*velocity)
        second.push(*(-v for v in velocity))

    def to_dict(self):
        return {"kind": "radial", "radius_m": self.radius_m, "strength_mps": self.strength_mps}


class _Effects:
    def __init__(self, dimension):
        self.dimension = dimension
        self.deleted = set()
        self.offsets = {}
        self.active = True

    def _check(self):
        if not self.active:
            raise RuntimeError("interaction agent handles expire after the interaction phase")

    def delete(self, agent_id):
        self._check()
        self.deleted.add(agent_id)

    def displace(self, agent_id, delta):
        self._check()
        if len(delta) != self.dimension:
            raise ValueError(f"displacement must have {self.dimension} components")
        vector = tuple(_finite(value, "interaction displacement") for value in delta)
        self.offsets.setdefault(agent_id, []).append(vector)
