"""Fixed-step simulation for trusted policy callbacks."""
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from copy import deepcopy
import hashlib
from functools import partial
from itertools import combinations
import json
import logging
import math
import random

from ._geometry import angles, coordinates, direction, distance, dot, frame, in_cone, offset, wrap
from ._fixes import FixHistory
from ._util import is_int, json_default
from .models import (Action, AgentState, BearingHit, Detection, DetectionSensor, IdealSensor, SweptSensor,
                     Message, NeighborMeasurement, Observation,
                     PositionFix, RangeLink, Scenario, World, _number, _sight_point, _sight_position)
from .network import Complete, Network
from .interactions import InteractionAgent, InteractionContext, NeighborhoodInteraction, NeighborhoodContext, _Effects
from .sensing import BearingCamera
from .world3d import World3D

Policy = Callable[[Observation], Action]
PolicyFactory = Callable[[str, random.Random], Policy]
_logger = logging.getLogger(__name__)


def stream_seed(seed: int, *labels: str) -> int:
    """Derive a reproducible 64-bit seed from ordered labels."""
    key = json.dumps([seed, *labels], ensure_ascii=True, separators=(",", ":"), default=json_default)
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")


class _Keyed:
    """Random draws tied to one simulation event for paired trials."""
    __slots__ = ("_key", "_n")

    def __init__(self, seed, *labels):
        self._key = repr((seed, *labels)).encode()
        self._n = 0

    def random(self):
        digest = hashlib.blake2b(self._key + self._n.to_bytes(4, "big"), digest_size=8).digest()
        self._n += 1
        return (int.from_bytes(digest, "big") >> 11) / 9007199254740992.0

    def gauss(self, mu=0.0, sigma=1.0):
        """Return a Gaussian draw (two uniform draws are always consumed)."""
        u1, u2 = 1.0 - self.random(), self.random()
        return mu + sigma * math.sqrt(-2.0 * math.log(u1)) * math.cos(math.tau * u2)


class _KeyedScan(_Keyed):
    """Built-in sensor stream with independent per-object draws."""
    __slots__ = ("_parts",)

    def __init__(self, seed, agent_id, step):
        super().__init__(seed, "sensor", agent_id, step)
        self._parts = (seed, agent_id, step)

    def for_object(self, object_id):
        return _Keyed(self._parts[0], "sensor", self._parts[1], self._parts[2], object_id)


_KEYED_SENSORS = (DetectionSensor, BearingCamera, IdealSensor, SweptSensor)


class _ScanStream(random.Random):
    """Full random.Random interface for custom sensors, seeded per scan."""
    def __init__(self, seed, agent_id, step):
        super().__init__(stream_seed(seed, "sensor", agent_id, str(step)))
        self._parts = (seed, agent_id, str(step))

    def for_object(self, object_id):
        return random.Random(stream_seed(self._parts[0], "sensor", *self._parts[1:], object_id))


@dataclass(frozen=True, slots=True)
class Snapshot:
    """Evaluator trace at a completed tick. Reports, fixes, and messages come from the
    policy calls at the start of the tick. Poses and scans describe the resolved motion.
    Object rows contain an ID followed by the true 2D or 3D coordinates.
    neighbor_radii records the settings for the next observation. transmissions
    records each outgoing payload, even when no peer is eligible; attempts
    lists eligible sender/recipient pairs. delivered_messages augments the
    legacy delivered triples with the original Message metadata.
    """
    step: int
    time_s: float
    agents: tuple[AgentState, ...]
    detections: tuple[tuple[str, tuple[Detection, ...]], ...] = ()
    scanning: tuple[str, ...] = ()
    collisions: tuple[tuple[str, str], ...] = ()
    object_positions: tuple[tuple[str, float, float] | tuple[str, float, float, float], ...] = ()
    reports: tuple[tuple[str, float], ...] = ()
    attempts: tuple[tuple[str, str], ...] = ()
    delivered: tuple[tuple[str, str, int], ...] = ()
    bearing_hits: tuple[tuple[str, tuple[BearingHit, ...]], ...] = ()
    pose_estimates: tuple[AgentState, ...] = ()
    fixes: tuple[tuple[str, PositionFix], ...] = ()
    neighbor_radii: tuple[tuple[str, float | None], ...] = ()
    transmissions: tuple[Message, ...] = ()
    delivered_messages: tuple[tuple[str, Message], ...] = ()
    deleted_agents: tuple[str, ...] = ()  # IDs removed at this tick boundary
    removed_agent_states: tuple[AgentState, ...] = ()  # last true poses of removed agents
    spawned_agents: tuple[str, ...] = ()  # new IDs introduced at tick start


@dataclass(frozen=True, slots=True)
class Outcome:
    """Mission result for the current tick with an optional early stop reason."""
    success: bool
    stop: str | None = None

    def __post_init__(self):
        if type(self.success) is not bool:
            raise TypeError("success must be a bool")
        if self.stop is not None and (not isinstance(self.stop, str) or not self.stop.strip()):
            raise ValueError("stop must be nonempty text or None")


Mission = Callable[[Snapshot, Snapshot, bool], Outcome]
MissionFactory = Callable[[Scenario], Mission]
Metric = Callable[[Snapshot, Snapshot, bool], float | None]
MetricFactory = Callable[[Scenario], Metric]


def all_found(scenario: Scenario) -> Mission:
    """Succeed once every object in a nonempty scenario has a genuine detection."""
    remaining = {obj.id for obj in scenario.objects}

    def evaluate(previous, current, final):
        for _, hits in current.detections:
            remaining.difference_update(hit.object_id for hit in hits)
        for _, hits in current.bearing_hits:
            remaining.difference_update(hit.object_id for hit in hits if hit.object_id is not None)
        success = bool(scenario.objects) and not remaining
        return Outcome(success, "all_found" if success and scenario.stop_on_all_found else None)

    return evaluate


def all_localized(tol_m: float, *, within_s: float | None = None) -> MissionFactory:
    """Require a fix within tolerance of each object's true position at measurement time.

    Each fix credits its nearest object. Completion is monotone and honors
    stop_on_all_found. The optional deadline uses the tick that records a fix.
    """
    _number(tol_m, "localization tolerance", low=0)
    if within_s is not None:
        _number(within_s, "localization deadline", low=0)
    return partial(_localization_mission, tol_m=float(tol_m),
                   within_s=None if within_s is None else float(within_s))


def _localization_mission(scenario, *, tol_m, within_s):
    history = FixHistory(scenario.dt)
    remaining_object_ids = {obj.id for obj in scenario.objects}
    # Allow one ULP of rounding in the tick-end time (step * dt).
    deadline = math.inf if within_s is None else math.nextafter(within_s, math.inf)

    def evaluate(previous, current, final):
        if remaining_object_ids and current.time_s <= deadline:
            for match in history.matches(previous, current):
                if match is None:
                    continue
                error_m, object_id = match
                if error_m <= tol_m:
                    remaining_object_ids.discard(object_id)
        success = bool(scenario.objects) and not remaining_object_ids
        stop = "all_localized" if success and scenario.stop_on_all_found else None
        return Outcome(success, stop)

    return evaluate


def _closest_approach(first_start, second_start, first_end, second_end):
    """Closest approach along the two resolved paths during one tick."""
    start_offset = offset(second_start, first_start)
    end_offset = offset(second_end, first_end)
    relative_motion = tuple(end - start for start, end in zip(start_offset, end_offset, strict=True))
    motion_squared = dot(relative_motion, relative_motion)
    closest_fraction = 0.0
    if motion_squared:
        closest_fraction = -dot(start_offset, relative_motion) / motion_squared
        closest_fraction = min(1.0, max(0.0, closest_fraction))
    closest_offset = (start + closest_fraction*change for start, change in zip(start_offset, relative_motion))
    return math.hypot(*closest_offset)


def _encounter(first_start, second_start, first_end, second_end, radius):
    return _closest_approach(first_start, second_start, first_end, second_end) <= radius


def _in_neighbor_fov(agent, other, opening):
    if agent.z is not None:
        return in_cone(offset(agent, other), direction(agent.heading, agent.pitch), opening)
    bearing = math.atan2(other.y-agent.y, other.x-agent.x) - agent.heading
    return abs(wrap(bearing)) <= opening/2 + 1e-12


def _relative_neighbor(observer, peer, noise, rng):
    """Express a peer's offset in the observer's body frame, then add noise."""
    vector = offset(observer, peer)
    range_m = math.hypot(*vector)
    if observer.z is None:
        bearing = wrap(math.atan2(vector[1], vector[0]) - observer.heading) if range_m else 0.0
        elevation = None
    else:
        body_vector = tuple(dot(vector, axis) for axis in frame(observer.heading, observer.pitch))
        bearing, elevation = angles(body_vector)
    if noise is not None:
        range_std = math.hypot(noise.range_std_m, noise.range_std_frac * range_m)
        range_m = max(0.0, range_m + rng.gauss(0, range_std))
        bearing = wrap(bearing + rng.gauss(0, noise.bearing_std_rad))
        if elevation is not None:
            elevation += rng.gauss(0, noise.bearing_std_rad)
            elevation = max(-math.pi / 2, min(math.pi / 2, elevation))
    return NeighborMeasurement(peer.id, range_m, bearing, elevation)


def _visible_segment_hits(hits, start, end, before, after, time_s, dt, line_of_sight):
    """Check custom swept readings at their reported times."""
    paths = {previous.id: (previous, current) for previous, current in zip(before, after)}
    for hit in hits:
        if not time_s <= hit.time_s <= time_s+dt:
            continue
        path = paths.get(hit.object_id)
        if path is None:
            continue
        fraction = min(1.0, (hit.time_s-time_s)/dt)
        observer_position = _sight_point(start, end, fraction)
        object_position = _sight_point(*path, fraction)
        if line_of_sight(observer_position, object_position):
            yield hit


class LiveAgent:
    """An external trial-scoped handle. Deletion takes effect before the next tick."""
    def __init__(self, simulation, agent_id):
        self._simulation = simulation
        self._epoch = simulation._epoch
        self._id = agent_id

    @property
    def id(self):
        return self._id

    @property
    def state(self):
        if self._epoch is not self._simulation._epoch:
            raise RuntimeError("agent handle belongs to a previous trial reset")
        for state in self._simulation.agents:
            if state.id == self.id:
                return state
        raise KeyError(self.id)

    def delete(self):
        if self._epoch is not self._simulation._epoch:
            raise RuntimeError("agent handle belongs to a previous trial reset")
        if self.id in self._simulation._inactive_ids:
            return
        self._simulation.delete_agent(self.id)


class Simulation:
    """Run one scenario with a policy per agent.

    factory(agent_id, rng) returns a callable that maps Observation to Action.
    Reset before reusing a finished run.
    """

    def __init__(self, scenario: Scenario, factory: PolicyFactory, seed: int = 0, *,
                 mission: MissionFactory = all_found):
        self.mission = mission
        self.scenario = scenario
        self.factory = factory
        if not is_int(seed):
            raise ValueError("seed must be an integer")
        self.seed = int(seed)
        self.reset()

    def reset(self, seed: int | None = None) -> Snapshot:
        """Rebuild trial state and return the initial snapshot. None retains the seed."""
        if seed is not None:
            if not is_int(seed):
                raise ValueError("seed must be an integer")
            self.seed = int(seed)
        self.agents = self.scenario.agents
        self._epoch = object()
        self._known_ids = {agent.id for agent in self.agents}
        self._pending_spawns = {}
        self._inactive_ids = set()
        self._pending_deletions = set()
        self._interactions = deepcopy(self.scenario.interactions)
        self._objects = self.scenario.objects
        world = self.scenario.world
        self._spatial = self.scenario.dimension == 3
        self.field_overlaps = self.scenario.field_overlaps()
        self.combined_field = self.scenario.superimpose_fields()
        for first, second in self.field_overlaps:
            _logger.warning("Fields %r and %r overlap; applying field superposition.", first, second)
        self._line_of_sight = getattr(world, "line_of_sight", None)
        if type(world) in (World, World3D) and not world.obstacles and world.terrain is None:
            self._line_of_sight = None
        self._configure_agents()
        self._configure_networks()
        self._neighbor_history = (deque(((self.agents, self._neighbor_radii.copy()),))
                                  if self.scenario.neighbor_delay_steps else None)

        self._in_flight = {}
        self._detections = {agent.id: () for agent in self.agents}
        self.step_index = 0
        self.first_detection_s = None
        self.first_success_s = None
        self.first_seen = {}
        self.false_alarm_count = 0
        self.detected = set()
        self.scan_ticks = {agent.id: 0 for agent in self.agents}
        self.contact_count = self.sent_count = self.received_count = 0
        self.sent_bytes = self.received_bytes = self.dropped_bandwidth_count = 0
        self.termination = None
        self.success = False
        self._evaluate = self.mission(self.scenario)
        self.snapshot = Snapshot(0, 0.0, self.agents, object_positions=self._object_positions(),
                                 pose_estimates=self._estimate_poses(advance=False),
                                 neighbor_radii=tuple(self._neighbor_radii.items()))
        return self.snapshot

    def agent(self, agent_id: str) -> LiveAgent:
        """Return a live handle: ``simulation.agent("a").delete()``."""
        if agent_id not in self._known_ids or agent_id in self._inactive_ids:
            raise KeyError(agent_id)
        return LiveAgent(self, agent_id)

    def delete_agent(self, agent_id: str):
        """Queue removal before the next step. Repeated requests are harmless."""
        if agent_id not in self._known_ids:
            raise KeyError(agent_id)
        if agent_id in self._inactive_ids:
            return
        if self.termination is not None:
            raise RuntimeError("trial is finished; reset before deleting an agent")
        self._pending_deletions.add(agent_id)

    def spawn_agent(self, state: AgentState):
        """Queue a new unique agent at the start of the next tick.

        New agents use scenario defaults and the normal policy factory. IDs
        cannot be reused in a trial, including IDs of deleted agents.
        """
        if self.termination is not None:
            raise RuntimeError("trial is finished; reset before spawning an agent")
        if not isinstance(state, AgentState):
            raise TypeError("spawn requires an AgentState")
        if state.id in self._known_ids or state.id in self._pending_spawns:
            raise ValueError(f"agent ID already used: {state.id!r}")
        if ((state.z is not None) != self._spatial or
                (self._spatial and state.height_agl_m) or (not self._spatial and state.pitch)):
            raise ValueError("spawned agent pose must match world dimension")
        if not self.scenario.world.contains(*coordinates(state)):
            raise ValueError("spawn position must be within accessible world bounds")
        self._pending_spawns[state.id] = state

    def _activate_spawns(self):
        if not self._pending_spawns:
            return ()
        new = tuple(self._pending_spawns[key] for key in sorted(self._pending_spawns))
        self._pending_spawns.clear()
        self.agents = tuple(sorted((*self.agents, *new), key=lambda agent: agent.id))
        ids = tuple(agent.id for agent in new)
        self._known_ids.update(ids)
        self._configure_agents(ids)
        for agent_id in ids:
            self._detections[agent_id] = ()
            self.scan_ticks[agent_id] = 0
            if self._neighbors is not None:
                self._neighbor_radii[agent_id] = self.scenario.neighbor_radius_m
                self._initial_neighbor_radii[agent_id] = self.scenario.neighbor_radius_m
        self._estimate_poses(advance=False, agents=new)
        if self._neighbor_history is not None:
            self._neighbor_history[-1] = (self.agents, self._neighbor_radii.copy())
        return ids

    def _remove_agents(self, ids):
        """Remove runtime state while retaining completed event and scan totals."""
        ids = set(ids) - self._inactive_ids
        if not ids:
            return
        self._inactive_ids.update(ids)
        self.agents = tuple(agent for agent in self.agents if agent.id not in ids)
        for mapping in (self._policies, self._sensor_models, self._limits,
                        self._pose_models, self._drift_models, self._motion,
                        self._detections, self._bearing_hits, self._poses,
                        self._neighbor_radii, self._initial_neighbor_radii):
            for agent_id in ids:
                mapping.pop(agent_id, None)
        # This model discards undelivered messages involving removed agents.
        for tick, inboxes in tuple(self._in_flight.items()):
            surviving = {recipient: [msg for msg in messages if msg.sender not in ids]
                         for recipient, messages in inboxes.items() if recipient not in ids}
            self._in_flight[tick] = {key: messages for key, messages in surviving.items() if messages}
            if not self._in_flight[tick]:
                del self._in_flight[tick]
        self._burst_states = {pair: state for pair, state in self._burst_states.items()
                              if not ids.intersection(pair)}
        if self._neighbor_history is not None:
            self._neighbor_history = deque(
                (tuple(agent for agent in states if agent.id not in ids),
                 {key: radius for key, radius in radii.items() if key not in ids})
                for states, radii in self._neighbor_history)

    def _apply_interactions(self, previous_agents, step, resolve_move):
        """Evaluate each unordered pair on the same immutable pose geometry."""
        if not self._interactions or not self.agents:
            return set()
        effects = _Effects(self.scenario.dimension)
        dt = self.scenario.dt
        try:
            pair_laws = [(i, law) for i, law in enumerate(self._interactions) if not isinstance(law, NeighborhoodInteraction)]
            neighborhoods = [(i, law) for i, law in enumerate(self._interactions) if isinstance(law, NeighborhoodInteraction)]
            for i, j in combinations(range(len(self.agents)), 2) if pair_laws else ():
                first, second = self.agents[i], self.agents[j]
                gap = distance(first, second)
                closest = _closest_approach(previous_agents[i], previous_agents[j], first, second)
                for law_index, law in pair_laws:
                    separation = closest if law.swept else gap
                    if law.radius_m is not None and separation > law.radius_m:
                        continue
                    rng = random.Random(stream_seed(self.seed, "interaction", str(step),
                                                    str(law_index), first.id, second.id))
                    context = InteractionContext(step, (step+1)*dt, dt, gap, closest, rng)
                    law.apply(InteractionAgent(first, previous_agents[i], effects, dt),
                              InteractionAgent(second, previous_agents[j], effects, dt), context)
            if neighborhoods:
                handles = tuple(InteractionAgent(agent, previous_agents[i], effects, dt)
                                for i, agent in enumerate(self.agents))
                for law_index, law in neighborhoods:
                    for i, agent in enumerate(self.agents):
                        neighbors = tuple(handles[j] for j, peer in enumerate(self.agents)
                                          if i != j and distance(agent, peer) <= law.radius_m)
                        rng = random.Random(stream_seed(self.seed, "neighborhood", str(step), str(law_index), agent.id))
                        law.callback(handles[i], neighbors, NeighborhoodContext(step, (step+1)*dt, dt, rng))
        finally:
            effects.active = False
        moved = []
        for agent in self.agents:
            contributions = effects.offsets.get(agent.id)
            if not contributions:
                moved.append(agent)
                continue
            delta = tuple(math.fsum(axis) for axis in zip(*contributions, strict=True))
            start = coordinates(agent)
            target = tuple(a+b for a, b in zip(start, delta, strict=True))
            if not all(math.isfinite(value) for value in target):
                raise ValueError("combined interaction displacement is not finite")
            point = resolve_move(*start, *target)
            moved.append(replace(agent, x=point[0], y=point[1], z=point[2] if self._spatial else None))
        self.agents = tuple(moved)
        return effects.deleted

    def _configure_agents(self, agent_ids=None):
        scenario = self.scenario
        if agent_ids is None:
            agent_ids = [agent.id for agent in self.agents]
            self._policies = {}
            self._sensor_models = {}
            self._limits = {}
            self._pose_models = {}
            self._drift_models = {}
            self._motion = {}
            self._bearing_hits = {}
        for agent_id in agent_ids:
            rng = random.Random(stream_seed(self.seed, "policy", agent_id))
            self._policies[agent_id] = self.factory(agent_id, rng)

        profiles = {profile.id: profile for profile in scenario.profiles}
        for agent_id in agent_ids:
            profile = profiles.get(agent_id)
            noise = scenario.pose_noise
            drift = scenario.pose_drift
            motion = scenario.motion_noise
            sensor = scenario.sensor
            speed = scenario.max_speed
            turn = scenario.max_turn_rate
            if profile:
                noise = profile.pose_noise if profile.pose_noise is not None else noise
                drift = profile.pose_drift if profile.pose_drift is not None else drift
                motion = profile.motion_noise if profile.motion_noise is not None else motion
                sensor = profile.sensor if profile.sensor is not None else sensor
                speed = profile.max_speed if profile.max_speed is not None else speed
                turn = profile.max_turn_rate if profile.max_turn_rate is not None else turn

            if noise is not None:
                self._pose_models[agent_id] = noise, random.Random(stream_seed(self.seed, "pose", agent_id))
            if drift is not None:
                bias = [0.0] * (5 if self._spatial else 3)
                self._drift_models[agent_id] = drift, random.Random(stream_seed(self.seed, "drift", agent_id)), bias
            if motion is not None:
                self._motion[agent_id] = motion
            self._sensor_models[agent_id] = deepcopy(sensor)
            self._limits[agent_id] = speed, turn

        self._bearing_hits.update({agent_id: () for agent_id in agent_ids
                                   if hasattr(self._sensor_models[agent_id], "observe_bearings")})

    def _configure_networks(self):
        link = self.scenario.communication
        if isinstance(link, RangeLink):
            link = Network(Complete(), link.delay_steps, link.loss, link.radius_m)
        self._network = deepcopy(link)
        self._network_offset = self._network._delivery_offset(self.scenario.dt) if link is not None else None
        self._burst_states = {}
        topology = self.scenario.neighbor_topology
        neighbors = None
        if topology is not None:
            neighbors = Network(deepcopy(topology), radius_m=self.scenario.neighbor_radius_m)
        self._neighbors = neighbors
        self._neighbor_radii = {}
        if neighbors is not None:
            overrides = {p.id: p.neighbor_radius_m for p in self.scenario.profiles
                         if p.neighbor_radius_m is not None}
            self._neighbor_radii = {a.id: overrides.get(a.id, self.scenario.neighbor_radius_m)
                                    for a in self.agents}
        self._initial_neighbor_radii = self._neighbor_radii.copy()

    def _estimate_poses(self, advance=True, *, agents=None):
        """Apply observation noise, then drift. Reset samples noise with zero drift."""
        if agents is None:
            self._poses = {}
            agents = self.agents
        root = math.sqrt(self.scenario.dt)
        for agent in agents:
            estimate = agent
            if agent.id in self._pose_models:
                model, rng = self._pose_models[agent.id]
                estimate = model.estimate(agent, rng)
            if agent.id in self._drift_models:
                model, rng, bias = self._drift_models[agent.id]
                if advance:
                    position_rate = model.position_rw_m_per_sqrt_s
                    rates = (position_rate, position_rate, model.heading_rw_rad_per_sqrt_s)
                    if self._spatial:
                        rates += (position_rate, model.pitch_rw_rad_per_sqrt_s)
                    for axis, rate in enumerate(rates):
                        bias[axis] += rng.gauss(0, 1) * rate * root
                bias_x, bias_y, bias_heading = bias[:3]
                heading = estimate.heading + bias_heading
                if model.heading_rw_rad_per_sqrt_s:
                    heading = wrap(heading)
                z, pitch = estimate.z, estimate.pitch
                if self._spatial:
                    bias_z, bias_pitch = bias[3:]
                    z += bias_z
                    pitch = max(-math.pi/2, min(math.pi/2, pitch + bias_pitch))
                estimate = AgentState(agent.id, estimate.x + bias_x, estimate.y + bias_y,
                                      heading, agent.height_agl_m, z, pitch)
            if estimate is not agent:
                self._poses[agent.id] = estimate
        return tuple(self._poses.values())

    def _object_positions(self):
        return tuple((o.id, *coordinates(o)) for o in self._objects)

    def _move_agent(self, agent, action, step, dt, resolve_move):
        speed_cap, turn_rate = self._limits[agent.id]
        turn_limit = turn_rate * dt
        target_heading = agent.heading if action.heading is None else action.heading
        heading_change = wrap(target_heading - agent.heading)
        heading = wrap(agent.heading + max(-turn_limit, min(turn_limit, heading_change)))
        pitch = agent.pitch
        if action.pitch is not None:
            pitch_change = action.pitch - pitch
            pitch += max(-turn_limit, min(turn_limit, pitch_change))

        travel_m = min(action.speed, speed_cap) * dt
        push_x = push_y = push_z = 0.0
        motion = self._motion.get(agent.id)
        if motion is not None:
            rng = _Keyed(self.seed, "motion", agent.id, step)
            speed_draw, heading_draw, x_draw, y_draw = (rng.gauss(0, 1) for _ in range(4))
            sqrt_dt = math.sqrt(dt)
            speed_error = motion.speed_noise_per_sqrt_s / sqrt_dt * speed_draw
            travel_m *= max(0.0, motion.speed_scale + speed_error)
            heading_error = motion.heading_diffusion_rad_per_sqrt_s * sqrt_dt * heading_draw
            heading = wrap(heading + heading_error)
            position_spread = motion.position_diffusion_m_per_sqrt_s * sqrt_dt
            wind_x, wind_y = motion.wind_mps
            push_x = wind_x*dt + position_spread*x_draw
            push_y = wind_y*dt + position_spread*y_draw
            if self._spatial:
                pitch += motion.pitch_diffusion_rad_per_sqrt_s * sqrt_dt * rng.gauss(0, 1)
                push_z = motion.vertical_wind_mps*dt + position_spread*rng.gauss(0, 1)

        travel_heading = agent.heading if self.scenario.move_before_turn else heading
        if not self._spatial:
            target_x = agent.x + travel_m*math.cos(travel_heading) + push_x
            target_y = agent.y + travel_m*math.sin(travel_heading) + push_y
            x, y = resolve_move(agent.x, agent.y, target_x, target_y)
            return AgentState(agent.id, x, y, heading, agent.height_agl_m)

        pitch = max(-math.pi/2, min(math.pi/2, pitch))
        travel_pitch = agent.pitch if self.scenario.move_before_turn else pitch
        forward_x, forward_y, forward_z = direction(travel_heading, travel_pitch)
        target_x = agent.x + travel_m*forward_x + push_x
        target_y = agent.y + travel_m*forward_y + push_y
        target_z = agent.z + travel_m*forward_z + push_z
        x, y, z = resolve_move(agent.x, agent.y, agent.z, target_x, target_y, target_z)
        return AgentState(agent.id, x, y, heading, z=z, pitch=pitch)

    def _separate_agents(self, minimum, resolve_move):
        """Nudge agents apart through the world's movement constraints."""
        # Scenario keeps agents in ID order. Use the same pair order on every pass.
        positions = [coordinates(agent) for agent in self.agents]
        dimension = self.scenario.dimension
        coordinate_axes = tuple(
            tuple(float(axis == component) for component in range(dimension))
            for axis in range(dimension)
        )
        tolerance = minimum * 1e-12

        def push(point, axis, length):
            target = tuple(value + length * component for value, component in zip(point, axis))
            return resolve_move(*point, *target)

        # Dense or blocked formations may be unable to reach the requested spacing.
        for _ in range(16):
            changed = False
            for i, j in combinations(range(len(positions)), 2):
                first, second = positions[i], positions[j]
                gap = math.dist(first, second)
                if minimum - gap <= tolerance:
                    continue
                # Co-located agents have no separation direction. Try each coordinate axis.
                directions = coordinate_axes
                if gap:
                    direction_between_agents = tuple((b - a) / gap for a, b in zip(first, second))
                    directions = (direction_between_agents,)
                half_shortfall = (minimum - gap) / 2
                best_gap = gap
                for axis in directions:
                    left = push(first, axis, -half_shortfall)
                    right = push(second, axis, half_shortfall)
                    # Let each agent make up for motion clipped by the world on either side.
                    remaining = minimum - math.dist(left, right)
                    if remaining > tolerance:
                        left = push(left, axis, -remaining)
                    remaining = minimum - math.dist(left, right)
                    if remaining > tolerance:
                        right = push(right, axis, remaining)
                    new_gap = math.dist(left, right)
                    if new_gap > best_gap:
                        positions[i], positions[j] = left, right
                        best_gap = new_gap
                        changed = True
                    if minimum - best_gap <= tolerance:
                        break
            if not changed:
                break

        return tuple(replace(agent, x=point[0], y=point[1], z=point[2] if self._spatial else None)
                     if coordinates(agent) != point else agent
                     for agent, point in zip(self.agents, positions))

    def step(self) -> Snapshot:
        """Call policies, resolve movement and scans, and return the tick-end snapshot.

        A finished trial raises RuntimeError until reset.
        """
        if self.termination is not None:
            raise RuntimeError("trial is finished; reset before stepping")

        scenario = self.scenario
        step = self.step_index
        deleted = self._pending_deletions.copy()
        self._pending_deletions.clear()
        removed_states = [agent for agent in self.agents if agent.id in deleted]
        self._remove_agents(deleted)
        spawned = self._activate_spawns()
        previous_agents = self.agents
        inboxes = self._in_flight.pop(step, {})
        self.received_count += sum(map(len, inboxes.values()))
        self.received_bytes += sum(message.size_bytes for inbox in inboxes.values() for message in inbox)
        actions = self._choose_actions(previous_agents, step, inboxes)
        attempts, transmissions = self._send_messages(previous_agents, actions, step)
        for agent, action in zip(previous_agents, actions):
            if action.neighbor_radius_m is not None:
                self._neighbor_radii[agent.id] = action.neighbor_radius_m
            elif action.reset_neighbor_radius:
                self._neighbor_radii[agent.id] = self._initial_neighbor_radii[agent.id]

        resolve_move = scenario.world.resolve_move
        self.agents = tuple(self._move_agent(agent, action, step, scenario.dt, resolve_move)
                            for agent, action in zip(previous_agents, actions))
        interaction_deletions = self._apply_interactions(previous_agents, step, resolve_move)
        if scenario.min_separation_m:
            self.agents = self._separate_agents(scenario.min_separation_m, resolve_move)
        previous_objects = self._objects
        self._objects = self._move_objects(previous_objects, scenario.dt, resolve_move)
        contacts = self._find_contacts(previous_agents)
        self.contact_count += len(contacts)

        self.step_index = step + 1
        time_s = self.step_index * scenario.dt
        scanning = self._scan_sensors(previous_agents, previous_objects, actions, time_s)
        # Completed tick events retain their historical authors; removed agents
        # do not appear in the tick-end population or future observations.
        detections = tuple(self._detections.items())
        bearing_hits = tuple(self._bearing_hits.items())
        interaction_deletions.update(agent.id for agent, action in zip(previous_agents, actions) if action.delete)
        interaction_deletions.update(self._pending_deletions)
        self._pending_deletions.clear()
        deleted.update(interaction_deletions)
        removed_states.extend(agent for agent in self.agents if agent.id in interaction_deletions)
        self._remove_agents(interaction_deletions)
        if self._neighbor_history is not None:
            self._neighbor_history.append((self.agents, self._neighbor_radii.copy()))
            if len(self._neighbor_history) > scenario.neighbor_delay_steps + 1:
                self._neighbor_history.popleft()
        previous_snapshot = self.snapshot
        self.snapshot = Snapshot(
            step=self.step_index,
            time_s=time_s,
            agents=self.agents,
            detections=detections,
            scanning=scanning,
            collisions=contacts,
            object_positions=self._object_positions(),
            reports=tuple((agent.id, action.report) for agent, action in zip(previous_agents, actions)
                          if action.report is not None),
            attempts=attempts,
            delivered=tuple((message.sender, recipient, message.sent_step)
                            for recipient in sorted(inboxes) for message in inboxes[recipient]),
            bearing_hits=bearing_hits,
            pose_estimates=self._estimate_poses(),
            fixes=tuple((agent.id, action.fix) for agent, action in zip(previous_agents, actions)
                        if action.fix is not None),
            neighbor_radii=tuple(self._neighbor_radii.items()),
            transmissions=transmissions,
            delivered_messages=tuple((recipient, message) for recipient in sorted(inboxes)
                                     for message in inboxes[recipient]),
            deleted_agents=tuple(sorted(deleted)),
            removed_agent_states=tuple(sorted(removed_states, key=lambda agent: agent.id)),
            spawned_agents=spawned,
        )
        final = self.step_index >= scenario.steps or not self.agents
        outcome = self._evaluate(previous_snapshot, self.snapshot, final)
        if not isinstance(outcome, Outcome):
            raise TypeError("mission must return Outcome")
        self.success = outcome.success
        if outcome.success and self.first_success_s is None:
            self.first_success_s = time_s
        self.termination = outcome.stop or ("no_agents" if not self.agents else "horizon" if final else None)
        return self.snapshot

    def _observe_neighbors(self, agents, step):
        """Apply visibility and measurement settings to the sampled topology."""
        if self._neighbors is None or not agents:
            return {}, None, {}

        scenario = self.scenario
        relative = scenario.neighbor_mode == "relative"
        radii = self._neighbor_radii
        # Use the sampled tick for routing, geometry, and all measurement draws.
        if self._neighbor_history is not None:
            step -= scenario.neighbor_delay_steps
            if step < 0:
                return {}, None, {}
            agents, radii = self._neighbor_history[0]

        states = {agent.id: agent for agent in agents}
        noise = scenario.neighbor_noise
        range_noise = scenario.neighbor_range_noise
        field_of_view = scenario.neighbor_fov_rad
        line_of_sight = self._line_of_sight if scenario.neighbor_line_of_sight else None
        neighbors = {}
        for observer_id, peers in self._neighbors.routes(agents, step, radius_by_sender=radii, inactive_ids=self._known_ids - states.keys()).items():
            observer = states[observer_id]
            visible = []
            observer_position = _sight_position(observer) if line_of_sight is not None else None
            for peer_id in peers:
                peer = states[peer_id]
                if field_of_view is not None and not _in_neighbor_fov(observer, peer, field_of_view):
                    continue
                if line_of_sight is not None and not line_of_sight(observer_position, _sight_position(peer)):
                    continue
                if relative:
                    if scenario.neighbor_dropout:
                        dropout = _Keyed(self.seed, "neighbor_drop", observer_id, peer_id, step)
                        if dropout.random() < scenario.neighbor_dropout:
                            continue
                    rng = _Keyed(self.seed, "neighbor", observer_id, peer_id, step) if range_noise else None
                    visible.append(_relative_neighbor(observer, peer, range_noise, rng))
                    continue
                if noise is not None:
                    rng = _Keyed(self.seed, "neighbor", observer_id, peer_id, step)
                    peer = noise.estimate(peer, rng)
                visible.append(peer)
            neighbors[observer_id] = tuple(visible)
        return neighbors, step, radii

    def _choose_actions(self, agents, step, inboxes):
        dt = self.scenario.dt
        time_s = step * dt
        neighbors, sample_step, sample_radii = self._observe_neighbors(agents, step)
        relative = self.scenario.neighbor_mode == "relative"
        actions = []
        for agent in agents:
            agent_id = agent.id
            bearing_hits = self._bearing_hits.get(agent_id, ())
            field_value = None
            if self.combined_field is not None and self.combined_field.contains(agent.x, agent.y):
                field_value = self.combined_field.sample(agent.x, agent.y)
            observation = Observation(
                step=step,
                time_s=time_s,
                dt=dt,
                self_state=self._poses.get(agent_id, agent),
                detections=self._detections[agent_id],
                inbox=tuple(inboxes.get(agent_id, ())),
                bearings=tuple(hit.measurement for hit in bearing_hits),
                neighbors=() if relative else neighbors.get(agent_id, ()),
                relative_neighbors=neighbors.get(agent_id, ()) if relative else (),
                neighbor_radius_m=self._neighbor_radii.get(agent_id),
                neighbor_sample_step=sample_step,
                neighbor_sample_radius_m=sample_radii.get(agent_id),
                field_value=field_value,
            )
            action = self._policies[agent_id](observation)
            if not isinstance(action, Action):
                raise TypeError(f"policy for {agent_id} did not return an Action")
            if (action.neighbor_radius_m is not None or action.reset_neighbor_radius) and self._neighbors is None:
                raise ValueError("adaptive neighbor radius requires neighbor_topology")
            if self._network is None and any(v is not None for v in
                                             (action.broadcast_radius_m, action.recipient_ids, action.request_id)):
                raise ValueError("message metadata requires scenario communication")
            if action.recipient_ids is not None:
                unknown = set(action.recipient_ids) - self._known_ids
                if unknown:
                    raise ValueError(f"unknown message recipient IDs: {sorted(unknown)}")
            if action.pitch is not None and not self._spatial:
                raise ValueError("pitch commands require a 3D world")
            if action.fix is not None:
                if action.fix.time_s > time_s:
                    raise ValueError("fix refers to a future measurement")
                if (action.fix.z is not None) != self._spatial:
                    raise ValueError("fix coordinates must match the world dimension")
            actions.append(action)
        return actions

    def _send_messages(self, agents, actions, step):
        """Record eligible sends, allocate bandwidth, then queue surviving deliveries."""
        link = self._network
        if link is None or not agents:
            return (), ()
        # Custom topologies can advance state even when no agent broadcasts.
        if type(link.topology) is Complete and all(action.broadcast is None for action in actions):
            return (), ()

        radii = {agent.id: action.broadcast_radius_m for agent, action in zip(agents, actions)
                 if action.broadcast_radius_m is not None}
        routes = link.routes(agents, step, radius_by_sender=radii or None, inactive_ids=self._inactive_ids)
        delivery_step = step + self._network_offset
        states = {agent.id: agent for agent in agents} if link.loss_curve is not None else None
        attempts = []
        transmissions = []
        for agent, action in zip(agents, actions):
            if action.broadcast is None:
                continue
            recipients = routes[agent.id]
            if action.recipient_ids is not None:
                audience = set(action.recipient_ids)
                recipients = tuple(recipient for recipient in recipients if recipient in audience)
            message = Message(agent.id, action.broadcast, step, radii.get(agent.id, link.radius_m),
                              action.recipient_ids, action.request_id)
            transmissions.append(message)
            size = message.size_bytes
            remaining_bytes = link.bytes_per_step_per_sender
            for recipient in recipients:
                # Bandwidth and loss rejections still count as attempted sends.
                self.sent_count += 1
                self.sent_bytes += size
                attempts.append((agent.id, recipient))
                if remaining_bytes is not None:
                    if size > remaining_bytes:
                        self.dropped_bandwidth_count += 1
                        continue
                    remaining_bytes -= size
                loss = self._packet_loss(link, agent, recipient, step, states)
                if loss:
                    rng = _Keyed(self.seed, "link", agent.id, recipient, step)
                    if rng.random() < loss:
                        continue
                inboxes = self._in_flight.setdefault(delivery_step, {})
                inboxes.setdefault(recipient, []).append(message)
        return tuple(attempts), tuple(transmissions)

    def _packet_loss(self, link, sender, recipient_id, step, states):
        """Combine independent delivery factors for a single packet-loss draw."""
        loss = link.loss
        if link.loss_curve is not None:
            separation_m = distance(sender, states[recipient_id])
            range_delivery = link.loss_curve(separation_m)
            loss = 1.0 - (1.0 - loss) * range_delivery
        if link.burst_loss is not None:
            burst_loss = self._burst_probability(link.burst_loss, sender.id, recipient_id, step)
            loss = 1.0 - (1.0 - loss) * (1.0 - burst_loss)
        return loss

    def _burst_probability(self, model, sender, recipient, step):
        key = (sender, recipient)
        last_step, is_bad = self._burst_states.get(key, (0, False))
        # Advance through silent ticks so traffic cannot change link state.
        for tick in range(last_step + 1, step + 1):
            threshold = model.p_bad_to_good if is_bad else model.p_good_to_bad
            if _Keyed(self.seed, "burst_state", sender, recipient, tick).random() < threshold:
                is_bad = not is_bad
        self._burst_states[key] = (step, is_bad)
        return model.loss_bad if is_bad else model.loss_good

    def _move_objects(self, objects, dt, resolve_move):
        moved = []
        for obj in objects:
            target_x = obj.x + obj.vx*dt
            target_y = obj.y + obj.vy*dt
            if self._spatial:
                target_z = obj.z + obj.vz*dt
                x, y, z = resolve_move(obj.x, obj.y, obj.z, target_x, target_y, target_z)
                moved.append(replace(obj, x=x, y=y, z=z))
            else:
                x, y = resolve_move(obj.x, obj.y, target_x, target_y)
                moved.append(replace(obj, x=x, y=y))
        return tuple(moved)

    def _find_contacts(self, previous_agents):
        radius = self.scenario.collision_radius_m
        if not radius:
            return ()

        contacts = []
        for first, second in combinations(range(len(previous_agents)), 2):
            first_start = previous_agents[first]
            second_start = previous_agents[second]
            if _encounter(first_start, second_start, self.agents[first], self.agents[second], radius):
                contacts.append((first_start.id, second_start.id))
        return tuple(contacts)

    def _scan_sensors(self, previous_agents, previous_objects, actions, time_s):
        scanning = []
        for start, agent, action in zip(previous_agents, self.agents, actions):
            agent_id = agent.id
            self._detections[agent_id] = ()
            uses_bearings = agent_id in self._bearing_hits
            if uses_bearings:
                self._bearing_hits[agent_id] = ()
            if not action.scan:
                continue

            scanning.append(agent_id)
            self.scan_ticks[agent_id] += 1
            sensor = self._sensor_models[agent_id]
            stream = _KeyedScan if type(sensor) in _KEYED_SENSORS else _ScanStream
            rng = stream(self.seed, agent_id, self.step_index)
            if uses_bearings:
                self._scan_bearings(sensor, agent, time_s, rng)
            else:
                hits = self._scan_coordinates(sensor, start, agent, previous_objects, time_s, rng)
                self._detections[agent_id] = hits
                for hit in hits:
                    self._record(hit.object_id, hit.time_s)
        return tuple(scanning)

    def _visible_objects(self, agent):
        if self._line_of_sight is None:
            return self._objects
        origin = _sight_position(agent)
        return tuple(obj for obj in self._objects if self._line_of_sight(origin, _sight_position(obj)))

    def _scan_bearings(self, sensor, agent, time_s, rng):
        objects = self._visible_objects(agent)
        clutter_seed = stream_seed(self.seed, "clutter", agent.id, str(self.step_index))
        clutter_rng = random.Random(clutter_seed)
        dt = self.scenario.dt
        hits = tuple(sensor.observe_bearings(agent, objects, time_s, dt, rng, clutter_rng))
        self._bearing_hits[agent.id] = hits
        for hit in hits:
            if hit.object_id is None:
                self.false_alarm_count += 1
            else:
                self._record(hit.object_id, hit.measurement.time_s)

    def _scan_coordinates(self, sensor, start, end, previous_objects, time_s, rng):
        dt = self.scenario.dt
        observe_segment = getattr(sensor, "observe_segment", None)
        if observe_segment is None:
            objects = self._visible_objects(end)
            if isinstance(sensor, DetectionSensor):
                return tuple(sensor.observe(end, objects, time_s, rng, dt=dt))
            return tuple(sensor.observe(end, objects, time_s, rng))

        line_of_sight = self._line_of_sight
        start_time_s = (self.step_index - 1) * dt
        segment = (start, end, previous_objects, self._objects, start_time_s, dt)
        if type(sensor) is SweptSensor:
            return tuple(observe_segment(*segment, rng, line_of_sight=line_of_sight))

        hits = observe_segment(*segment, rng)
        if line_of_sight is not None:
            hits = _visible_segment_hits(hits, *segment, line_of_sight)
        return tuple(hits)

    def _record(self, object_id, time_s):
        self.detected.add(object_id)
        earlier = self.first_seen.get(object_id)
        if earlier is None or time_s < earlier:
            self.first_seen[object_id] = time_s
        if self.first_detection_s is None or time_s < self.first_detection_s:
            self.first_detection_s = time_s
