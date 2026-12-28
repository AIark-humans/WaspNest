"""Communication graphs evaluated on the common pre-move state."""
from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from itertools import combinations, groupby, pairwise, product
from math import ceil, dist, inf, isclose, isfinite, nextafter
from typing import TYPE_CHECKING, Protocol

from ._geometry import coordinates, distance
from ._util import is_int, is_real
from .calibration import DetectionCurve

if TYPE_CHECKING:
    from .models import AgentState

Edge = tuple[str, str]


class Topology(Protocol):
    """A deep-copyable provider of directed pre-move agent links."""
    def edges(self, agents: tuple[AgentState, ...], step: int) -> Iterable[Edge]:
        """Return an iterable of ordered pairs (sender_id, recipient_id). For an undirected
        graph emit both directions. No self-links or unknown endpoints; duplicate
        directed pairs collapse in Network.routes.
        """
        ...
    def to_dict(self) -> dict:
        ...


def _edge(pair):
    if (not isinstance(pair, (list, tuple)) or len(pair) != 2
            or any(not isinstance(i, str) or not i.strip() for i in pair)
            or pair[0] == pair[1]):
        raise ValueError(f"expected two distinct agent IDs, got {pair!r}")
    return tuple(pair)


def _mode_arcs(arcs, mode):
    if mode == "directed":
        return arcs
    reverse = {(recipient, sender) for sender, recipient in arcs}
    if mode == 'union':
        return arcs | reverse
    return arcs & reverse


def _delaunay_positions(agents):
    points = tuple(coordinates(agent) for agent in agents)
    if len({len(point) for point in points}) > 1:
        raise ValueError("DelaunayGraph requires agents with matching dimensions")
    if any(not isfinite(value) for point in points for value in point):
        raise ValueError("DelaunayGraph requires finite positions")
    return points


@dataclass(frozen=True, slots=True)
class Complete:
    """Connect every distinct pair in both directions."""
    def edges(self, agents, step):
        """Yield every ordered non-self pair from agents. step is unused; O(n^2)
        enumeration.
        """
        return self._ordered_pairs(agents)

    @staticmethod
    def _ordered_pairs(agents):
        for sender in agents:
            for recipient in agents:
                if sender.id != recipient.id:
                    yield sender.id, recipient.id

    def to_dict(self):
        return {"kind": "complete"}


@dataclass(frozen=True, slots=True)
class FixedGraph:
    """A fixed set of directed or bidirectional edges."""
    pairs: tuple[Edge, ...]
    directed: bool = False

    def __post_init__(self):
        if type(self.directed) is not bool:
            raise ValueError("directed must be boolean")
        pairs = {_edge(pair) for pair in self.pairs}
        if not self.directed:
            pairs = {tuple(sorted(pair)) for pair in pairs}
        object.__setattr__(self, "pairs", tuple(sorted(pairs)))

    def edges(self, agents, step):
        """Yield configured edges, including both directions for undirected pairs. Agent
        membership is checked by Network.routes.
        """
        for a, b in self.pairs:
            yield a, b
            if not self.directed:
                yield b, a

    def to_dict(self):
        return {"kind": "fixed", "pairs": [list(p) for p in self.pairs], "directed": self.directed}


@dataclass(frozen=True, slots=True)
class KNearest:
    """Connect each agent to its k nearest peers, breaking ties by ID."""
    k: int
    mode: str = "directed"

    def __post_init__(self):
        if not is_int(self.k) or self.k < 1:
            raise ValueError("k must be a positive integer")
        object.__setattr__(self, "k", int(self.k))
        if self.mode not in ("directed", "union", "mutual"):
            raise ValueError("mode must be directed, union or mutual")

    def edges(self, agents, step):
        """Compute sorted directed arcs via all-pairs distance ranking. Union/mutual modes
        combine selections with their reverse set. Return sorted pairs. Runs in O(n^2
        log n) time with no spatial index.
        """
        arcs = set()
        for agent in agents:
            neighbors = []
            for peer in agents:
                if peer.id != agent.id:
                    separation = distance(agent, peer)
                    neighbors.append((separation, peer.id))
            neighbors.sort()
            for _, recipient in neighbors[:self.k]:
                arcs.add((agent.id, recipient))
        return sorted(_mode_arcs(arcs, self.mode))

    def to_dict(self):
        return {"kind": "knn", "k": self.k, "mode": self.mode}


@dataclass(frozen=True, slots=True)
class DelaunayGraph:
    """Bidirectional Delaunay graph of true agent positions. In 3D, coplanar sites
    are triangulated in their plane. Collinear sites form a path and fewer than
    two distinct sites need no triangulation. Agents at identical coordinates
    share a site. They connect to one another and to all agents at adjacent
    sites. Nontrivial meshes use SciPy and may depend on its version for
    cospherical sites.
    """

    def edges(self, agents, step):
        """Extract sorted, bidirectional arcs, using one vertex per unique position."""
        points = _delaunay_positions(agents)
        positions_with_ids = sorted((*point, agent.id) for point, agent in zip(points, agents))
        if len(positions_with_ids) < 2:
            return ()

        # use the lowest agent id for each site
        agents_by_site = {}
        sites = []
        for position, group in groupby(positions_with_ids, key=lambda row: row[:-1]):
            agent_ids = tuple(row[-1] for row in group)
            site_id = agent_ids[0]
            agents_by_site[site_id] = agent_ids
            sites.append((*position, site_id))

        # connect colocated agents and expand each site edge
        pairs = set()
        for agent_ids in agents_by_site.values():
            pairs.update(combinations(agent_ids, 2))
        for first_site, second_site in self._site_pairs(sites):
            pairs.update(product(agents_by_site[first_site], agents_by_site[second_site]))
        return sorted(_mode_arcs(pairs, "union"))

    def _site_pairs(self, sites):
        if len(sites) < 2:
            return ()
        if len(sites) == 2:
            return ((sites[0][-1], sites[1][-1]),)
        if len(sites[0]) == 4:
            return self._spatial_pairs(sites)
        return self._planar_pairs(sites)

    def _planar_pairs(self, sites):
        start_x, start_y, _ = sites[0]
        end_x, end_y, _ = sites[-1]
        dx, dy = end_x-start_x, end_y-start_y
        collinear = True
        for x, y, _ in sites[1:-1]:
            offset_x = x - start_x
            offset_y = y - start_y
            if offset_x * dy != offset_y * dx:
                collinear = False
                break
        if collinear:
            return {(first[2], second[2]) for first, second in pairwise(sites)}
        return self._mesh_pairs(sites, [site[:-1] for site in sites])

    @staticmethod
    def _spatial_pairs(sites):
        # collinear sites only need coordinate ordering
        x0, y0, z0, _ = sites[0]
        x1, y1, z1, _ = sites[-1]
        dx, dy, dz = x1-x0, y1-y0, z1-z0
        collinear = True
        for x, y, z, _ in sites[1:-1]:
            offset_x = x - x0
            offset_y = y - y0
            offset_z = z - z0
            same_yz = offset_y * dz == offset_z * dy
            same_zx = offset_z * dx == offset_x * dz
            same_xy = offset_x * dy == offset_y * dx
            if not (same_yz and same_zx and same_xy):
                collinear = False
                break
        if collinear:
            return {(first[-1], second[-1]) for first, second in pairwise(sites)}
        if len(sites) == 3:
            return set(combinations((site[-1] for site in sites), 2))
        try:
            import numpy as np
        except ImportError as exc:
            raise ImportError("Install NumPy and SciPy for 3D Delaunay meshes") from exc
        points = np.array([site[:-1] for site in sites], dtype=float)
        points -= points[0].copy()
        # rank gives the dimension of the affine span
        _, singular, basis = np.linalg.svd(points, full_matrices=False)
        rank_threshold = singular[0] * max(points.shape) * np.finfo(float).eps
        rank = int(np.count_nonzero(singular > rank_threshold))
        if rank == 1:
            ordered = sorted(range(len(sites)), key=lambda i: (points[i] @ basis[0], sites[i][-1]))
            return {(sites[i][-1], sites[j][-1]) for i, j in pairwise(ordered)}
        if len(sites) == rank + 1:
            return set(combinations((site[-1] for site in sites), 2))
        projected_points = points @ basis[:rank].T
        return DelaunayGraph._mesh_pairs(sites, projected_points)

    @staticmethod
    def _mesh_pairs(sites, points):
        try:
            from scipy.spatial import Delaunay, QhullError
        except ImportError as exc:
            raise ImportError("Install SciPy for Delaunay meshes") from exc
        try:
            mesh = Delaunay(points)
        except QhullError as exc:
            raise ValueError("Delaunay triangulation failed. Check coordinate scales and alignment.") from exc
        if len(set(mesh.simplices.flat)) != len(sites):
            raise ValueError("triangulation omitted a site. Check nearly coincident positions.")
        pairs = set()
        for face in mesh.simplices:
            for first_index, second_index in combinations(face, 2):
                first_id = sites[first_index][-1]
                second_id = sites[second_index][-1]
                pairs.add((first_id, second_id))
        return pairs

    def to_dict(self):
        return {"kind": "delaunay"}


@dataclass(frozen=True, slots=True)
class LocalDelaunay:
    """Build a Delaunay graph of each agent's range-limited neighborhood independently.

    Each agent selects peers incident to its own site. Union and mutual modes
    make these selections bidirectional. When expand is set, its start, step,
    maximum and minimum peer count replace the fixed radius. Degenerate meshes
    use DelaunayGraph's tie handling and can choose different diagonals in
    different neighborhoods.
    """
    radius_m: float
    expand: tuple[float, float, float, int] | None = None
    mode: str = "directed"

    def __post_init__(self):
        if not is_real(self.radius_m) or not isfinite(self.radius_m) or self.radius_m < 0:
            raise ValueError("radius_m must be nonnegative and finite")
        object.__setattr__(self, "radius_m", float(self.radius_m))
        if self.mode not in ("directed", "union", "mutual"):
            raise ValueError("mode must be directed, union or mutual")
        if self.expand is not None:
            start, increment, maximum, count = self.expand
            if (not all(is_real(r) and isfinite(r) for r in (start, increment, maximum))
                    or not 0 <= start <= maximum or increment <= 0 or not is_int(count) or count < 0):
                raise ValueError("expand requires 0 <= start <= maximum, a positive increment and a nonnegative peer count")
            object.__setattr__(self, "expand", (float(start), float(increment), float(maximum), int(count)))

    def edges(self, agents, step):
        arcs, _ = self._selection(agents, step)
        return sorted(arcs)

    def _selection(self, agents, step):
        """Return mode-adjusted arcs and each observer's final search radius."""
        if not agents:
            return set(), {}
        points = _delaunay_positions(agents)
        if self.expand is None:
            maximum_radius = self.radius_m
        else:
            maximum_radius = self.expand[2]
        mesh = DelaunayGraph()
        # reuse the global mesh if all sites fit within range
        if self.expand is None:
            coordinate_columns = tuple(zip(*points))
            lower_corner = tuple(map(min, coordinate_columns))
            upper_corner = tuple(map(max, coordinate_columns))
            if dist(lower_corner, upper_corner) <= maximum_radius:
                return set(mesh.edges(agents, step)), dict.fromkeys(
                    (agent.id for agent in agents), maximum_radius
                )

        # filter box query candidates by euclidean range
        try:
            from scipy.spatial import cKDTree
        except ImportError:
            index = None
        else:
            index = cKDTree(points)
        search_radius = nextafter(maximum_radius, inf)
        arcs = set()
        radii = {}
        for agent, point in zip(agents, points):
            if index is None:
                indices = range(len(agents))
            else:
                indices = index.query_ball_point(point, search_radius, p=inf)
            candidates = []
            for candidate_index in indices:
                separation = dist(point, points[candidate_index])
                if separation <= maximum_radius:
                    candidates.append((separation, agents[candidate_index].id, candidate_index))
            candidates.sort()
            radius, peers = self._incident(agent.id, candidates, agents, mesh, step)
            radii[agent.id] = radius
            arcs.update((agent.id, peer) for peer in peers)
        return _mode_arcs(arcs, self.mode), radii

    def _incident(self, observer, candidates, agents, mesh, step):
        """Find incident peers at the fixed radius or first qualifying radius."""
        def incident_peers(in_range):
            neighborhood = tuple(agents[index] for _, _, index in in_range)
            peers = []
            for sender, recipient in mesh.edges(neighborhood, step):
                if sender == observer:
                    peers.append(recipient)
            return peers

        if self.expand is None:
            return self.radius_m, incident_peers(candidates)

        start, increment, maximum, minimum_peers = self.expand
        distances = [separation for separation, _, _ in candidates]
        radius = start
        while True:
            in_range_count = bisect_right(distances, radius)
            peers = incident_peers(candidates[:in_range_count])
            if len(peers) >= minimum_peers or radius >= maximum:
                return radius, peers
            if in_range_count == len(candidates):
                return maximum, peers
            # skip increments that cannot add sites
            next_distance = distances[in_range_count]
            increments = (next_distance - start) / increment
            next_radius = next_distance
            if isfinite(increments):
                next_radius = start + ceil(increments) * increment
            # account for rounding near the next site
            radius = min(maximum, max(next_distance, next_radius))

    def to_dict(self):
        return {"kind": "local_delaunay", "radius_m": self.radius_m,
                "expand": list(self.expand) if self.expand is not None else None, "mode": self.mode}


@dataclass(frozen=True, slots=True)
class BurstLoss:
    """Two-state packet loss. Directed links start good at step zero.

    From step one onward, each tick can change the link state, including ticks
    with no traffic. The current state supplies the packet's loss probability.
    """
    p_good_to_bad: float
    p_bad_to_good: float
    loss_good: float
    loss_bad: float

    def __post_init__(self):
        for name, probability in asdict(self).items():
            if not is_real(probability) or not 0 <= probability <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
            object.__setattr__(self, name, float(probability))


@dataclass(frozen=True, slots=True)
class Network:
    """Apply send-time range, bandwidth, loss, and delay to a topology.

    delay_steps adds ticks after the next policy call. delay_s measures total
    time from send, with a minimum of one tick. Recipient IDs decide the order
    in which per-sender bandwidth is allocated, before random packet loss.
    """
    topology: Topology
    delay_steps: int | None = None
    loss: float = 0.0
    radius_m: float | None = None
    delay_s: float | None = None
    bytes_per_step_per_sender: int | None = None
    loss_curve: DetectionCurve | None = None
    burst_loss: BurstLoss | None = None

    def __post_init__(self):
        if not all(callable(getattr(self.topology, k, None)) for k in ("edges", "to_dict")):
            raise TypeError("topology must implement edges and to_dict")
        if self.delay_s is None:
            if self.delay_steps is None:
                steps = 0
            else:
                steps = self.delay_steps
            if not is_int(steps) or steps < 0:
                raise ValueError("delay_steps must be a nonnegative integer")
            object.__setattr__(self, "delay_steps", int(steps))
        else:
            if self.delay_steps is not None:
                raise ValueError("delay_s and delay_steps are mutually exclusive")
            if not is_real(self.delay_s) or not isfinite(self.delay_s) or self.delay_s < 0:
                raise ValueError("delay_s must be nonnegative and finite")
            object.__setattr__(self, "delay_s", float(self.delay_s))
        if not is_real(self.loss) or not 0 <= self.loss <= 1:
            raise ValueError("loss must be between 0 and 1")
        r = self.radius_m
        if r is not None and (not is_real(r) or not isfinite(r) or r < 0):
            raise ValueError("radius_m must be nonnegative and finite")
        budget = self.bytes_per_step_per_sender
        if budget is not None:
            if not is_int(budget) or budget < 0:
                raise ValueError("bytes_per_step_per_sender must be a nonnegative integer")
            object.__setattr__(self, "bytes_per_step_per_sender", int(budget))
        if self.loss_curve is not None and not isinstance(self.loss_curve, DetectionCurve):
            raise TypeError("loss_curve must be a DetectionCurve instance or None")
        if self.burst_loss is not None and not isinstance(self.burst_loss, BurstLoss):
            raise TypeError("burst_loss must be a BurstLoss instance or None")
        if type(self.loss) not in (int, float):
            object.__setattr__(self, "loss", float(self.loss))
        if r is not None and type(r) not in (int, float):
            object.__setattr__(self, "radius_m", float(r))

    def _delivery_offset(self, dt):
        """Count ticks between the sending and receiving policy calls."""
        if self.delay_s is None:
            return 1 + self.delay_steps
        ticks = self.delay_s / dt
        if not isfinite(ticks) or not isclose(ticks, round(ticks), rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("delay_s must be a multiple of the scenario dt")
        return max(1, round(ticks))

    def routes(self, agents, step, *, radius_by_sender=None):
        """Return eligible recipients by sender before packet loss or delay.

        Optional sender-specific radii replace radius_m for the listed senders.
        The topology is evaluated once; its own constraints are unchanged.
        """
        states = {agent.id: agent for agent in agents}
        recipients = {agent_id: set() for agent_id in states}
        for pair in self.topology.edges(agents, step):
            sender, recipient = _edge(pair)
            if sender not in states or recipient not in states:
                raise ValueError(f"unknown endpoint in {pair!r}")
            if radius_by_sender is None:
                radius = self.radius_m
            else:
                radius = radius_by_sender.get(sender, self.radius_m)
            if radius is not None and distance(states[sender], states[recipient]) > radius:
                continue
            recipients[sender].add(recipient)
        return {sender: tuple(sorted(peers)) for sender, peers in recipients.items()}

    def to_dict(self):
        data = {"topology": self.topology.to_dict(), "delay_steps": self.delay_steps,
                "loss": self.loss, "radius_m": self.radius_m}
        if self.delay_s is not None:
            data["delay_s"] = self.delay_s
        if self.bytes_per_step_per_sender is not None:
            data["bytes_per_step_per_sender"] = self.bytes_per_step_per_sender
        if self.loss_curve is not None:
            data["loss_curve"] = self.loss_curve.to_dict()
        if self.burst_loss is not None:
            data["burst_loss"] = asdict(self.burst_loss)
        return data

    @classmethod
    def from_dict(cls, data):
        """Rebuild a network from its serialized topology and channel options."""
        params = dict(data)
        params.pop("effective_delay_steps", None)
        params.pop("effective_delay_s", None)
        if params.get("loss_curve") is not None:
            params["loss_curve"] = DetectionCurve(**params["loss_curve"])
        if params.get("burst_loss") is not None:
            params["burst_loss"] = BurstLoss(**params["burst_loss"])
        return cls(_topology_from_dict(params.pop("topology")), **params)


def _topology_from_dict(data):
    """Rebuild a built-in topology without changing the serialized input."""
    graph = dict(data)
    kind = graph.pop("kind")
    kinds = {"complete": Complete, "fixed": FixedGraph, "knn": KNearest,
             "delaunay": DelaunayGraph, "local_delaunay": LocalDelaunay}
    if kind not in kinds:
        raise ValueError(f"reconstruct custom topology {kind!r} in the caller")
    return kinds[kind](**graph)
