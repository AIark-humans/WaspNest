"""WaspNest: headless research experiments for civilian multi-agent sensing."""
from .analysis import kaplan_meier, mcnemar_exact, paired_difference, plot_success, summarize
from .calibration import DetectionCurve, scan_probability
from .models import (
    Action, AgentProfile, AgentState, Bearing, BearingHit, BearingSensor, Detection, DetectionSensor,
    IdealSensor, Message, MotionNoise, NeighborMeasurement, Observation, PoseDrift, PoseNoise, PositionFix,
    RangeLink, RectangleObstacle, RelativeNoise, RescueObject, Scenario, Sensor, SweptSensor, TerrainGrid, World, WorldModel,
    WorldModel3D,
)
from .sensing import BearingCamera, triangulate
from .scalar_field import ScalarField
from .interactions import InteractionLaw, InteractionAgent, InteractionContext, RadialInteraction, NeighborhoodInteraction, NeighborhoodContext
from .network import BurstLoss, Complete, DelaunayGraph, FixedGraph, KNearest, LocalDelaunay, Network, Topology
from .metrics import fix_error, ghost_fix_rate, graph_discrepancy, localized_fraction, pose_error
from .experiment import VERSION, Experiment, Replay, Results, ScenarioFactory, Trial, sweep
from .simulation import (Metric, MetricFactory, Mission, MissionFactory, Outcome, Policy, LiveAgent,
                         PolicyFactory, Simulation, Snapshot, all_found, all_localized)
from .world3d import BoxObstacle, World3D

__version__ = VERSION
__all__ = [
    "Bearing", "BearingHit", "BearingSensor", "BearingCamera", "PoseNoise", "PositionFix", "triangulate",
    "BurstLoss", "Complete", "DelaunayGraph", "FixedGraph", "KNearest", "LocalDelaunay", "Network", "Topology",
    "AgentProfile",
    "SweptSensor",
    "ScenarioFactory",
    "Metric", "MetricFactory",
    "Mission", "MissionFactory", "Outcome", "all_found", "all_localized",
    "Action", "AgentState", "Detection", "DetectionCurve", "DetectionSensor", "Experiment", "IdealSensor",
    "Message", "Observation", "Policy", "PolicyFactory", "RangeLink", "Replay",
    "RescueObject", "Results", "Scenario", "Sensor", "Simulation", "Snapshot", "Trial",
    "RectangleObstacle", "TerrainGrid", "World", "WorldModel", "paired_difference", "plot_success", "summarize", "sweep",
    "kaplan_meier", "mcnemar_exact", "scan_probability",
    "MotionNoise", "NeighborMeasurement", "PoseDrift", "RelativeNoise",
    "fix_error", "ghost_fix_rate", "graph_discrepancy", "localized_fraction", "pose_error",
    "BoxObstacle", "World3D", "WorldModel3D", "ScalarField",
    "InteractionLaw", "InteractionAgent", "InteractionContext", "RadialInteraction", "NeighborhoodInteraction", "NeighborhoodContext", "LiveAgent",
]

