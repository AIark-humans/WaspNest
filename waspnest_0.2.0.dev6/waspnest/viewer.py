"""Interactive 2D and 3D replay playback. Run with ``python -m waspnest.viewer``."""
import argparse
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
import math
from pathlib import Path
from textwrap import shorten
from time import perf_counter

from ._replay_scene import ReplayScene, SpatialReplayScene
from .experiment import Experiment, Replay, Results
from .models import Action, AgentState, RectangleObstacle, RescueObject, Scenario, TerrainGrid, World
from .world3d import BoxObstacle, World3D

SPEEDS = (0.5, 1.0, 2.0, 4.0)


@dataclass(frozen=True)
class _Run:
    replay: Replay
    times: tuple[float, ...]
    spatial: bool
    world: World | World3D | None


def _load_runs(source, policy, trial, world):
    if isinstance(source, (str, Path)):
        source = Results.load(source)
    if isinstance(source, Replay):
        replays, manifest = (source,), {}
    elif isinstance(source, Results):
        replays, manifest = source.replays, source.manifest
    else:
        raise TypeError("source must be a Replay, Results, or results directory")
    trial_configs = manifest.get("trial_scenarios") or ()
    default_config = manifest.get("scenario")
    runs = []
    for replay in replays:
        if policy is not None and replay.policy != policy:
            continue
        if trial is not None and replay.index != trial:
            continue
        snapshots = replay.snapshots
        if not snapshots:
            continue

        first = snapshots[0]
        has_altitude = any(agent.z is not None for agent in first.agents)
        has_spatial_objects = any(len(position) == 4 for position in first.object_positions)
        spatial = has_altitude or has_spatial_objects
        times = tuple(snapshot.time_s for snapshot in snapshots)
        if not all(map(math.isfinite, times)) or any(start >= end for start, end in zip(times, times[1:])):
            raise ValueError("replay timestamps must be finite and strictly increasing")
        if spatial:
            dimension = 3
        else:
            dimension = 2
        if world is not None and world.dimension != dimension:
            raise ValueError("world dimension must match the recorded replay")

        config = default_config
        if 0 <= replay.index < len(trial_configs):
            config = trial_configs[replay.index]
        if world is not None:
            geometry = world
        else:
            geometry = _world_from_config(config, spatial)
        runs.append(_Run(replay, times, spatial, geometry))
    if not runs:
        raise ValueError("No recorded snapshots match this selection. Run the experiment with replay=True.")
    return tuple(runs)


def _world_from_config(config, spatial):
    if not config or not config.get("world"):
        return None
    if spatial:
        world_type = World3D
    else:
        world_type = World
    try:
        return world_type.from_dict(config["world"])
    except (TypeError, ValueError):
        return None  # custom geometry may only exist in the trace


class ReplayViewer:
    """Open a Replay, Results object, or exported directory in Matplotlib.

    Filter by policy or zero-based trial. Supply world to draw geometry for a
    standalone replay, then call show() to open the interactive window.
    """

    def __init__(self, source: Replay | Results | str | Path, *, policy: str | None = None,
                 trial: int | None = None, world: World | World3D | None = None):
        self._runs = _load_runs(source, policy, trial, world)
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise ImportError("Install Matplotlib to use the replay viewer (python -m pip install matplotlib).") from exc

        self._plt = plt
        with plt.style.context("default"):
            self.figure = plt.figure(figsize=(9, 6))
            self.figure.subplots_adjust(bottom=0.23)
            self._build_controls()
        manager = self.figure.canvas.manager
        manager.set_window_title("WaspNest Replay")
        # playback overrides matplotlib shortcuts
        self.figure.canvas.mpl_disconnect(manager.key_press_handler_id)

        self._timer = self.figure.canvas.new_timer(interval=33)
        self._timer.add_callback(self._advance)
        self.figure.canvas.mpl_connect("close_event", self._closed)
        self.figure.canvas.mpl_connect("key_press_event", self._key)
        self.figure.canvas.mpl_connect("scroll_event", self._scroll)
        self._scene = None
        self._playing = False
        self._speed = 1.0
        self.select(0)

    def _build_controls(self):
        from matplotlib.widgets import Button, Slider

        self._timeline = Slider(self.figure.add_axes((0.18, 0.135, 0.64, 0.025)), "Time (s)", 0.0, 1.0,
                                valinit=0.0)
        self._timeline.drawon = False
        self._timeline.on_changed(self._scrub)
        play_label = "Play"
        speed_label = "Speed 1×"
        controls = [
            (play_label, self._toggle),
            ("Previous", lambda _event: self._nudge(-1)),
            ("Next", lambda _event: self._nudge(1)),
            (speed_label, self._change_speed),
            ("Reset view", self._reset_view),
        ]
        if len(self._runs) > 1:
            controls.extend((("Prev run", lambda _event: self._browse(-1)),
                             ("Next run", lambda _event: self._browse(1))))
        width, gap = 0.094, 0.008
        row_width = len(controls)*width + (len(controls)-1)*gap
        left = (1.0-row_width)/2
        buttons = {}
        for index, (label, callback) in enumerate(controls):
            position = left + index*(width+gap)
            button = Button(self.figure.add_axes((position, 0.06, width, 0.045)), label)
            button.on_clicked(callback)
            buttons[label] = button
        self._buttons = list(buttons.values())
        self._play_button = buttons[play_label]
        self._speed_button = buttons[speed_label]

    @property
    def replay(self) -> Replay:
        return self._runs[self._index].replay

    @property
    def time_s(self) -> float:
        return self._time_s

    @property
    def playing(self) -> bool:
        return self._playing

    def select(self, index: int):
        """Select a zero-based run from the viewer's filtered sequence and rewind it."""
        if not 0 <= index < len(self._runs):
            raise IndexError("replay selection is out of range")
        self.pause()
        if self._scene is not None:
            self._scene.axes.remove()
        self._index = index
        run = self._runs[index]
        if run.spatial:
            scene_type = SpatialReplayScene
        else:
            scene_type = ReplayScene
        with self._plt.style.context("default"):
            self._scene = scene_type(self.figure, run.replay.snapshots, run.world)
            if run.spatial:
                dimension = '3D'
            else:
                dimension = '2D'
            title = f"{shorten(run.replay.policy, width=56)}, trial {run.replay.index} ({dimension})"
            self._scene.axes.set_title(title, parse_math=False, usetex=False)
            self._draw_legend()
        self._timeline.set_active(len(run.times) > 1)
        self.seek(run.times[0])

    def _draw_legend(self):
        from matplotlib.lines import Line2D

        agents, objects = self._scene.legend_entries()
        entries = [(artist, shorten(name, width=18)) for name, artist in agents[:6]]
        if len(agents) > 6:
            placeholder = Line2D([], [], linestyle="none")
            entries.append((placeholder, f"+{len(agents)-6} more agents"))
        if objects is not None:
            entries.append((objects, "Rescue objects"))
        if not entries:
            return
        handles, labels = zip(*entries)
        legend = self._scene.axes.legend(handles, labels, loc="upper right")
        for label in legend.get_texts():
            label.set_parse_math(False)
            label.set_usetex(False)

    def seek(self, time_s: float):
        """Jump to a simulation time, clamped to the available replay range."""
        if not math.isfinite(time_s):
            raise ValueError("time_s must be finite")
        times = self._runs[self._index].times
        start_time, end_time = times[0], times[-1]
        self._time_s = min(end_time, max(start_time, time_s))
        frame_index = bisect_right(times, self._time_s) - 1
        frame_fraction = 0.0
        if frame_index + 1 < len(times):
            frame_start = times[frame_index]
            frame_duration = times[frame_index+1] - frame_start
            frame_fraction = (self._time_s - frame_start) / frame_duration
        self._scene.update(frame_index, frame_fraction)

        duration = end_time - start_time
        if duration:
            progress = (self._time_s - start_time) / duration
        else:
            progress = 0.0
        self._timeline.eventson = False
        self._timeline.set_val(progress)
        self._timeline.valtext.set_text(f"{self._time_s:.2f} / {end_time:.2f}")
        self._timeline.eventson = True
        self.figure.canvas.draw_idle()

    def play(self):
        """Start playback from the current time or restart a finished run."""
        times = self._runs[self._index].times
        if self._playing or len(times) == 1:
            return
        if self._time_s >= times[-1]:
            self.seek(times[0])
        self._playing = True
        self._play_button.label.set_text("Pause")
        self._last_clock = perf_counter()
        self._timer.start()
        self.figure.canvas.draw_idle()

    def pause(self):
        """Pause playback at the current time."""
        self._playing = False
        self._timer.stop()
        self._play_button.label.set_text("Play")
        self.figure.canvas.draw_idle()

    def show(self, *, block: bool = True):
        """Show the viewer using the active interactive Matplotlib backend."""
        self._plt.show(block=block)

    def _advance(self):
        now = perf_counter()
        elapsed = now - self._last_clock
        self.seek(self._time_s + self._speed*elapsed)
        self._last_clock = now
        if self._time_s >= self._runs[self._index].times[-1]:
            self.pause()

    def _scrub(self, progress):
        self.pause()
        times = self._runs[self._index].times
        self.seek(times[0] + progress*(times[-1]-times[0]))

    def _nudge(self, direction):
        self.pause()
        times = self._runs[self._index].times
        if direction < 0:
            index = bisect_left(times, self._time_s) - 1
        else:
            index = bisect_right(times, self._time_s)
        index = max(0, min(len(times)-1, index))
        self.seek(times[index])

    def _browse(self, direction):
        self.select((self._index + direction) % len(self._runs))

    def _toggle(self, _event):
        if self._playing:
            self.pause()
        else:
            self.play()

    def _change_speed(self, _event):
        self._speed = SPEEDS[(SPEEDS.index(self._speed)+1) % len(SPEEDS)]
        self._speed_button.label.set_text(f"Speed {self._speed:g}×")
        self.figure.canvas.draw_idle()

    def _reset_view(self, _event):
        self._scene.reset_view()
        self.figure.canvas.draw_idle()

    def _scroll(self, event):
        if event.inaxes is self._scene.axes and event.step:
            self._scene.zoom(0.85**max(-5, min(5, event.step)))
            self.figure.canvas.draw_idle()

    def _key(self, event):
        if event.key == " ":
            self._toggle(event)
        elif event.key in ("left", "right"):
            self._nudge(-1 if event.key == "left" else 1)
        elif event.key == "home":
            self._reset_view(event)
        else:
            from matplotlib.backend_bases import key_press_handler

            key_press_handler(event)

    def _closed(self, _event):
        self._playing = False
        self._timer.stop()


def _demo(spatial):
    terrain = TerrainGrid(((2, 1, 0, 1), (0, 6, 4, 2), (0, 3, 6, 1), (1, 1, 2, 1)))
    if spatial:
        world = World3D(100, 76, 40, (BoxObstacle(43, 32, 0, 57, 44, 13),), terrain)
    else:
        world = World(100, 76, (RectangleObstacle(43, 32, 57, 44),), terrain)
    ids = ("Kestrel", "Lark", "Swift")

    def position(i, time_s):
        angle = i*math.tau/3 + time_s*(0.32 + 0.035*i)
        x, y = 50 + (28-3*i)*math.cos(angle), 38 + (24-2*i)*math.sin(angle)
        z = 12 + 6*i + 4*math.sin(angle*1.65+i)
        return x, y, z

    agents = []
    for i, id_ in enumerate(ids):
        x, y, z = position(i, 0)
        altitude = z if spatial else None
        agents.append(AgentState(id_, x, y, z=altitude))
    first_altitude = 8 if spatial else None
    second_altitude = 17 if spatial else None
    objects = (
        RescueObject("subject-1", 30, 43, vx=0.8, z=first_altitude),
        RescueObject("subject-2", 72, 32, z=second_altitude),
    )
    scenario = Scenario(world, tuple(agents), objects, dt=0.4, steps=75, max_speed=18, max_turn_rate=7,
                        stop_on_all_found=False)

    def orbit(id_, rng):
        i = ids.index(id_)

        def move(obs):
            a = obs.self_state
            x, y, z = position(i, obs.time_s + obs.dt)
            dx, dy = x-a.x, y-a.y
            if spatial:
                dz = z - a.z
            else:
                dz = 0.0
            heading = math.atan2(dy, dx)
            if spatial:
                pitch = math.atan2(dz, math.hypot(dx, dy))
            else:
                pitch = None
            return Action(speed=math.hypot(dx, dy, dz)/obs.dt, heading=heading, pitch=pitch)

        return move

    return Experiment(scenario, {"Search pattern": orbit}).run(replay=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Play back recorded 2D or 3D WaspNest runs.")
    parser.add_argument("results", nargs="?", type=Path, help="directory written by Results.export")
    parser.add_argument("--demo", choices=("2d", "3d"), help="open a built-in demo")
    parser.add_argument("--policy", help="filter by policy name")
    parser.add_argument("--trial", type=int, help="filter by zero-based trial number")
    parser.add_argument("--play", action="store_true", help="start playback immediately")
    args = parser.parse_args(argv)
    if (args.results is None) == (args.demo is None):
        parser.error("provide a results directory or use --demo 2d / --demo 3d")
    try:
        if args.demo:
            source = _demo(args.demo == '3d')
        else:
            source = args.results
        viewer = ReplayViewer(source, policy=args.policy, trial=args.trial)
    except (OSError, ValueError, ImportError) as exc:
        parser.error(str(exc))
    if args.play or args.demo:
        viewer.play()
    viewer.show()


if __name__ == "__main__":
    main()
