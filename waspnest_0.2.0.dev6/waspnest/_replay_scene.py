"""Matplotlib scenes for the replay viewer's planar and spatial projections."""
from itertools import cycle
import math

from ._geometry import coordinates, direction, interpolate, wrap


def _box_faces(box):
    bounds = ((box.min_x, box.max_x), (box.min_y, box.max_y), (box.min_z, box.max_z))
    corner_order = ((0, 0), (0, 1), (1, 1), (1, 0))
    for fixed_axis, fixed_bounds in enumerate(bounds):
        first_axis, second_axis = (axis for axis in range(3) if axis != fixed_axis)
        for fixed_value in fixed_bounds:
            face = []
            for first_corner, second_corner in corner_order:
                point = [fixed_value] * 3
                point[first_axis] = bounds[first_axis][first_corner]
                point[second_axis] = bounds[second_axis][second_corner]
                face.append(point)
            yield face


class ReplayScene:
    """Shared tracking artists, with a projection supplied by the subclass."""
    projection = None
    labels = ("X (m)", "Y (m)")

    def __init__(self, figure, snapshots, world):
        from matplotlib import rcParams

        self.axes = figure.add_subplot(projection=self.projection)
        self.agents = []
        for snapshot in snapshots:
            agent_frame = {agent.id: agent for agent in snapshot.agents}
            self.agents.append(agent_frame)

        self.objects = []
        for snapshot in snapshots:
            object_frame = {}
            for row in snapshot.object_positions:
                object_id = row[0]
                position = row[1:]
                object_frame[object_id] = position
            self.objects.append(object_frame)

        agent_ids = set()
        for agent_frame in self.agents:
            agent_ids.update(agent_frame)
        all_agents = sorted(agent_ids)

        object_ids = set()
        for object_frame in self.objects:
            object_ids.update(object_frame)
        all_objects = sorted(object_ids)
        self.bounds = self._bounds(world)
        span = max(high - low for low, high in self.bounds)
        self.heading_length = span * 0.042
        self._style_axes()
        if world is not None:
            self._draw_world(world)
        self.reset_view()
        self._trail = {}
        self._heading = {}
        self._agents = {}
        self._objects = {}
        colors = cycle(rcParams["axes.prop_cycle"].by_key()["color"])
        for agent, color in zip(all_agents, colors):
            self._trail[agent] = self._line(color=color, alpha=0.65, zorder=4)
            self._heading[agent] = self._line(color=color, zorder=6)
            self._agents[agent] = self._line(color=color, marker="o", linestyle="none", zorder=7)
        for obj in all_objects:
            self._objects[obj] = self._line(color="black", marker="D", markersize=5.5, linestyle="none",
                                            markerfacecolor="white", zorder=7)

    def legend_entries(self):
        agents = tuple(self._agents.items())
        objects = next(iter(self._objects.values()), None)
        return agents, objects

    def _line(self, **style):
        return self.axes.plot(*(() for _ in self.labels), **style)[0]

    def _bounds(self, world):
        points = []
        for frame in self.agents:
            for agent in frame.values():
                points.append(coordinates(agent))
        for frame in self.objects:
            points.extend(frame.values())
        if world is not None:
            points.extend(self._world_corners(world))
        if not points:
            points.append((0.0,) * len(self.labels))
        bounds = []
        for axis in zip(*points, strict=True):
            low, high = min(axis), max(axis)
            if low != high:
                padding = 0.035 * (high - low)
            else:
                padding = 1.0
            bounds.append((low-padding, high+padding))
        return tuple(bounds)

    def _world_corners(self, world):
        return (0.0, 0.0), (world.width, world.height)

    def _style_axes(self):
        ax = self.axes
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(self.labels[0])
        ax.set_ylabel(self.labels[1])

    def _draw_world(self, world):
        from matplotlib.patches import Rectangle

        if world.terrain is not None:
            elevations = world.terrain.elevations_m
            row_count = len(elevations)
            column_count = len(elevations[0])
            half_column = world.width/(column_count-1)/2
            half_row = world.height/(row_count-1)/2
            # outer samples sit at the world edges
            extent = (-half_column, world.width+half_column, -half_row, world.height+half_row)
            terrain = self.axes.imshow(elevations, origin="lower", interpolation="bilinear", cmap="Greys",
                                       alpha=0.18, extent=extent, zorder=0)
            terrain.set_clip_path(Rectangle((0, 0), world.width, world.height, transform=self.axes.transData))
        self.axes.add_patch(Rectangle((0, 0), world.width, world.height, fill=False,
                                      edgecolor="0.45", linewidth=0.8))
        for box in world.obstacles:
            self.axes.add_patch(Rectangle((box.min_x, box.min_y), box.max_x-box.min_x, box.max_y-box.min_y,
                                          facecolor="0.87", edgecolor="0.4", linewidth=0.9, zorder=2))

    def reset_view(self):
        self.axes.set_xlim(*self.bounds[0])
        self.axes.set_ylim(*self.bounds[1])

    def zoom(self, factor):
        self.axes.set_xlim(*self._zoom_limits(self.axes.get_xlim(), factor))
        self.axes.set_ylim(*self._zoom_limits(self.axes.get_ylim(), factor))

    @staticmethod
    def _zoom_limits(bounds, factor):
        low, high = bounds
        center = (low+high)/2
        radius = (high-low)*factor/2
        return center-radius, center+radius

    def _set_path(self, artist, points):
        if points:
            (x, y) = zip(*points)
        else:
            (x, y) = ((), ())
        artist.set_data(x, y)

    def _forward(self, heading, pitch):
        return math.cos(heading), math.sin(heading)

    def update(self, index, fraction):
        next_index = min(index + 1, len(self.agents)-1)
        self._update_agents(index, next_index, fraction)
        self._update_objects(index, next_index, fraction)

    def _update_agents(self, index, next_index, fraction):
        before, after = self.agents[index], self.agents[next_index]
        history = self.agents[max(0, index-14):index+1]
        for agent_id, marker in self._agents.items():
            pose = before.get(agent_id)
            if pose is None:
                for artist in (marker, self._heading[agent_id], self._trail[agent_id]):
                    self._set_path(artist, ())
                continue

            following = after.get(agent_id, pose)
            point = interpolate(coordinates(pose), coordinates(following), fraction)
            heading = pose.heading + fraction*wrap(following.heading-pose.heading)
            pitch = pose.pitch + fraction*(following.pitch-pose.pitch)
            forward = self._forward(heading, pitch)
            tip = tuple(value + self.heading_length*axis for value, axis in zip(point, forward))
            trail = []
            for frame in history:
                if agent_id in frame:
                    trail.append(coordinates(frame[agent_id]))
            trail.append(point)
            self._set_path(self._trail[agent_id], trail)
            self._set_path(self._heading[agent_id], (point, tip))
            self._set_path(marker, (point,))

    def _update_objects(self, index, next_index, fraction):
        before, after = self.objects[index], self.objects[next_index]
        for object_id, marker in self._objects.items():
            start = before.get(object_id)
            if start is None:
                self._set_path(marker, ())
                continue
            end = after.get(object_id, start)
            point = interpolate(start, end, fraction)
            self._set_path(marker, (point,))


class SpatialReplayScene(ReplayScene):
    projection = "3d"
    labels = (*ReplayScene.labels, "Z (m)")

    def _world_corners(self, world):
        return (0.0, 0.0, world.min_z), (world.width, world.height, world.max_z)

    def _style_axes(self):
        self.axes.set_xlabel(self.labels[0])
        self.axes.set_ylabel(self.labels[1])
        self.axes.set_zlabel(self.labels[2])

    def _draw_world(self, world):
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        if world.terrain is not None:
            import numpy as np

            elevations = np.asarray(world.terrain.elevations_m)
            rows, columns = elevations.shape
            x, y = np.meshgrid(np.linspace(0, world.width, columns), np.linspace(0, world.height, rows))
            self.axes.plot_surface(x, y, elevations, color="0.75", alpha=0.33, linewidth=0)
        for box in world.obstacles:
            faces = list(_box_faces(box))
            collection = Poly3DCollection(faces, facecolors="0.85", edgecolors="0.25", linewidths=0.8, alpha=0.55)
            self.axes.add_collection3d(collection)
        width, height, floor = world.width, world.height, world.min_z
        outline = ((0, 0, floor), (0, height, floor), (width, height, floor), (width, 0, floor), (0, 0, floor))
        self.axes.plot(*zip(*outline), color="0.45", linewidth=0.8)

    def reset_view(self):
        super().reset_view()
        self.axes.set_zlim(*self.bounds[2])
        self.axes.set_box_aspect(tuple(high-low for low, high in self.bounds), zoom=1.2)
        self.axes.view_init(elev=self.axes.initial_elev, azim=self.axes.initial_azim)

    def zoom(self, factor):
        super().zoom(factor)
        self.axes.set_zlim(*self._zoom_limits(self.axes.get_zlim(), factor))

    def _set_path(self, artist, points):
        if points:
            (x, y, z) = zip(*points)
        else:
            (x, y, z) = ((), (), ())
        artist.set_data_3d(x, y, z)

    def _forward(self, heading, pitch):
        return direction(heading, pitch)
