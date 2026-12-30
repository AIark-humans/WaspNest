"""Associate evaluator fixes with time-aligned object truth."""
import math

from ._geometry import coordinates, interpolate


class FixHistory:
    """Collect consecutive snapshots so a fix can refer to an earlier tick."""

    def __init__(self, dt):
        self.dt = dt
        self.positions_by_step = {}

    def matches(self, previous, current, *, interpolate_truth=True):
        """Yield (distance, object ID) for each fix, or None in an empty world.

        Call on every tick to retain truth for measurements reported later.
        Distance ties go to the object with the lowest ID.
        """
        self.positions_by_step[previous.step] = previous.object_positions
        self.positions_by_step[current.step] = current.object_positions
        for _, fix in current.fixes:
            measurement_step = fix.time_s / self.dt
            nearest_step = round(measurement_step)
            if interpolate_truth:
                object_positions = self._interpolated_positions(measurement_step, nearest_step)
            else:
                # Ungated fix_error retains the original nearest-tick scoring.
                object_positions = self.positions_by_step.get(nearest_step) or current.object_positions

            fix_position = coordinates(fix)
            distances = (
                (math.dist(fix_position, position), object_id)
                for object_id, *position in object_positions
            )
            yield min(distances, default=None)

    def _interpolated_positions(self, measurement_step, nearest_step):
        # A timestamp computed as step * dt can be slightly off after division.
        if math.isclose(measurement_step, nearest_step, abs_tol=1e-12, rel_tol=0.0):
            return self.positions_by_step[nearest_step]

        start_step = math.floor(measurement_step)
        fraction = measurement_step - start_step
        start_positions = self.positions_by_step[start_step]
        end_positions = self.positions_by_step[start_step + 1]
        # Object rows retain scenario order in every snapshot.
        return (
            (start[0], *interpolate(start[1:], end[1:], fraction))
            for start, end in zip(start_positions, end_positions, strict=True)
        )
