"""Plot a tutorial's CSV with the standard library; writes trajectory.svg."""
import argparse
import csv
from collections import defaultdict
from html import escape
import json
import math
from pathlib import Path


def plot(directory):
    # Read the poses saved by the tutorial and the settings used to produce them.
    with (directory / "trajectory.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))

    # Organize the same data two ways: by particle for the paths and by time
    # step for the metric we plot at the bottom.
    histories = defaultdict(list)
    snapshots = defaultdict(list)
    for row in rows:
        histories[row["agent"]].append(row)
        snapshots[int(row["step"])].append(row)

    # 3D trajectories need a second projection to show the vertical motion.
    is_spatial = bool(rows[0]["z_m"])
    panels = [("x_m", "y_m", "Top view (x-y)")]
    if is_spatial:
        panels.append(("x_m", "z_m", "Side view (x-z)"))

    # An SVG is just text describing shapes, so we don't need matplotlib.
    # Start with the canvas, title, and a short legend.
    colors = ("#0984a6", "#b14f24", "#5c659d", "#2b8267", "#c15372", "#8b7d18")
    width = 960
    height = 650
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<g font-family="system-ui,sans-serif" fill="#172533">',
        f'<text x="30" y="38" font-size="20" font-weight="bold">{escape(summary["model"])}</text>',
        f'<text x="30" y="62" font-size="13">Seed {summary["seed"]}; WaspNest {escape(summary["waspnest_version"])}</text>',
        '<text x="30" y="83" font-size="12">Open circles: start. Filled circles: end. Lines: particle histories.</text>',
    ]

    panel_width = 910/len(panels)
    for index, (x_key, y_key, label) in enumerate(panels):
        # Find the bounding square of the trajectory. Keeping both axes at
        # the same scale prevents the plot from stretching the geometry.
        left, top = 48+index*panel_width, 115
        plot_width, plot_height = panel_width-65, 305
        x_values = [float(row[x_key]) for row in rows]
        y_values = [float(row[y_key]) for row in rows]
        span = max(max(x_values)-min(x_values), max(y_values)-min(y_values), 1.0) * 1.10
        center_x = (min(x_values)+max(x_values))/2
        center_y = (min(y_values)+max(y_values))/2
        scale = min(plot_width, plot_height)/span

        def project(row):
            # SVG's y coordinate grows downward, so flip the vertical axis.
            return (
                left+plot_width/2+(float(row[x_key])-center_x)*scale,
                top+plot_height/2-(float(row[y_key])-center_y)*scale,
            )

        svg.extend([
            f'<text x="{left}" y="{top-8}" font-size="14" font-weight="bold">{label}</text>',
            f'<rect x="{left}" y="{top}" width="{plot_width}" height="{plot_height}" fill="#f7f9fa" stroke="#d1dbe1"/>',
        ])

        # Draw one path per particle. Open and filled circles make it easy
        # to tell where each particle started and finished.
        for index, states in enumerate(histories.values()):
            color = colors[index%len(colors)]
            points = [project(row) for row in states]
            coordinates = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
            svg.append(f'<polyline points="{coordinates}" fill="none" stroke="{color}" stroke-width="1.1" opacity=".6"/>')
            start = points[0]
            end = points[-1]
            svg.append(f'<circle cx="{start[0]:.2f}" cy="{start[1]:.2f}" r="3" fill="white" stroke="{color}"/>')
            svg.append(f'<circle cx="{end[0]:.2f}" cy="{end[1]:.2f}" r="3" fill="{color}"/>')
        svg.append(f'<text x="{left}" y="{top+plot_height+18}" font-size="11">Scale: {min(plot_width,plot_height)/scale:.1f} m across shorter axis</text>')

    # Calculate the metric from the saved poses rather than reading a hardcoded
    # number. Olfati-Saber uses spacing error; the others use polarization.
    values = []
    use_spacing_error = "desired_spacing_m" in summary
    for step, states in sorted(snapshots.items()):
        if use_spacing_error:
            errors = []
            for agent in states:
                nearest_distance = min(
                    math.hypot(float(agent["x_m"])-float(other["x_m"]),
                               float(agent["y_m"])-float(other["y_m"]))
                    for other in states if other["agent"] != agent["agent"]
                )
                errors.append(abs(nearest_distance-summary["desired_spacing_m"]))
            value = sum(errors)/len(errors)
        else:
            directions = []
            for row in states:
                pitch = float(row["pitch_rad"])
                heading = float(row["heading_rad"])
                directions.append((
                    math.cos(pitch)*math.cos(heading),
                    math.cos(pitch)*math.sin(heading),
                    math.sin(pitch),
                ))
            # Just like the tutorial, take the magnitude of the mean direction.
            value = math.sqrt(sum(
                (sum(direction[axis] for direction in directions)/len(states))**2
                for axis in range(3)
            ))
        values.append((step, value))

    # Draw the metric curve against step number. Polarization always lies
    # between 0 and 1; spacing error gets a vertical scale based on the data.
    left, top, plot_width, plot_height = 58, 486, 850, 115
    y_max = max(0.01, max(value for _, value in values))*1.05 if use_spacing_error else 1
    label = ("Mean nearest-neighbor spacing error (m)" if use_spacing_error
             else "Polarization (0 = disordered; 1 = aligned)")
    svg.extend([
        f'<text x="{left}" y="{top-12}" font-size="14" font-weight="bold">{label}</text>',
        f'<rect x="{left}" y="{top}" width="{plot_width}" height="{plot_height}" fill="#f7f9fa" stroke="#d1dbe1"/>',
        f'<text x="10" y="{top+4}" font-size="11">{y_max:.2f}</text>',
        f'<text x="30" y="{top+plot_height}" font-size="11">0</text>',
    ])

    max_step = max(step for step, _ in values) or 1
    coordinates = " ".join(
        f"{left+step/max_step*plot_width:.2f},{top+plot_height-value/y_max*plot_height:.2f}"
        for step, value in values
    )
    svg.append(f'<polyline points="{coordinates}" fill="none" stroke="#0984a6" stroke-width="2"/>')
    svg.append(f'<text x="{left}" y="{top+plot_height+18}" font-size="11">Step 0</text><text x="{left+plot_width-50}" y="{top+plot_height+18}" font-size="11">{max_step}</text>')
    svg.append('</g></svg>')

    # Save a portable image beside the CSV and JSON.
    output = directory / "trajectory.svg"
    output.write_text("\n".join(svg), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    plot(args.directory)

