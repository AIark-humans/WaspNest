"""Summarize paired SPACE trials and plot the coverage–contact tradeoff."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from scipy.stats import t, ttest_rel

from space_coverage_benchmark import METHODS, read_reference, reveal, trial_key


LABELS = dict(frontier="Nearest frontier", mmpf="MMPF", alloc="MinPos", flow="Lane", stig="SPACE")
COLORS = dict(frontier="#555555", mmpf="#9467bd", alloc="#d17b0f", flow="#267cbb", stig="#14936f")


def load_matched(reference, path):
    if path is None:
        return {}
    result = {}
    for row in read_reference(path):
        key = trial_key(row)
        source = reference[key]
        for field in ("coverage", "Tcover", "contacts_r_100"):
            if float(row[f"argos_{field}"]) != float(source[field]):
                raise ValueError(f"Published {field} does not match for {key}")
        succeeded = bool(row["Tcover"])
        if succeeded != (float(row["coverage"]) >= 0.95):
            raise ValueError(f"Invalid threshold status for {key}")
        if succeeded and int(row["ticks"]) != int(row["Tcover"]):
            raise ValueError(f"Coverage time does not match stop tick for {key}")
        result[key] = row
    return result


def samples(table, keys, field):
    return np.array([float(table[key][field]) for key in keys])


def interval(values):
    if len(values) < 2:
        return None
    return float(t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))


def standard_error(values):
    return float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0


def write_csv(path, records):
    if not records:
        return
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def group_statistics(dataset, reference, matched):
    groups = defaultdict(list)
    for key in sorted(reference):
        _, method, count, _ = key
        groups[count, method].append(key)
    for (count, method), keys in sorted(groups.items()):
        common = sorted(set(keys) & matched.keys())
        for simulator, table, selection in (("ARGoS", reference, keys),
                                             ("ARGoS (matched)", reference, common),
                                             ("WaspNest", matched, common)):
            if not selection:
                continue
            ticks = samples(table, selection, "ticks")
            contacts = samples(table, selection, "contacts_r_100")
            yield {
                "dataset": dataset, "N": count, "method": method, "simulator": simulator,
                "runs": len(selection), "published_runs": len(keys),
                "reached_95": int(np.count_nonzero(samples(table, selection, "coverage") >= 0.95)),
                "mean_ticks_including_cap": ticks.mean(), "time_95ci_half_width": interval(ticks),
                "time_standard_error": standard_error(ticks),
                "mean_contacts": contacts.mean(), "contacts_95ci_half_width": interval(contacts),
                "contacts_standard_error": standard_error(contacts),
                "mean_path_per_area": samples(table, selection, "path_per_area").mean(),
                "mean_congestion": samples(table, selection, "congestion").mean(),
                "mean_throughput": samples(table, selection, "throughput").mean(),
            }


def method_comparisons(dataset, table, source):
    for count in sorted({key[2] for key in table}):
        pairs = sorted({(map_id, seed) for map_id, _, n, seed in table if n == count
                        and all((map_id, method, n, seed) in table for method in METHODS)})
        if not pairs:
            continue
        keys = {method: [(m, method, count, seed) for m, seed in pairs] for method in METHODS}
        time = {m: samples(table, k, "ticks").mean() for m, k in keys.items()}
        contacts = {m: samples(table, k, "contacts_r_100") for m, k in keys.items()}
        space, frontier = contacts["stig"], contacts["frontier"]
        path = {m: samples(table, k, "path_per_area").mean() for m, k in keys.items()}
        dominators = [m for m in METHODS if m != "stig" and time[m] <= time["stig"]
                      and contacts[m].mean() <= space.mean()
                      and (time[m] < time["stig"] or contacts[m].mean() < space.mean())]
        yield {
            "dataset": dataset, "simulator": source, "N": count, "paired_map_seeds": len(pairs),
            "space_time": time["stig"], "frontier_time": time["frontier"],
            "space_time_change_pct": 100 * (time["stig"] / time["frontier"] - 1),
            "space_contacts": space.mean(), "frontier_contacts": frontier.mean(),
            "frontier_to_space_contacts": frontier.mean() / space.mean() if space.mean() else None,
            "mmpf_to_space_contacts": contacts["mmpf"].mean() / space.mean() if space.mean() else None,
            "space_path_per_area_change_pct": 100 * (path["stig"] / path["frontier"] - 1),
            "space_le_frontier_contacts_pct": 100 * np.mean(space <= frontier),
            "paired_p_value": ttest_rel(frontier, space).pvalue if len(pairs) > 1 and np.any(frontier != space) else None,
            "space_dominated_by": ",".join(dominators),
            "lowest_contact_method": min(METHODS, key=lambda m: contacts[m].mean()),
            "fastest_method": min(METHODS, key=time.get),
        }


def paired_errors(dataset, reference, matched):
    groups = defaultdict(list)
    for key in sorted(matched):
        _, method, count, _ = key
        groups[count, method].append(key)
    for (count, method), keys in sorted(groups.items()):
        complete = [key for key in keys if float(reference[key]["coverage"]) >= .95 and matched[key]["Tcover"]]
        time_delta = samples(matched, complete, "ticks") - samples(reference, complete, "ticks")
        contact_delta = samples(matched, keys, "contacts_r_100") - samples(reference, keys, "contacts_r_100")
        yield {
            "dataset": dataset, "N": count, "method": method, "paired_trials": len(keys),
            "paired_completions": len(complete),
            "mean_time_delta_on_completions": time_delta.mean() if complete else None,
            "time_delta_95ci_half_width": interval(time_delta),
            "median_abs_time_delta_on_completions": np.median(np.abs(time_delta)) if complete else None,
            "mean_abs_time_delta_on_completions": np.abs(time_delta).mean() if complete else None,
            "mean_contact_delta": contact_delta.mean(),
            "contact_delta_95ci_half_width": interval(contact_delta),
            "mean_abs_contact_delta": np.abs(contact_delta).mean(),
        }


def plot_tradeoff(path, datasets, statistics):
    fig, axes = plt.subplots(2, len(datasets), figsize=(6.2 * len(datasets), 9), squeeze=False,
                             layout="constrained", sharex="col", sharey="col")
    fig.suptitle("Safety and coverage time by swarm size · bars show one standard error")
    for col, dataset in enumerate(datasets):
        for row, source in enumerate(("ARGoS", "WaspNest")):
            ax = axes[row, col]
            records = [r for r in statistics if r["dataset"] == dataset and r["simulator"] == source]
            ax.set_title(f"{dataset} · {source}")
            ax.set_xlabel("Mean ticks to 95% coverage or cap")
            ax.set_ylabel("Contacts per robot per 100 ticks")
            ax.set_yscale("symlog", linthresh=0.002)
            ax.grid(alpha=.23)
            for method in METHODS:
                points = [r for r in records if r["method"] == method and r["N"] >= 32]
                if not points:
                    continue
                ax.errorbar([r["mean_ticks_including_cap"] for r in points], [r["mean_contacts"] for r in points],
                            xerr=[r["time_standard_error"] for r in points],
                            yerr=[r["contacts_standard_error"] for r in points],
                            marker="o", lw=1.4, ms=4, alpha=.82, color=COLORS[method], label=LABELS[method])
                largest = points[-1]
                ax.annotate(str(largest["N"]), (largest["mean_ticks_including_cap"], largest["mean_contacts"]),
                            xytext=(5, 2), textcoords="offset points", fontsize=7, color=COLORS[method])
            if records:
                ax.legend(loc="best", fontsize=8)
                if any(r["runs"] < r["published_runs"] for r in records):
                    ax.set_title(f"{dataset} · {source} (partial sweep)")
            else:
                ax.text(.5, .5, "No WaspNest trials available", transform=ax.transAxes, ha="center")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_trajectories(path, trace_dir, map_id, ticks):
    fig, axes = plt.subplots(len(METHODS), len(ticks), figsize=(2.5 * len(ticks), 2.25 * len(METHODS)),
                             squeeze=False, layout="constrained")
    fig.suptitle(f"WaspNest trajectories · {map_id} · 256 robots · seed 1")
    for row, method in enumerate(METHODS):
        with np.load(trace_dir / f"{map_id}-{method}-256-1.npz") as trace:
            xy, walls, truth = trace["xy"], trace["walls"], trace["truth"]
            cell, radius = float(trace["cell"]), float(trace["radius"])
        grid = np.full_like(truth, -1)
        fields = np.zeros(truth.shape, dtype=np.float32)
        density = fields.copy()
        eligible = np.ones(truth.shape, dtype=np.bool_)
        poses = np.zeros((xy.shape[1], 3))
        previous = 0
        for col, tick in enumerate(ticks):
            ax = axes[row, col]
            end = min(tick, len(xy) - 1)
            for sample in xy[previous:end]:
                poses[:, :2] = sample
                reveal(grid, truth, eligible, fields, density, poses, cell, radius, 0.0, 0.0)
            previous = end
            states = np.where(walls, 2, np.where(grid == 0, 1, 0))
            side = len(walls) * cell
            ax.imshow(states, cmap=ListedColormap(["#d8dee2", "#fbfbfb", "#263641"]), vmin=0, vmax=2,
                      extent=(0, side, 0, side), origin="lower", interpolation="nearest")
            line = xy[:end + 1:4]
            ax.plot(line[:, :, 0], line[:, :, 1], color=COLORS[method], alpha=.15, lw=.45)
            ax.scatter(xy[end, :, 0], xy[end, :, 1], s=.55, color=COLORS[method], alpha=.45)
            ax.set(xticks=[], yticks=[], xlim=(0, side), ylim=(0, side))
            if row == 0:
                ax.set_title(f"Tick {tick:,}")
            if col == 0:
                ax.set_ylabel(LABELS[method])
            if end < tick:
                ax.text(.98, .03, f"Finished at {end:,}", transform=ax.transAxes, ha="right", fontsize=7)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", nargs=3, action="append", metavar=("NAME", "REFERENCE", "MATCHED"),
                        help="Use a dash for MATCHED if WaspNest results are unavailable")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--trace-map")
    parser.add_argument("--trace-ticks", nargs="+", type=int, default=(700, 1400, 2100, 2800, 3600))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    statistics, comparisons, errors = [], [], []
    for dataset, reference_file, matched_file in args.dataset or []:
        reference = {trial_key(row): row for row in read_reference(Path(reference_file))}
        matched = load_matched(reference, Path(matched_file) if matched_file != "-" else None)
        statistics.extend(group_statistics(dataset, reference, matched))
        comparisons.extend(method_comparisons(dataset, reference, "ARGoS"))
        comparisons.extend(method_comparisons(dataset, {key: reference[key] for key in matched}, "ARGoS (matched)"))
        comparisons.extend(method_comparisons(dataset, matched, "WaspNest"))
        errors.extend(paired_errors(dataset, reference, matched))
        print(f"{dataset}: {len(matched):,} of {len(reference):,} matched trials")
    if statistics:
        write_csv(args.output_dir / "space-metric-summary.csv", statistics)
        write_csv(args.output_dir / "space-method-comparisons.csv", comparisons)
        write_csv(args.output_dir / "space-paired-errors.csv", errors)
        plot_tradeoff(args.output_dir / "space-pareto.png", [d[0] for d in args.dataset], statistics)
    if args.trace_dir:
        if not args.trace_map:
            parser.error("provide --trace-map with --trace-dir")
        plot_trajectories(args.output_dir / f"space-trajectories-{args.trace_map}.png", args.trace_dir,
                          args.trace_map, sorted(args.trace_ticks))


if __name__ == "__main__":
    main()
