"""Standard summaries and dependency-free SVG output for inspection."""
import math
from pathlib import Path
from random import Random
from statistics import mean
from typing import Literal
from xml.sax.saxutils import escape

from ._util import is_int
from .experiment import Results

_ErrorMode = Literal["include", "exclude", "raise"]


def _wilson(hits, n):
    """Two-sided 95% Wilson interval for a nonempty sample."""
    z = 1.959963984540054
    rate = hits / n
    normalizer = 1 + z*z/n
    center = (rate + z*z/(2*n))/normalizer
    margin = z*math.sqrt(rate*(1-rate)/n + z*z/(4*n*n))/normalizer
    return max(0.0, center-margin), min(1.0, center+margin)


def summarize(results: Results) -> dict:
    """Summarize trial outcomes by policy. Wilson intervals assume independent trials."""
    output = {}
    for name in results.manifest["policies"]:
        rows = []
        successes = []
        first_detections = []
        completions = []
        valid_trials = []
        for trial in results.trials:
            if trial.policy != name:
                continue
            rows.append(trial)
            if trial.success:
                successes.append(trial)
                if trial.first_detection_s is not None:
                    first_detections.append(trial.first_detection_s)
            if trial.first_success_s is not None:
                completions.append(trial.first_success_s)
            if trial.error_type is None:
                valid_trials.append(trial)

        trial_count = len(rows)
        success_count = len(successes)
        valid_count = len(valid_trials)
        error_count = trial_count - valid_count
        valid_success_rate = None
        if valid_count:
            valid_success_rate = sum(trial.success for trial in valid_trials) / valid_count
        output[name] = {
            "trials": trial_count,
            "successes": success_count,
            "success_rate": success_count/trial_count,
            "valid_trials": valid_count,
            "success_rate_excluding_errors": valid_success_rate,
            "success_wilson_95": _wilson(success_count, trial_count),
            "mean_elapsed_s_all": mean(t.elapsed_s for t in rows),
            "mean_first_detection_s_given_mission_success": mean(first_detections) if first_detections else None,
            "mean_sensor_seconds_all": mean(t.sensor_seconds for t in rows),
            "mean_contact_count_all": mean(t.contact_count for t in rows),
            "mean_messages_received_all": mean(t.received_count for t in rows),
            "mean_false_alarms_all": mean(t.false_alarm_count for t in rows),
            "errors": error_count,
            "error_rate": error_count/trial_count,
            "first_success_observed": len(completions),
            "mean_first_success_s_when_observed": mean(completions) if completions else None,
        }
        if results.manifest.get("metrics"):
            output[name]["metrics"] = {}
            for key in results.manifest["metrics"]:
                values = [t.metrics[key] for t in rows if t.metrics[key] is not None]
                output[name]["metrics"][key] = {
                    "count": len(values), "missing": trial_count - len(values),
                    "mean": mean(values) if values else None,
                }
    return output


def _keep_trials(trials, errors):
    """Apply the error mode to a whole matched pair or a single trial."""
    if all(trial.error_type is None for trial in trials):
        return True
    if errors == "raise":
        raise ValueError("recorded trial errors found; choose errors='include' or 'exclude'")
    return errors == "include"


def _validate_error_mode(errors):
    if errors not in ("include", "exclude", "raise"):
        raise ValueError("errors must be 'include', 'exclude' or 'raise'")


def _matched_pairs(results, a, b, errors):
    _validate_error_mode(errors)
    left = {}
    right = {}
    for trial in results.trials:
        key = (trial.index, trial.seed)
        if trial.policy == a:
            left[key] = trial
        if trial.policy == b:
            right[key] = trial
    if a == b or not left or left.keys() != right.keys():
        raise ValueError("select two distinct policies with the same trial indices and seeds")
    # validate pairs before excluding errors
    pairs = []
    for key in sorted(left):
        pair = (left[key], right[key])
        if _keep_trials(pair, errors):
            pairs.append(pair)
    return pairs


def paired_difference(results: Results, a: str, b: str, *, field: str = "success",
                      resamples: int = 2000, seed: int = 0, errors: _ErrorMode = "raise") -> dict:
    """Bootstrap the A-minus-B mean over matched indices and seeds.

    Recorded errors raise by default. 'include' uses recorded values and
    'exclude' drops both rows in an affected pair. Fewer than two pairs have
    no interval. Zero pairs also have no mean.
    """
    custom = field.startswith("metrics.") and field[8:] in results.manifest.get("metrics", {})
    if a == b or not is_int(resamples) or resamples < 100 or (not custom and field not in {
            "success", "sensor_seconds", "elapsed_s", "contact_count", "false_alarm_count"}):
        raise ValueError("select two distinct policies, a supported field, and >=100 resamples")
    pairs = _matched_pairs(results, a, b, errors)

    def measure(row):
        if custom:
            value = row.metrics[field[8:]]
        else:
            value = getattr(row, field)
        if value is None:
            raise ValueError(f"missing paired value for {field}")
        return value

    differences = []
    for left, right in pairs:
        differences.append(measure(left) - measure(right))
    pair_count = len(differences)
    if pair_count < 2:
        return {"mean_a_minus_b": mean(differences) if differences else None,
                "bootstrap_95": None, "pairs": pair_count}
    rng = Random(seed)
    bootstrap_means = []
    for _ in range(resamples):
        sample = rng.choices(differences, k=pair_count)
        bootstrap_means.append(mean(sample))
    bootstrap_means.sort()
    lower_index = int(.025*(len(bootstrap_means)-1))
    upper_index = math.ceil(.975*(len(bootstrap_means)-1))
    return {"mean_a_minus_b": mean(differences),
            "bootstrap_95": (bootstrap_means[lower_index], bootstrap_means[upper_index]),
            "pairs": pair_count}


def mcnemar_exact(results: Results, a: str, b: str, *, errors: _ErrorMode = "raise") -> dict:
    """Run an exact two-sided McNemar test. Error handling matches paired_difference.

    With zero retained pairs the p-value is undefined.
    """
    pairs = _matched_pairs(results, a, b, errors)
    if not pairs:
        return {"only_a": 0, "only_b": 0, "pairs": 0, "p_value": None}
    only_a = sum(left.success and not right.success for left, right in pairs)
    only_b = sum(right.success and not left.success for left, right in pairs)
    n = only_a + only_b
    tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1))
    return {"only_a": only_a, "only_b": only_b, "pairs": len(pairs),
            "p_value": 1.0 if n == 0 else min(1.0, 2 * tail / 2 ** n)}


def kaplan_meier(results: Results, policy: str, *, errors: _ErrorMode = "raise") -> list[tuple[float, float]]:
    """Estimate cumulative completion using first_success_s and censor at elapsed_s.

    First success can differ from final success for a nonmonotone mission.
    Recorded errors raise by default. 'include' uses recorded event and censoring
    times and 'exclude' drops errored trials.
    """
    _validate_error_mode(errors)
    rows = [t for t in results.trials if t.policy == policy]
    if not rows:
        raise ValueError(f"no trials for policy {policy!r}")
    observed = []
    for trial in rows:
        if not _keep_trials((trial,), errors):
            continue
        if trial.first_success_s is None:
            observed.append((trial.elapsed_s, False))
        else:
            observed.append((trial.first_success_s, True))
    survival, curve = 1.0, []
    for time in sorted({when for when, event in observed if event}):
        events = sum(1 for when, event in observed if event and when == time)
        # trials censored at this time are still at risk
        at_risk = sum(1 for when, _ in observed if when >= time)
        survival *= 1 - events / at_risk
        curve.append((time, 1 - survival))
    return curve


def plot_success(results: Results, path: str | Path) -> Path:
    """Write an SVG of policy success rates and Wilson intervals."""
    summary = summarize(results)
    h = 58 + len(summary)*36
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="640" height="{h}" viewBox="0 0 640 {h}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<g fill="#1d2733" font-family="sans-serif" font-size="14">',
             '<text x="16" y="25" font-size="18">Mission success by policy</text>']
    for i, (name, data) in enumerate(summary.items()):
        y = 44+i*36
        rate = data["success_rate"]
        lo, hi = data["success_wilson_95"]
        if len(name) <= 26:
            label = name
        else:
            label = name[:23] + '...'
        parts.extend([f'<text x="16" y="{y+15}">{escape(label)}</text>',
                      f'<rect x="235" y="{y}" width="300" height="20" fill="#edf2f7"/>',
                      f'<rect x="235" y="{y}" width="{300*rate:.2f}" height="20" fill="#176f87"/>',
                      f'<path d="M{235+300*lo:.2f} {y+10}H{235+300*hi:.2f}'
                      f'M{235+300*lo:.2f} {y+4}V{y+16}M{235+300*hi:.2f} {y+4}V{y+16}" '
                      'stroke="#1d2733" stroke-width="2" fill="none"/>',
                      f'<text x="546" y="{y+15}">{rate:.0%} ({data["successes"]}/{data["trials"]})</text>'])
    parts.append("</g></svg>")
    path = Path(path)
    path.write_text("\n".join(parts)+"\n", encoding="utf-8")
    return path
