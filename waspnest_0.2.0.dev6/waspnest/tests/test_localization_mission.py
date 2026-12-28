import math
import unittest
from dataclasses import replace

import waspnest as wn


def idle(agent_id, rng):
    return lambda obs: wn.Action()


class LocalizationMissionTests(unittest.TestCase):
    def setUp(self):
        self.scenario = wn.Scenario(wn.World(25, 25), (wn.AgentState("a", 2, 4),),
                                    (wn.RescueObject("target", 8, 4),), sensor=wn.BearingCamera(20, math.tau), steps=4)

    def test_anonymous_bearing_hit_is_detection_without_localization(self):
        detected = wn.Experiment(self.scenario, {"idle": idle}).run().trials[0]
        localized = wn.Experiment(self.scenario, {"idle": idle}, mission=wn.all_localized(1)).run().trials[0]
        self.assertTrue(detected.success)
        self.assertEqual(localized.detected, ("target",))
        self.assertFalse(localized.success)

    def test_ghost_and_gated_error_metrics_with_one_good_and_one_bad_fix(self):
        def report(agent_id, rng):
            def act(obs):
                if obs.step > 1:
                    return wn.Action()
                return wn.Action(fix=wn.PositionFix(8.25 if obs.step == 0 else 24, 4, obs.time_s))
            return act

        metrics = {"gated": wn.fix_error(gate_m=1), "ghosts": wn.ghost_fix_rate(1),
                   "localized": wn.localized_fraction(1), "penalty": wn.fix_error(missing="penalty", penalty_value=20),
                   "zero": wn.fix_error(missing="zero")}
        scenario = replace(self.scenario, stop_on_all_found=False)
        results = wn.Experiment(scenario, {"idle": idle, "report": report},
                                mission=wn.all_localized(1), metrics=metrics).run()
        missing, reported = results.trials
        self.assertEqual(reported.metrics["gated"], 0.25)
        self.assertEqual(reported.metrics["ghosts"], 0.5)
        self.assertEqual(reported.metrics["localized"], 1.0)
        self.assertEqual(reported.first_success_s, 1.0)
        self.assertTrue(reported.success)
        self.assertEqual(reported.termination, "horizon")
        self.assertEqual(missing.metrics, {"gated": None, "ghosts": None, "localized": 0.0,
                                           "penalty": 20.0, "zero": 0.0})
        self.assertEqual(wn.summarize(results)["idle"]["metrics"]["gated"]["missing"], 1)

    def test_delayed_subtick_fix_uses_measurement_time_truth(self):
        def report(agent_id, rng):
            return lambda obs: wn.Action(fix=wn.PositionFix(9, 4, 0.5) if obs.step == 2 else None)

        scenario = replace(self.scenario, objects=(wn.RescueObject("target", 8, 4, vx=2),))
        metrics = {"error": wn.fix_error(gate_m=0.5), "localized": wn.localized_fraction(0.5)}
        experiment = wn.Experiment(scenario, {"report": report}, mission=wn.all_localized(0.1, within_s=3),
                                   metrics=metrics)
        results = experiment.run()
        trial = results.trials[0]
        self.assertEqual(trial.termination, "all_localized")
        self.assertEqual(trial.first_success_s, 3.0)
        self.assertEqual(trial.metrics, {"error": 0.0, "localized": 1.0})
        self.assertIn("within_s=3.0", results.manifest["mission"])
        late = wn.Experiment(scenario, {"report": report}, mission=wn.all_localized(0.1, within_s=2)).run().trials[0]
        self.assertFalse(late.success)
        self.assertIsNone(late.first_success_s)

    def test_single_fix_credits_one_of_two_nearby_objects(self):
        def report(agent_id, rng):
            return lambda obs: wn.Action(fix=wn.PositionFix(8, 4, obs.time_s))

        scenario = replace(self.scenario, objects=self.scenario.objects + (wn.RescueObject("second", 8.5, 4),))
        results = wn.Experiment(scenario, {"report": report}, mission=wn.all_localized(1),
                                metrics={"localized": wn.localized_fraction(1)}).run()
        self.assertFalse(results.trials[0].success)
        self.assertEqual(results.trials[0].metrics["localized"], 0.5)

    def test_deadline_includes_tick_at_decimal_boundary(self):
        def report(agent_id, rng):
            return lambda obs: wn.Action(fix=wn.PositionFix(8, 4, obs.time_s) if obs.step == 2 else None)

        scenario = replace(self.scenario, dt=0.1)
        result = wn.Experiment(scenario, {"report": report}, mission=wn.all_localized(0.0, within_s=0.3)).run()
        self.assertTrue(result.trials[0].success)
        self.assertAlmostEqual(result.trials[0].first_success_s, 0.3)
