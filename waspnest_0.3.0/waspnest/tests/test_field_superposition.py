"""Verify field-owned superposition throughout a scenario and simulation."""

import json
import unittest

from waspnest import Action, AgentState, ScalarField, Scenario, Simulation, World


class StrongestField(ScalarField):
    def superimpose(self, other):
        # The incoming field chooses the larger value in each cell.
        return self._combine(other, max)


class InvalidField(ScalarField):
    def superimpose(self, other):
        return 123


def scenario_with(*fields):
    return Scenario(World(3, 2), (AgentState("agent", 0.5, 0.5),),
                    steps=2, fields=fields)


def stationary(agent_id, rng):
    return lambda observation: Action(scan=False)


class SuperpositionTests(unittest.TestCase):
    def test_default_addition_and_overlap(self):
        a = ScalarField.from_rows("a", [[2, 0, -3], [0, 4, 0]], resolution=1)
        b = ScalarField.from_rows("b", [[5, 6, 3], [0, 0, 0]], resolution=1)
        c = ScalarField.from_rows("c", [[0, 0, 0], [1, 0, 0]], resolution=1)
        before = a.to_rows(), b.to_rows(), c.to_rows()
        self.assertEqual(a.superimpose(b).to_rows(), [[7, 6, 0], [0, 4, 0]])
        self.assertTrue(a.overlaps(b))
        self.assertFalse(a.overlaps(c))
        scenario = scenario_with(a, b, c)
        self.assertEqual(scenario.field_overlaps(), (("a", "b"),))
        self.assertEqual(scenario.superimpose_fields().to_rows(), [[7, 6, 0], [1, 4, 0]])
        self.assertEqual((a.to_rows(), b.to_rows(), c.to_rows()), before)

    def test_scenario_calls_incoming_field_override(self):
        a = ScalarField("a", width=3, height=2, resolution=1, initial_value=2)
        b = StrongestField("b", width=3, height=2, resolution=1, initial_value=5)
        c = ScalarField("c", width=3, height=2, resolution=1, initial_value=4)
        self.assertEqual(scenario_with(a, b, c).superimpose_fields().get(0, 0), 9)
        self.assertEqual(scenario_with(a, c, b).superimpose_fields().get(0, 0), 6)
        self.assertEqual((a.get(0, 0), b.get(0, 0), c.get(0, 0)), (2, 5, 4))

    def test_reset_reports_overlap_and_policy_samples_combined_field(self):
        a = ScalarField("a", width=3, height=2, resolution=1, initial_value=2)
        b = StrongestField("b", width=3, height=2, resolution=1, initial_value=5)
        readings = []

        def factory(agent_id, rng):
            def policy(observation):
                readings.append(observation.field_value)
                return Action(scan=False)
            return policy

        with self.assertLogs("waspnest.simulation", "WARNING") as logs:
            simulation = Simulation(scenario_with(a, b), factory)
            simulation.step()
            a.fill(10)
            simulation.step()  # static during this run
            simulation.reset()
            simulation.step()
        self.assertEqual(readings, [5, 5, 10])
        self.assertEqual(simulation.field_overlaps, (("a", "b"),))
        self.assertEqual(simulation.combined_field.get(0, 0), 10)
        self.assertEqual(len(logs.output), 2)
        self.assertIn("'a' and 'b' overlap", logs.output[0])

    def test_empty_single_and_outside_field(self):
        self.assertIsNone(Simulation(scenario_with(), stationary).combined_field)
        a = ScalarField("a", width=1, height=1, resolution=1, initial_value=7)
        combined = scenario_with(a).superimpose_fields()
        combined.fill(9)
        self.assertEqual(a.get(0, 0), 7)
        readings = []

        def factory(agent_id, rng):
            def policy(observation):
                readings.append(observation.field_value)
                return Action(scan=False)
            return policy

        scenario = Scenario(World(3, 2), (AgentState("agent", 2, 1),), fields=(a,))
        Simulation(scenario, factory).step()
        self.assertEqual(readings, [None])

    def test_serialization_retains_custom_rule_via_explicit_loader(self):
        a = ScalarField("a", width=0.3, height=0.2, resolution=0.1, initial_value=2)
        b = StrongestField("b", width=0.3, height=0.2, resolution=0.1, initial_value=5)
        payload = json.loads(json.dumps(scenario_with(a, b).to_dict()))
        with self.assertRaisesRegex(ValueError, "field_loader"):
            Scenario.from_dict(payload)
        restored = Scenario.from_dict(payload, field_loader=StrongestField.from_dict)
        self.assertEqual(restored.to_dict(), payload)
        self.assertEqual(restored.fields[0].width, 0.3)
        self.assertEqual(restored.superimpose_fields().get(0, 0), 5)
        old = scenario_with().to_dict()
        old.pop("fields")
        self.assertEqual(Scenario.from_dict(old).fields, ())

    def test_validation(self):
        a = ScalarField("a", width=3, height=2, resolution=1)
        b = ScalarField("b", width=3, height=2, resolution=0.5)
        with self.assertRaisesRegex(ValueError, "shape and resolution"):
            scenario_with(a, b)
        with self.assertRaisesRegex(ValueError, "unique"):
            scenario_with(a, a)
        with self.assertRaises(TypeError):
            a.superimpose(10)
        bad = InvalidField("bad", width=3, height=2, resolution=1)
        with self.assertRaises(TypeError):
            scenario_with(a, bad).superimpose_fields()


if __name__ == "__main__":
    unittest.main()
