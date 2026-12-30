"""Compare linear and custom automatic field superposition in a 2D scenario."""

from waspnest import Action, AgentState, ScalarField, Scenario, Simulation, World


class StrongestField(ScalarField):
    def superimpose(self, other):
        # The incoming field takes the larger value, rather than adding.
        result = self.copy()
        for row in range(self.rows):
            for col in range(self.cols):
                incoming_value = self.get(row, col)
                previous_value = other.get(row, col)
                value = max(incoming_value, previous_value)
                result.set(row, col, value)
        return result


def stationary_policy(agent_id, rng):
    def act(observation):
        print("Local field value:", observation.field_value)
        return Action(scan=False)
    return act


def main():
    first = ScalarField("first", width=4, height=2, resolution=1)
    second = ScalarField("second", width=4, height=2, resolution=1)
    first.set(0, 0, 2)
    first.set(0, 1, 4)
    second.set(0, 1, 3)
    second.set(0, 2, 5)

    scenario = Scenario(
        world=World(4, 2),
        agents=(AgentState("agent", 1.5, 0.5),),
        fields=(first, second),
        steps=1,
    )
    print("Additive interaction:")
    simulation = Simulation(scenario, stationary_policy)
    print(simulation.combined_field.to_rows())
    simulation.step()

    strongest = StrongestField.from_rows("strongest", second.to_rows(), resolution=1)
    custom_scenario = Scenario(
        world=World(4, 2),
        agents=(AgentState("agent", 1.5, 0.5),),
        fields=(first, strongest),
        steps=1,
    )
    print("\nMaximum-value interaction:")
    custom_simulation = Simulation(custom_scenario, stationary_policy)
    print(custom_simulation.combined_field.to_rows())
    custom_simulation.step()


if __name__ == "__main__":
    main()
