# 6. Automatic field superposition

If two sources measure the same additive quantity, the combined field at a
location is the sum of the two source values. WaspNest handles this automatically
when fields are attached to a scenario. To run the complete example from the
0.3.0 source directory:

```bash
python -m docs.tutorials.field_superposition
```

## Step 1: Create two fields

```python
from waspnest import ScalarField

first = ScalarField("first", width=4, height=2, resolution=1)
second = ScalarField("second", width=4, height=2, resolution=1)

first.set(0, 0, 2)
first.set(0, 1, 4)
second.set(0, 1, 3)
second.set(0, 2, 5)
```

Both grids have two rows and four columns. They overlap at row 0, column 1.
The original fields are separate, and a value of zero contributes nothing.

## Step 2: Let the scenario combine them

```python
from waspnest import Action, AgentState, Scenario, Simulation, World

def stationary_policy(agent_id, rng):
    def act(observation):
        print("Local field value:", observation.field_value)
        return Action(scan=False)
    return act

scenario = Scenario(
    world=World(4, 2),
    agents=(AgentState("agent", 1.5, 0.5),),
    fields=(first, second),
    steps=1,
)

simulation = Simulation(scenario, stationary_policy)
print(simulation.combined_field.to_rows())
simulation.step()
```

At initialization WaspNest reports that `first` and `second` overlap. The
combined grid is `[[2.0, 7.0, 5.0, 0.0], [0.0, 0.0, 0.0, 0.0]]`. The agent
stands at the overlap, and its policy receives the value 7. No extra movement
or sensing effect is imposed; the policy can decide what that value means.

The method also works independently of the simulator:

```python
combined = first.superimpose(second)
```

## Step 3: Choose a custom interaction

Suppose the quantity is the strongest of several signals rather than a sum.
Create a subclass and override `superimpose()` using only the public field API:

```python
class StrongestField(ScalarField):
    def superimpose(self, other):
        result = self.copy()

        for row in range(self.rows):
            for col in range(self.cols):
                incoming_value = self.get(row, col)
                previous_value = other.get(row, col)
                value = max(incoming_value, previous_value)
                result.set(row, col, value)

        return result

strongest = StrongestField.from_rows(
    "strongest", second.to_rows(), resolution=1,
)

custom_scenario = Scenario(
    world=World(4, 2),
    agents=(AgentState("agent", 1.5, 0.5),),
    fields=(first, strongest),
    steps=1,
)

custom_simulation = Simulation(custom_scenario, stationary_policy)
custom_simulation.step()
```

Now the agent receives 4 instead of 7, because the maximum of 4 and 3 is 4.
The original fields are unchanged. With more fields, the first initializes
the accumulator and each subsequent field invokes its own
`incoming.superimpose(accumulated)`. Keep the custom field after the field
it should interact with. Noncommutative interactions depend on the specified
order. Fields must share a raster geometry and represent compatible quantities.

The field is static during each run. If you edit source values, call
`simulation.reset()` to rebuild the combined field and report the new overlaps.
