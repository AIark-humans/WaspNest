# 5. Creating a scalar field

A scalar field assigns one number to each location in a region. Imagine a
map of temperature, light intensity, or resource density. The values can be
independent of any agents or simulation; you decide what the numbers mean.

WaspNest's `ScalarField` represents a 2D map using square cells. Each cell
stores one real number, and its location is measured in meters.

## Run the example

This feature is in the development source, not the published 0.2.0 wheel.
From the directory containing `pyproject.toml`, run:

```bash
python -m docs.tutorials.scalar_field
```

This runs directly against the local source; no installation is required.
The example uses only WaspNest and the Python standard library. Open the
[complete example script](scalar_field.py) to follow along.

## Step 1: Make an empty field

```python
from waspnest import ScalarField

field = ScalarField(
    name="temperature",
    width=20.0,
    height=12.0,
    resolution=0.5,
    initial_value=0.0,
)

print(field.shape)
```

The field is 20 meters wide and 12 meters tall. A resolution of 0.5 m
means each square is 50 cm on a side. This gives 40 columns and 24 rows,
so the shape is `(24, 40)`. Initially every cell contains zero.

## Step 2: Add two features

```python
field.add_gaussian(
    center=(6.0, 6.0),
    sigma=2.0,
    amplitude=1.0,
)

field.add_blob(
    center=(14.0, 7.0),
    radius=3.5,
    amplitude=1.4,
    roughness=0.7,
    seed=17,
)
```

The Gaussian is a smooth peak whose value falls with distance from its
center. `sigma` sets the width of that falloff. The blob is a bounded,
irregular patch: `radius` sets its maximum reach and `roughness` controls
how uneven its outline is (0 is circular; 1 is most irregular).

Both methods add to existing cell values. They modify `field` directly and
return `None`. Overlapping peaks may produce values larger than either
individual amplitude. Negative amplitudes instead remove value.

## Step 3: Create random patches

```python
field.add_blobs(
    count=5,
    radius=(1.0, 2.0),
    amplitude=(0.3, 0.6),
    roughness=0.5,
    seed=42,
)
```

Each of the five blobs gets a random position, radius, amplitude, and
outline. The radius varies from 1 to 2 m. The seed lets you regenerate the
same pattern on an identical starting field.

## Step 4: Scale and read the field

```python
normalized = field.normalize()

x = 7.8
y = 6.3
row, col = normalized.index_at(x, y)
cell_value = normalized.get(row, col)
smooth_value = normalized.sample(x, y, method="bilinear")

print(row, col)
print(cell_value)
print(smooth_value)
```

`normalize()` returns a new field with values scaled between 0 and 1.
The original field is unchanged; if every original value is identical,
the normalized field is all zero.

Coordinates use `(x, y)` in meters. Grid addresses use `(row, col)`.
`get()` reads the value stored in one cell. `sample()` instead accepts a
physical position, and its optional bilinear method blends the four nearest
cell-center values to give a smoother reading between cells.

## Step 5: Measure the area above a threshold

```python
warm_regions = normalized.threshold(0.4)

warm_area = warm_regions.integral()
total_area = normalized.width * normalized.height
coverage = warm_area / total_area

print(warm_area, "square meters")
print(coverage * 100, "%")
```

The new field contains 1 where a normalized value is at least 0.4, and
0 everywhere else. The integral sums these values and multiplies by each
cell's area (0.25 square meters), producing a total selected area. The
threshold of 0.4 is not a request for 40% coverage.

With the parameters above, the example measures 20.75 square meters of
selected area (about 8.6% of the full field).

## Step 6: See the field in your terminal

```python
shades = " .:-=+*#%@"
values = normalized.to_rows()

for row_index in range(normalized.rows - 1, -1, -1):
    line = ""

    for col_index in range(normalized.cols):
        value = values[row_index][col_index]
        shade_index = int(value * (len(shades) - 1))
        line = line + shades[shade_index]

    print("|" + line + "|")
```

Each symbol is one cell; denser characters represent higher values. Row
zero is the bottom of the field, so the loop prints the last row first.

### Optional: Plot a heat map

If you already have Matplotlib installed, you can replace the text display
with a heat map:

```python
import matplotlib.pyplot as plt

plt.imshow(
    normalized.to_rows(),
    origin="lower",
    extent=(0, normalized.width, 0, normalized.height),
    cmap="viridis",
)
plt.colorbar(label="Normalized value")
plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.show()
```

## Try it yourself

- Change the seed and see a different arrangement of blobs.
- Set a blob's roughness to zero and compare its shape.
- Change the resolution to 0.25 m for a finer pattern.
- Try a negative amplitude to create a dip in an otherwise high-valued area.

For the full API, including importing rows, defining mathematical functions,
adding noise, and combining fields, see [ScalarField reference](../scalar_fields.md).
Fields can also be attached to a scenario and superimposed automatically.
Continue to [Field superposition](06-field-superposition.md) to use them in a
simulation and define your own interaction rule.
