# ScalarField API (0.3.0)

```python
from waspnest import ScalarField
```

`ScalarField` stores one finite real value per square cell in a rectangular,
2D region. Coordinates are measured in meters; the value units are defined
by the caller. It may be used standalone or attached to a 2D scenario.

## Construction

```python
ScalarField(name, *, width, height, resolution, initial_value=0.0)
```

The name must be nonempty. Width, height, and resolution must be finite and
positive. Each dimension must be an integer multiple of resolution (allowing
eight floating-point ULPs of rounding in the quotient). Values are finite
real numbers; signed values are allowed and are not implicitly clipped.

| Attribute | Meaning |
| --- | --- |
| `name` | Human-readable name |
| `width`, `height` | Field dimensions in meters |
| `resolution` | Square cell side length in meters |
| `rows`, `cols` | Number of cells along y and x |
| `shape` | `(rows, cols)` |
| `_data` | Private contiguous double-precision buffer |

Geometry and attribute bindings are fixed after construction; stored cell
values are editable. The following constructors and methods are available:

| Method | Behavior |
| --- | --- |
| `ScalarField.from_rows(name, values, *, resolution)` | Copy rectangular rows and infer the dimensions. |
| `ScalarField.from_function(name, fn, *, width, height, resolution)` | Evaluate `fn(x, y)` once at every cell center. |
| `copy(*, name=None)` | Make an independent copy, optionally renamed. |
| `to_rows()` | Return an independent list of lists. |

## Coordinates and sampling

The origin is at the lower left. Physical positions are `(x, y)`; cell
indices are `(row, col)`. Row zero is the bottom row. The center of cell
`(row, col)` is `((col + 0.5) * resolution, (row + 0.5) * resolution)`.

| Method | Behavior |
| --- | --- |
| `contains(x, y)` | Check if a point lies inside the closed rectangle. |
| `index_at(x, y)` | Return its `(row, col)` address. |
| `center(row, col)` | Return the cell-center `(x, y)` in meters. |
| `get(row, col)` | Read a stored value. |
| `set(row, col, value)` | Replace a cell. |
| `fill(value)` | Replace every cell. |
| `sample(x, y, *, method="cell")` | Read the containing cell; `method="bilinear"` blends values between centers. |

Internal boundaries belong to the upper/right cell. The outer maximum
belongs to the final cell. Out-of-bounds positions raise `ValueError` and
cell indices outside the grid raise `IndexError`. Bilinear sampling holds
the nearest center value constant across the outer half-cell.

## Additive drawing

Drawing methods evaluate their shapes at cell centers and **mutate** the
field, returning `None`. The portion outside the domain is discarded.
An explicitly specified center must be within the domain.

| Method | Behavior |
| --- | --- |
| `add_gaussian(center, *, sigma, amplitude=1.0)` | Add a Gaussian with standard deviation `sigma`; it spans the full grid. |
| `add_blob(center, *, radius, seed, amplitude=1.0, roughness=0.65)` | Add a smoothly tapered irregular patch with a bounded radius. |
| `add_blobs(count, *, radius, seed, amplitude=1.0, roughness=0.65)` | Add seeded randomly positioned blobs; radius/amplitude can be numbers or `(low, high)` tuples. |
| `add_noise(std, *, seed)` | Add independent zero-mean Gaussian noise to each cell. |

Roughness is between 0 and 1. Gaussian and blob amplitudes are signed.
At distance `s`, a Gaussian contributes `amplitude * exp(-s² / (2 * sigma²))`.
A blob uses three seeded angular harmonics to perturb its radius and a
quadratic-squared taper inside its boundary. Smaller blobs may be missed at
coarse grid resolutions. Each randomized method uses a local random
generator, independent of Python's global random state.

## Transformations

These operations return independent fields instead of modifying their inputs.

| Method | Behavior |
| --- | --- |
| `map_values(fn)` | Apply a numerical function to every value. |
| `clip(low, high)` | Clamp to the closed interval. |
| `normalize()` | Min-max rescale to [0, 1]; constant fields become zero. |
| `threshold(cutoff)` | Produce 1 for values at or above the cutoff, otherwise 0. |
| `+`, `-`, `*`, `/` | Elementwise arithmetic with a number or another matching field; reversed scalar operators are supported. |
| `superimpose(other)` | Combine with another field by pointwise addition. Researcher subclasses may override this interaction. |
| `overlaps(other)` | Check for any cell where both fields have nonzero values, including negative values. |

Fields used together must have the same shape and resolution. No implicit
resampling is performed. Results retain the first field operand's name.

`integral()` returns a number, approximating the spatial integral by summing
all values and multiplying by `resolution²`. For a binary mask this is the
selected area. For a nonnegative field with a positive integral, dividing
the field by its integral produces a unit-mass density.

## Automatic scenario superposition

Pass fields in the desired order to `Scenario(fields=(a, b, c))`. Their
names must be distinct and their shape and resolution must match. All use
the same lower-left origin. Zero means no contribution for additive fields.
The user is responsible for using compatible units or a meaningful custom rule.

`Scenario.superimpose_fields()` starts with a copy of `a` and calls
`b.superimpose(accumulator)`, then `c.superimpose(accumulator)`. The first
field seeds the accumulator; put a custom interacting field after it to
apply that field's override. Addition is the default, but the order matters
for nonlinear/asymmetric interactions. Overrides must return a new matching
`ScalarField` without editing the inputs.

`Scenario.field_overlaps()` returns the names of each original pair for which
both values are nonzero at a cell, even if the values cancel when added.
Simulation initialization and reset log each pair at warning level and build
the combined field once. `Simulation.combined_field` is the independent
result (or `None` when no fields were supplied). Each `Observation.field_value`
is an ideal cell sample at the agent's true position, or `None` outside the
field. Policies decide how to use the sample. Source edits take effect at reset.

`Scenario.to_dict()` stores all source rasters. A default scalar field can be
loaded with `Scenario.from_dict(data)`; a subclass requires an explicit
`field_loader`, for example `Scenario.from_dict(data, field_loader=MyField.from_dict)`.
Custom implementations with extra parameters should override `to_dict()` and
`from_dict()` to preserve them. No Python code is deserialized automatically.

See the [field interaction tutorial](tutorials/06-field-superposition.md).

## Limits

Lookup and single-cell editing are constant time; whole-grid operations
scale with cell count, while compact blob drawing visits a clipped bounding
box. Edits are incremental and may be partially applied if arithmetic fails.
Fields are static over a run; there is no temporal evolution, automatic
physical force or sensing-model modification, environmental preset, 3D field,
or replay visualization integration. Grids must match; no implicit resampling.

Start with the [scalar field tutorial](tutorials/05-scalar-fields.md).
