"""Create and inspect a scalar field without building a simulation."""

from waspnest import ScalarField


def main():
    # 1. Create an empty 20 m by 12 m field with square 0.5 m cells.
    field = ScalarField(
        name="temperature",
        width=20.0,
        height=12.0,
        resolution=0.5,
        initial_value=0.0,
    )
    print("Grid shape (rows, columns):", field.shape)

    # 2. Add a smooth warm region and an irregular warm patch.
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

    # 3. Add smaller patches at reproducible random positions.
    field.add_blobs(
        count=5,
        radius=(1.0, 2.0),
        amplitude=(0.3, 0.6),
        roughness=0.5,
        seed=42,
    )

    # 4. Rescale the values to [0, 1] without modifying the original.
    normalized = field.normalize()
    x = 7.8
    y = 6.3

    row, col = normalized.index_at(x, y)
    cell_value = normalized.get(row, col)
    smooth_value = normalized.sample(x, y, method="bilinear")

    print("Cell containing", (x, y), ":", (row, col))
    print("Cell value:", round(cell_value, 3))
    print("Interpolated value:", round(smooth_value, 3))

    # 5. Turn the warmest regions into a binary mask (0 or 1).
    warm_regions = normalized.threshold(0.4)
    warm_area = warm_regions.integral()
    total_area = normalized.width * normalized.height
    coverage = warm_area / total_area

    print("Warm area:", warm_area, "square meters")
    print("Coverage:", round(coverage * 100, 1), "%")

    # 6. Display the field using text characters. Darker symbols represent
    # larger values. The top row is printed first to match world coordinates.
    shades = " .:-=+*#%@"
    values = normalized.to_rows()
    print("\nScalar field (higher values use denser symbols):")

    for row_index in range(normalized.rows - 1, -1, -1):
        line = ""
        for col_index in range(normalized.cols):
            value = values[row_index][col_index]
            shade_index = int(value * (len(shades) - 1))
            line = line + shades[shade_index]
        print("|" + line + "|")


if __name__ == "__main__":
    main()
