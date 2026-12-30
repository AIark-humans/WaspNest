"""Verify geometry, sampling, drawing, and composition of static fields."""

import math
import random
import unittest
from dataclasses import FrozenInstanceError

from waspnest import ScalarField


class ScalarFieldTests(unittest.TestCase):
    def test_geometry_and_cell_boundaries(self):
        field = ScalarField("grid", width=0.3, height=0.2, resolution=0.1)
        self.assertEqual(field.shape, (2, 3))
        self.assertEqual(field.index_at(0.1, 0.1), (1, 1))
        self.assertEqual(field.index_at(0.3, 0.2), (1, 2))
        x, y = field.center(1, 2)
        self.assertAlmostEqual(x, 0.25)
        self.assertAlmostEqual(y, 0.15)
        self.assertTrue(field.contains(0.3, 0.2))
        self.assertFalse(field.contains(0.31, 0.2))
        with self.assertRaises(FrozenInstanceError):
            field.width = 1

    def test_rows_function_and_copy(self):
        rows = [[0, 2, 4], [6, 8, 10]]
        field = ScalarField.from_rows("grid", rows, resolution=1)

        def plane(x, y):
            return 2 * x + 6 * y - 4

        generated = ScalarField.from_function(
            "plane", plane, width=3, height=2, resolution=1,
        )
        self.assertEqual(generated.to_rows(), rows)
        rows[0][0] = 99
        exported = field.to_rows()
        exported[0][0] = 88
        duplicate = field.copy(name="copy")
        duplicate.set(0, 0, 77)
        self.assertEqual(field.get(0, 0), 0)
        self.assertEqual(duplicate.name, "copy")
        duplicate.fill(5)
        self.assertEqual(duplicate.to_rows(), [[5, 5, 5], [5, 5, 5]])

    def test_cell_and_bilinear_sampling(self):
        field = ScalarField.from_rows("grid", [[0, 2, 4], [6, 8, 10]], resolution=1)
        self.assertEqual(field.sample(1, 1), 8)
        self.assertEqual(field.sample(1, 1, method="bilinear"), 4)
        self.assertEqual(field.sample(3, 2, method="bilinear"), 10)
        self.assertEqual(field.sample(0, 0, method="bilinear"), 0)
        self.assertEqual(field.sample(2.5, 1.5, method="bilinear"), 10)
        single_row = ScalarField.from_rows("line", [[2, 4]], resolution=1)
        self.assertEqual(single_row.sample(1, 0, method="bilinear"), 3)
        single_col = ScalarField.from_rows("line", [[2], [4]], resolution=1)
        self.assertEqual(single_col.sample(0, 1, method="bilinear"), 3)

    def test_gaussian_and_blob_values(self):
        field = ScalarField("hill", width=11, height=11, resolution=1)
        field.add_gaussian((5.5, 5.5), sigma=2, amplitude=2)
        self.assertEqual(field.get(5, 5), 2)
        self.assertAlmostEqual(field.get(5, 7), 2 * math.exp(-0.5))
        field.fill(0)
        field.add_blob((5.5, 5.5), radius=4, amplitude=2, roughness=0, seed=5)
        self.assertEqual(field.get(5, 5), 2)
        self.assertEqual(field.get(5, 7), 1.125)
        self.assertEqual(field.get(5, 9), 0)
        field.add_blob((5.5, 5.5), radius=4, amplitude=-2, roughness=0, seed=5)
        self.assertEqual(field.integral(), 0)

    def test_irregular_blob_is_bounded_and_clipped_at_edges(self):
        field = ScalarField("blob", width=20, height=20, resolution=1)
        field.add_blob((0, 0), radius=8, roughness=1, seed=10)
        self.assertGreater(field.integral(), 0)
        for row in range(field.rows):
            for col in range(field.cols):
                x, y = field.center(row, col)
                value = field.get(row, col)
                self.assertGreaterEqual(value, 0)
                self.assertLessEqual(value, 1)
                if math.hypot(x, y) >= 8:
                    self.assertEqual(value, 0)

    def test_reproducibility_and_global_random_isolation(self):
        first = ScalarField("first", width=40, height=24, resolution=0.25)
        second = first.copy()
        start_state = random.getstate()
        for field in (first, second):
            field.add_blobs(12, radius=(2, 6), amplitude=(0.4, 1), seed=42)
        self.assertEqual(first.to_rows(), second.to_rows())
        self.assertEqual(first.normalize().threshold(0.35).integral(), 79.5625)
        for field in (first, second):
            field.add_noise(0.1, seed=22)
        self.assertEqual(first.to_rows(), second.to_rows())
        self.assertEqual(random.getstate(), start_state)
        first.add_blobs(0, radius=1, seed=23)
        self.assertEqual(first.to_rows(), second.to_rows())

    def test_transformations_and_arithmetic(self):
        a = ScalarField.from_rows("a", [[1, 2], [3, 4]], resolution=0.5)
        b = ScalarField.from_rows("b", [[1, 0], [1, 0]], resolution=0.5)
        self.assertEqual((a * b + 0.5).to_rows(), [[1.5, 0.5], [3.5, 0.5]])
        self.assertEqual((a + b).name, "a")
        self.assertEqual((a - b).to_rows(), [[0, 2], [2, 4]])
        self.assertEqual((5 - a).to_rows(), [[4, 3], [2, 1]])
        self.assertEqual((a / 2).to_rows(), [[0.5, 1], [1.5, 2]])
        self.assertEqual((12 / a).to_rows(), [[12, 6], [4, 3]])
        self.assertEqual((a / a).to_rows(), [[1, 1], [1, 1]])
        self.assertEqual(a.clip(2, 3).to_rows(), [[2, 2], [3, 3]])
        self.assertEqual(a.threshold(3).to_rows(), [[0, 0], [1, 1]])
        self.assertEqual(a.map_values(abs).to_rows(), a.to_rows())
        self.assertEqual(a.integral(), 2.5)
        self.assertAlmostEqual((a / a.integral()).integral(), 1)
        self.assertEqual(a.normalize().to_rows(), [[0, 1/3], [2/3, 1]])
        self.assertEqual((a * 0).normalize().to_rows(), [[0, 0], [0, 0]])
        self.assertEqual(a.to_rows(), [[1, 2], [3, 4]])

    def test_invalid_inputs(self):
        field = ScalarField("grid", width=2, height=2, resolution=1)
        with self.assertRaises(ValueError):
            ScalarField("bad", width=10, height=10, resolution=0.3)
        with self.assertRaises(ValueError):
            ScalarField.from_rows("bad", [[1], [2, 3]], resolution=1)
        with self.assertRaises(ValueError):
            ScalarField.from_rows("bad", [], resolution=1)
        with self.assertRaises(ValueError):
            field.sample(-0.1, 0)
        with self.assertRaises(ValueError):
            field.sample(0, 0, method="unknown")
        with self.assertRaises(IndexError):
            field.get(-1, 0)
        with self.assertRaises(TypeError):
            field.get(0.5, 0)
        with self.assertRaises(TypeError):
            field.set(0, 0, True)
        with self.assertRaises(ValueError):
            field.fill(float("nan"))
        with self.assertRaises(ValueError):
            field.add_gaussian((0, 0), sigma=0)
        with self.assertRaises(ValueError):
            field.add_blob((0, 0), radius=1, seed=5, roughness=2)
        with self.assertRaises(ValueError):
            field.add_blobs(-1, radius=1, seed=5)
        with self.assertRaises(TypeError):
            field.add_noise(0.1, seed=1.5)
        with self.assertRaises(ValueError):
            field.clip(1, 0)
        with self.assertRaises(ZeroDivisionError):
            field / 0
        with self.assertRaises(ZeroDivisionError):
            1 / field
        with self.assertRaises(ValueError):
            field + ScalarField("other", width=2, height=2, resolution=0.5)


if __name__ == "__main__":
    unittest.main()
