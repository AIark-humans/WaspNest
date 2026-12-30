"""Regression tests for release-facing behavior."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import waspnest as wn
from waspnest import experiment


class ReleaseTests(unittest.TestCase):
    def test_small_calibrated_probability_is_not_rounded_to_zero(self):
        p = wn.scan_probability(1e-20, 1.0, 0.01)
        self.assertGreater(p, 0.0)
        self.assertTrue(math.isclose(p, 1e-22, rel_tol=1e-12))
        self.assertEqual(wn.scan_probability(0.0, 1.0, 0.01), 0.0)
        self.assertEqual(wn.scan_probability(1.0, 1.0, 0.01), 1.0)

    def test_installed_package_does_not_record_an_unrelated_git_commit(self):
        with TemporaryDirectory() as directory:
            file = Path(directory) / ".venv" / "site-packages" / "waspnest" / "experiment.py"
            with patch.object(experiment, "__file__", str(file)), patch.object(experiment.subprocess, "run") as git:
                self.assertIsNone(experiment._git_commit())
                git.assert_not_called()

    def test_source_tree_can_record_git_commit(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "pyproject.toml").touch()
            with patch.object(experiment, "__file__", str(root / "waspnest" / "experiment.py")), patch.object(experiment.subprocess, "run") as git:
                git.return_value.stdout = "abc123\n"
                self.assertEqual(experiment._git_commit(), "abc123")
