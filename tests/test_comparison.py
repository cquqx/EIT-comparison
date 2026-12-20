"""Regression checks for grouped execution and difference EIT."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import cpeit
from cpeit.cli import main
from cpeit.supervised import N_TRAIN, _pairs, _pod_basis, measurement_mask
from eit_benchmark.baselines.regularization import gauss_newton
from eit_benchmark.models import get_method


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame, _ = cpeit.example()

    def test_method_subset_and_stable_filenames(self):
        with TemporaryDirectory() as root, redirect_stdout(StringIO()):
            main(root, ["--method", "gauss_newton", "D-bar", "Gauss-Newton"])
            folder = Path(root) / "results" / "example"
            self.assertEqual(
                sorted(p.name for p in folder.glob("*.npz")),
                ["00_Truth.npz", "16_Gauss-Newton.npz", "26_D-bar.npz"],
            )
            with np.load(folder / "16_Gauss-Newton.npz") as result:
                expected = gauss_newton.reconstruct(self.frame)
                np.testing.assert_allclose(result["conductivity"], expected["conductivity"])

    def test_legacy_solver_names(self):
        from cpeit import regularization, rsip

        self.assertIs(get_method("rsip"), rsip.reconstruct)
        self.assertIs(get_method("R-SIP"), rsip.reconstruct)
        self.assertIs(get_method("Gauss_Newton"), regularization.gauss_newton)
        with self.assertRaisesRegex(ValueError, "Unknown method"):
            get_method("missing.solver")

    def test_selection_preserves_result_numbers(self):
        with TemporaryDirectory() as root, redirect_stdout(StringIO()):
            main(root, ["--category", "regularization"])
            files = sorted((Path(root) / "results" / "example").glob("*.npz"))
            names = [path.stem for path in files]
            self.assertIn("01_NOSER", names)
            self.assertIn("12_IAS", names)
            self.assertIn("16_Gauss-Newton", names)
            self.assertEqual(
                [s.split("_", 1)[1] for s in names],
                ["Truth", *cpeit.CATEGORIES["regularization"]],
            )

    def test_training_pairs_do_not_require_target_voltages(self):
        acquisition = {k: v for k, v in self.frame.items() if k != "V"}
        _, _, _, _, voltages, labels = _pairs(acquisition, measurement_mask(acquisition))
        self.assertEqual(len(voltages), len(labels))
        self.assertGreater(np.std(labels), 0)
        self.assertTrue(np.isfinite(voltages).all())

    def test_linear_reconstruction_ignores_common_voltage_offset(self):
        shifted = dict(self.frame)
        for name in ("V", "Vref"):
            shifted[name] = self.frame[name] + 0.01
        for method in ("BP", "TSVD", "Tikhonov", "Landweber", "L1-FISTA"):
            with self.subTest(method=method):
                expected = cpeit.reconstruct(self.frame, method)["conductivity"]
                result = cpeit.reconstruct(shifted, method)["conductivity"]
                np.testing.assert_allclose(result, expected, atol=1e-7)

    def test_pod_excludes_validation_labels(self):
        frame = self.frame
        grid, _, _, _, _, labels = _pairs(frame, measurement_mask(frame))
        labels[N_TRAIN:] = np.nan
        modes, mean = _pod_basis(grid, labels)
        self.assertTrue(np.isfinite(modes).all() and np.isfinite(mean).all())
        np.testing.assert_allclose(modes @ modes.T, np.eye(len(modes)), atol=1e-8)

    def test_dbar_is_invariant_to_drive_order(self):
        frame = self.frame
        permuted = dict(frame)
        for key in ("C", "V", "Vref"):
            permuted[key] = frame[key][::-1]
        original = cpeit.reconstruct(frame, "D-bar")["conductivity"]
        result = cpeit.reconstruct(permuted, "D-bar")["conductivity"]
        self.assertGreater(np.std(original), 1e-4)
        np.testing.assert_allclose(original, result, atol=1e-7)

    def test_blank_frame(self):
        blank = dict(self.frame, V=self.frame["Vref"])
        for method in cpeit.METHODS[12:]:
            with self.subTest(method=method):
                sigma = cpeit.reconstruct(blank, method)["conductivity"]
                np.testing.assert_allclose(sigma, self.frame["bg"], atol=1e-7)


if __name__ == "__main__":
    unittest.main()
