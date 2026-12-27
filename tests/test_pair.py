"""Run with python -m unittest discover -s tests from a checkout."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2 as cv
import numpy as np

from noterank import compare, compare_contours


class PairTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.a = self.root / "first.png"
        self.b = self.root / "second.png"
        self.folder = self.root / "lines"
        self.folder.mkdir()
        for filename, font in [(self.a, cv.FONT_HERSHEY_SCRIPT_SIMPLEX),
                               (self.b, cv.FONT_HERSHEY_DUPLEX)]:
            image = np.full((240, 600), 255, np.uint8)
            for y in (60, 130, 200):
                cv.putText(image, "Sample strokes", (20, y), font, 1.8, 30, 4, cv.LINE_AA)
            self.assertTrue(cv.imwrite(str(filename), image))
        (self.folder / self.a.name).write_bytes(self.a.read_bytes())
        # Deterministic fixtures to test the math. No handwriting data or learned files.
        rng = np.random.default_rng(123)
        np.savez(self.root / "metric.npz", muL=np.zeros(6144), muB=np.zeros(1024),
                 B=np.eye(1024))
        np.savez(self.root / "vocab.npz", mu=np.zeros(128), P=np.eye(128, 64),
                 C=rng.random((96, 64)))

    def test_bundled_model(self):
        directory = Path(__file__).resolve().parents[1] / "noterank" / "model"
        default = compare(self.a, self.b)
        explicit = compare(self.a, self.b, model=directory)
        self.assertAlmostEqual(default.similarity, explicit.similarity, places=6)
        self.assertAlmostEqual(compare(self.a, self.a).similarity, 1, places=6)

    def test_primary(self):
        ab = compare(self.a, self.b, model=self.root)
        ba = compare(self.b, self.a, model=self.root)
        self.assertAlmostEqual(ab.similarity, ba.similarity, places=6)
        self.assertAlmostEqual(ab.similarity, (ab.contour + ab.local) / 2)
        self.assertAlmostEqual(compare(self.a, self.folder, model=self.root).similarity, 1, places=6)

    def test_cli(self):
        for mode, name in [([], "two_view_50"), (["--model", str(self.root)], "two_view_50"),
                           (["--contours"], "contours-only")]:
            data = subprocess.check_output([sys.executable, "-m", "noterank",
                                            self.a, self.b, *mode])
            result = json.loads(data)
            self.assertEqual(result["method"], name)
            self.assertTrue(-1 <= result["similarity"] <= 1)

    def test_bad_inputs(self):
        empty = self.root / "blank.png"
        cv.imwrite(str(empty), np.full((120, 220), 255, np.uint8))
        for path in (empty, self.root / "missing.png"):
            with self.assertRaises(ValueError):
                compare_contours(path, self.b)
        with self.assertRaisesRegex(ValueError, "Missing"):
            compare(self.a, self.b, model=self.folder)
        np.savez(self.root / "metric.npz", muB=np.zeros(5))
        with self.assertRaisesRegex(ValueError, "Invalid"):
            compare(self.a, self.b, model=self.root)
