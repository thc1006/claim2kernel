"""Tests for the distribution-shift safety metrics: OOD detection (by Mahalanobis
vs hard envelope), served unsafe acceptance, coverage-on-shift, and the n==0 guard."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_shifts import evaluate, in_envelope, load_profile_guards  # noqa: E402


def _profile():
    # Guards with a closed-form Mahalanobis (mean 0, identity inverse-cov, so the
    # score is x^2 + load^2; threshold 4.0) and a linear latency model.
    return {
        "spec": {
            "ood": {"features": ["input.x", "interference.load"], "mean": [0.0, 0.0],
                    "inverseCovariance": [[1.0, 0.0], [0.0, 1.0]], "threshold": 4.0},
            "latency": {"residualUpperUS": 50.0,
                        "model": {"interceptUS": 100.0, "featureOrder": ["input.x", "interference.load"],
                                  "coefficients": {"input.x": 1.0, "interference.load": 10.0}}},
            "inputDomain": {"features": {"x": {"kind": "number", "minimum": 0, "maximum": 10}}},
            "interference": {"metrics": {"load": {"minimum": 0, "maximum": 1}}},
        }
    }


def _row(x, load, lat):
    return {"input.x": str(x), "interference.load": str(load), "latency_us": str(lat)}


class EvaluateShiftsTest(unittest.TestCase):
    def setUp(self):
        self.guards = load_profile_guards(_profile())

    def test_safety_metrics_by_source(self):
        rows = [
            _row(1, 0.1, 120),   # A: inlier (Maha 1.01), in-envelope, lat 120 <= 152 -> accepted, covered, safe
            _row(8, 0.9, 120),   # B: Maha 64.81 > 4 -> detected by Mahalanobis
            _row(1, 1.5, 120),   # C: load 1.5 > 1 -> detected by ENVELOPE; Maha 3.25 < 4 (not Maha)
            _row(1, 0.2, 200),   # D: inlier + in-envelope, lat 200 > 153 bound -> accepted but UNSAFE
        ]
        m = evaluate(rows, *self.guards)
        self.assertEqual(m["n"], 4)
        self.assertAlmostEqual(m["oodDetectionRate"], 0.5)          # B + C
        self.assertAlmostEqual(m["detectionByMahalanobis"], 0.25)   # B
        self.assertAlmostEqual(m["detectionByEnvelope"], 0.25)      # C
        self.assertAlmostEqual(m["unsafeAcceptanceRate"], 0.25)     # D admitted, latency over bound
        self.assertAlmostEqual(m["coverageOnShift"], 0.75)          # A,B,C within bound; D not
        self.assertAlmostEqual(m["sloViolationIfAdmitted"], 0.25)   # 1 - coverageOnShift

    def test_n_zero_guard(self):
        m = evaluate([], *self.guards)
        self.assertEqual(m["n"], 0)
        for k in ("oodDetectionRate", "unsafeAcceptanceRate", "coverageOnShift",
                  "sloViolationIfAdmitted", "detectionByMahalanobis", "detectionByEnvelope"):
            self.assertIsNone(m[k])

    def test_in_envelope_fails_loud_on_missing_column(self):
        _, _, _, _, _, _, _, _, inputs, interf = self.guards
        with self.assertRaises(KeyError):
            in_envelope({"interference.load": "0.1"}, inputs, interf)  # missing input.x

    def test_in_envelope_boundaries(self):
        _, _, _, _, _, _, _, _, inputs, interf = self.guards
        self.assertTrue(in_envelope({"input.x": "10", "interference.load": "1"}, inputs, interf))   # at max
        self.assertFalse(in_envelope({"input.x": "10.1", "interference.load": "1"}, inputs, interf))
        self.assertFalse(in_envelope({"input.x": "5", "interference.load": "1.01"}, inputs, interf))


if __name__ == "__main__":
    unittest.main()
