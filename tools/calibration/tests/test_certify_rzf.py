"""Tests for the RZF conformal certificate: design-effect tolerance, Clopper-Pearson,
and the observed-coverage issuance gate (issue on clean data, fail-closed on a
regression, refuse a bound weaker than the coverage claim)."""
import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

# Runnable from the repo root or this directory; production code does not rely on it.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from c2k_stats import tolerance_upper  # noqa: E402
from certify_rzf import (  # noqa: E402
    clopper_pearson_lower,
    design_effect,
    tolerance_upper_clustered,
)

_CERTIFY = str(Path(__file__).resolve().parents[1] / "certify_rzf.py")
_ENV_PATH = str(Path(__file__).resolve().parents[1])


class DesignEffectTest(unittest.TestCase):
    def test_icc_zero_for_random_groups(self):
        rng = np.random.default_rng(0)
        vals = rng.normal(size=1200)
        groups = [f"g{i % 120}" for i in range(1200)]  # groups uncorrelated with values
        icc, _m0, deff = design_effect(list(vals), groups)
        self.assertLess(icc, 0.05)
        self.assertLess(deff, 1.5)

    def test_icc_high_for_clustered_values(self):
        rng = np.random.default_rng(1)
        groups = [f"g{i % 120}" for i in range(1200)]
        level = {g: rng.normal(scale=5) for g in set(groups)}
        vals = [level[g] + rng.normal(scale=0.2) for g in groups]
        icc, _m0, deff = design_effect(vals, groups)
        self.assertGreater(icc, 0.8)
        self.assertGreater(deff, 3.0)


class ClusteredToleranceTest(unittest.TestCase):
    def test_recovers_iid_bound_when_unclustered(self):
        rng = np.random.default_rng(2)
        vals = rng.normal(size=1500)
        groups = [f"g{i % 150}" for i in range(1500)]  # ICC ~ 0
        b_iid, r_iid, _ = tolerance_upper(vals, 0.98, 0.95)
        b_c, r_c, ach, icc, _deff, _neff = tolerance_upper_clustered(vals, groups, 0.98, 0.95)
        self.assertLess(icc, 0.05)
        self.assertEqual(r_c, r_iid)          # same order statistic when unclustered
        self.assertAlmostEqual(b_c, b_iid, places=9)
        self.assertGreaterEqual(ach, 0.95)

    def test_more_conservative_when_clustered(self):
        rng = np.random.default_rng(3)
        groups = [f"g{i % 150}" for i in range(1500)]
        level = {g: rng.normal(scale=4) for g in set(groups)}
        vals = np.array([level[g] + rng.normal(scale=0.3) for g in groups])
        b_iid, r_iid, _ = tolerance_upper(vals, 0.98, 0.95)
        b_c, r_c, ach, icc, deff, neff = tolerance_upper_clustered(vals, groups, 0.98, 0.95)
        self.assertGreater(icc, 0.5)
        self.assertGreater(deff, 2.0)
        self.assertLess(neff, len(vals))
        self.assertGreaterEqual(r_c, r_iid)   # never looser than i.i.d.
        self.assertGreaterEqual(b_c, b_iid - 1e-9)
        self.assertGreaterEqual(ach, 0.95)


class ClopperPearsonTest(unittest.TestCase):
    def test_direction_and_edges(self):
        self.assertEqual(clopper_pearson_lower(0, 100, 0.05), 0.0)
        self.assertAlmostEqual(clopper_pearson_lower(100, 100, 0.05), 0.05 ** (1 / 100), places=6)
        lo = clopper_pearson_lower(95, 100, 0.05)
        self.assertLess(lo, 95 / 100)                      # a lower bound, below the point
        self.assertGreater(lo, 0.88)
        # monotone in k
        self.assertLess(clopper_pearson_lower(90, 100, 0.05), clopper_pearson_lower(95, 100, 0.05))


def _template():
    return {
        "apiVersion": "claim2kernel.dev/v1alpha1", "kind": "KernelProfile",
        "metadata": {"name": "rzf-cert-test", "version": "0.1.0",
                     "createdAt": "2026-08-20T00:00:00Z", "expiresAt": "2027-01-01T00:00:00Z"},
        "spec": {
            "artifact": {"path": "artifacts/rzf", "digest": "sha256:" + "a" * 64,
                         "sizeBytes": 1, "maxBytes": 1048576, "protocol": "stdin-json-v1"},
            "target": {"backend": "cuda", "vendor": "nvidia", "architecture": "sm_90", "deviceClass": "gpu.example.com"},
            "inputDomain": {"features": {
                "batch": {"kind": "integer", "required": True, "minimum": 1, "maximum": 128, "oodFeature": True},
                "ues": {"kind": "integer", "required": True, "minimum": 1, "maximum": 64, "oodFeature": True}}},
            "precision": {"storage": "fp32", "accumulation": "fp32"}, "resources": {"deviceCount": 1, "minMemoryBytes": 0},
            "numerical": {"metric": "relative_l2", "upperBound": 1, "observedMax": 0, "testSampleCount": 1},
            "latency": {"method": "split-conformal", "quantile": 0.9, "confidence": 0.9, "residualUpperUS": 0,
                        "ioBudgetUS": 0, "runtimeJitterUS": 0, "calibrationSampleCount": 1, "testSampleCount": 1,
                        "observedCoverage": 1, "model": {"interceptUS": 0, "coefficients": {}, "featureOrder": [],
                        "ridgeLambda": 1e-6}, "calibratedAt": "2026-08-20T00:00:00Z", "maxAgeSeconds": 1000},
            "interference": {"metrics": {"cpu_pressure": {"minimum": 0, "maximum": 0.5}}},
            "versions": {"mojo": ">=1.0.0b2,<1.1.0"}, "ood": {"required": False},
            "policy": {"failClosed": True},
            "provenance": {"compiler": "unset", "sourceDigest": "sha256:" + "b" * 64, "datasetDigest": "sha256:" + "c" * 64},
        },
    }


def _write_dataset(path: Path, latency_scale: float = 1.0):
    """Well-behaved synthetic data: latency linear in the features + light per-session
    noise, so a correctly-calibrated bound covers ~content. latency_scale inflates the
    TEST split only, to simulate a regression."""
    rng = np.random.default_rng(7)
    cols = ["sample_id", "group_id", "split", "input.batch", "input.ues",
            "interference.cpu_pressure", "latency_us", "numerical_error"]
    rows = []
    # 40 train / 20 calibration / 20 test sessions, 20 rows each. Features (incl.
    # cpu_pressure) vary PER ROW so ICC ~ 0 and the effective sample size stays near
    # the row count -- large enough to certify content 0.98 (the design-effect helper
    # is exercised for high ICC by the unit tests above).
    plan = [("train", 40), ("calibration", 20), ("test", 20)]
    sid = 0
    for split, nsess in plan:
        for s in range(nsess):
            gid = f"{split}-{s:03d}"
            for _ in range(20):
                batch = int(rng.integers(1, 129)); ues = int(rng.integers(1, 65))
                press = float(rng.uniform(0, 0.5))  # per-row -> low clustering
                lat = 100 + 1.5 * batch + 2.0 * ues + 40 * press + float(rng.normal(0, 8))
                if split == "test":
                    lat *= latency_scale
                rows.append([f"s{sid}", gid, split, batch, ues, round(press, 4),
                             round(max(1.0, lat), 4), round(abs(float(rng.normal(0, 1e-5))), 9)])
                sid += 1
    with path.open("w", newline="") as f:
        w = csv.writer(f); w.writerow(cols); w.writerows(rows)


class CertifyGateTest(unittest.TestCase):
    def _run(self, td: Path, latency_scale=1.0, extra=None):
        template = td / "t.json"; template.write_text(json.dumps(_template()))
        csvp = td / "d.csv"; _write_dataset(csvp, latency_scale)
        out = td / "p.json"; rep = td / "r.json"
        cmd = [sys.executable, _CERTIFY, "--template", str(template), "--csv", str(csvp),
               "--out", str(out), "--report", str(rep), "--coverage", "0.95",
               "--confidence", "0.95", "--deadline-us", "100000", "--error-budget", "1e-3",
               "--compiler", "test", "--source-digest", "sha256:" + "d" * 64]
        if extra:
            cmd += extra
        env = {**os.environ, "PYTHONPATH": _ENV_PATH}
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        return proc, out, rep

    def test_issues_on_clean_data(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            proc, out, rep = self._run(td)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(out.exists())
            report = json.loads(rep.read_text())
            self.assertTrue(report["certificateIssued"])
            self.assertTrue(report["gatePassed"])
            # bound-content defaults to a margin above the claim
            self.assertGreater(report["method"]["boundContent"], 0.95)
            # clustering fields are present
            self.assertIn("calibrationResidualICC", report["clustering"])

    def test_fail_closed_on_latency_regression(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            proc, out, rep = self._run(td, latency_scale=3.0)
            self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
            self.assertFalse(out.exists())  # fail closed: no profile written
            report = json.loads(rep.read_text())
            self.assertFalse(report["certificateIssued"])

    def test_refuses_bound_content_below_coverage(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            proc, out, _ = self._run(td, extra=["--bound-content", "0.90"])
            self.assertEqual(proc.returncode, 1)
            self.assertIn("bound-content", proc.stderr)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
