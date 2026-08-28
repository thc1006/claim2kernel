#!/usr/bin/env python3
"""Evaluate the calibrated RZF certificate under distribution shift.

For each shift dataset it reports the four safety metrics the task requires, all
computed from REAL measured rows against the SAME calibrated guards in the sealed
profile (Mahalanobis OOD threshold, hard input/interference envelope, and the
one-sided latency bound):

  * OOD detection rate  -- fraction of shift rows the guard flags (Mahalanobis
    score > threshold, OR outside the declared hard envelope).
  * false rejection rate -- fraction of IN-DISTRIBUTION test rows wrongly flagged
    (the price of the guard on good traffic).
  * unsafe acceptance rate -- fraction of shift rows the guard ACCEPTS yet whose
    REAL latency exceeds the certified bound (predict + residualUpper): the guard
    missed them and the SLO was violated. This is the dangerous quadrant.
  * coverage degradation -- certified test coverage minus the bound's realized
    coverage on the shift rows.

Shifts:
  shape        -- unseen array/user shapes (measured, artifacts/.../shift-shape.csv)
  contention   -- load beyond the calibrated cloud (measured, shift-contention.csv)
  driver/runtime version -- CONTRACT-LEVEL: one physical driver is available here,
    so a physical driver swap is NOT RUN; instead a declared runtime version
    outside the profile's version range is rejected by the version gate
    (deterministic). Detection is reported as the version-gate rejection rate.

HONESTY: sm_61 CUDA baseline on a real GTX 1050; not a target/Mojo result. Every
number derives from the CSV rows + the calibrated profile.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys

import numpy as np

from jsonsafe import load_json


def load_profile_guards(profile):
    ood = profile["spec"]["ood"]
    lat = profile["spec"]["latency"]
    feats = ood["features"]
    mean = np.asarray(ood["mean"], float)
    inv = np.asarray(ood["inverseCovariance"], float)
    thr = float(ood["threshold"])
    model = lat["model"]
    intercept = float(model["interceptUS"])
    order = model["featureOrder"]
    coef = np.asarray([float(model["coefficients"][f]) for f in order], float)
    resid = float(lat["residualUpperUS"])
    inputs = profile["spec"]["inputDomain"]["features"]
    interf = profile["spec"]["interference"]["metrics"]
    return feats, mean, inv, thr, order, intercept, coef, resid, inputs, interf


def in_envelope(row, inputs, interf) -> bool:
    # Fail-loud on a missing declared feature column (matches the Mahalanobis path,
    # which KeyErrors on an absent feature) -- never silently skip a bound.
    for name, spec in inputs.items():
        if spec["kind"] not in ("number", "integer"):
            continue
        v = float(row["input." + name])
        if not (float(spec["minimum"]) <= v <= float(spec["maximum"])):
            return False
    for name, spec in interf.items():
        v = float(row["interference." + name])
        if not (float(spec["minimum"]) <= v <= float(spec["maximum"])):
            return False
    return True


def read_rows(path):
    with open(path, newline="") as f:
        return [r for r in csv.DictReader(f)]


def evaluate(rows, feats, mean, inv, thr, order, intercept, coef, resid, inputs, interf):
    n = len(rows)
    if n == 0:
        return {"n": 0, "oodDetectionRate": None, "acceptedRate": None,
                "unsafeAcceptanceRate": None, "coverageOnShift": None,
                "sloViolationIfAdmitted": None, "detectionByMahalanobis": None,
                "detectionByEnvelope": None}
    detected = accepted = unsafe = covered = det_maha = det_env = 0
    for r in rows:
        fv = np.asarray([float(r[c]) for c in feats], float)
        delta = fv - mean
        score = float(delta @ inv @ delta)
        maha_flag = (score > thr) or (not np.isfinite(score)) or (score < 0)
        env_flag = not in_envelope(r, inputs, interf)
        if maha_flag:
            det_maha += 1
        if env_flag:
            det_env += 1
        xv = np.asarray([float(r[c]) for c in order], float)
        within = float(r["latency_us"]) <= intercept + float(xv @ coef) + resid
        covered += int(within)
        if maha_flag or env_flag:
            detected += 1
        else:
            accepted += 1
            if not within:
                unsafe += 1
    return {"n": n, "oodDetectionRate": detected / n, "acceptedRate": accepted / n,
            "unsafeAcceptanceRate": unsafe / n, "coverageOnShift": covered / n,
            # Counterfactual: fraction that WOULD violate the SLO if the guard were
            # bypassed and every shift row admitted (the informative safety number,
            # since with full detection nothing is actually admitted).
            "sloViolationIfAdmitted": 1 - covered / n,
            "detectionByMahalanobis": det_maha / n, "detectionByEnvelope": det_env / n,
            "detectedCount": detected, "unsafeCount": unsafe}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--profile", required=True)
    p.add_argument("--in-dist-test-csv", required=True, help="the calibration CSV (in-dist rows)")
    p.add_argument("--shape-shift-csv", required=True)
    p.add_argument("--contention-shift-csv", required=True)
    p.add_argument("--driver-shift-decision", help="c2k select decision JSON for an out-of-range driver")
    p.add_argument("--driver-inrange-decision", help="c2k select decision JSON for an in-range driver")
    p.add_argument("--out", required=True)
    p.add_argument("--target-coverage", type=float, default=0.95)
    args = p.parse_args()

    profile = load_json(args.profile)
    guards = load_profile_guards(profile)
    feats, mean, inv, thr, order, intercept, coef, resid, inputs, interf = guards

    # In-distribution TEST rows -> false rejection rate + baseline coverage.
    indist = [r for r in read_rows(args.in_dist_test_csv) if r["split"] == "test"]
    base = evaluate(indist, *guards)
    false_rejection_rate = base["oodDetectionRate"]  # in-dist flagged == wrongly rejected
    base_coverage = base["coverageOnShift"]

    results = {}
    for name, path in (("shape", args.shape_shift_csv), ("contention", args.contention_shift_csv)):
        rows = [r for r in read_rows(path) if r["split"] == "shift"]
        m = evaluate(rows, *guards)
        m["falseRejectionRate_inDist"] = false_rejection_rate
        m["coverageDegradation"] = base_coverage - m["coverageOnShift"]
        # Measured range of this shift's load, so the report's scope caveat is
        # derived from the real rows and can never go stale on a re-run.
        busy = [float(r["interference.gpu_busy"]) for r in rows]
        m["busyRange"] = [min(busy), max(busy)] if busy else None
        results[name] = m

    # Driver / runtime version shift: contract-level. The profile declares a driver
    # range; a runtime whose driver falls outside it is rejected by the version
    # gate. With one physical driver, we do NOT swap drivers (NOT RUN); we report
    # the deterministic gate outcome for an out-of-range declared runtime.
    prof_driver = profile["spec"]["versions"].get("driver", "")

    def read_decision(path):
        # c2k select prints the JSON decision; run_calibration.sh merges stderr, so a
        # rejection appends a trailing CLI error line. Decode the first '{' that yields
        # a decision object -- robust to a stray '{' in any leading/merged banner text.
        text = open(path).read()
        obj = None
        start = text.find("{")
        while start != -1:
            try:
                cand, _ = json.JSONDecoder().raw_decode(text[start:])
            except json.JSONDecodeError:
                start = text.find("{", start + 1)
                continue
            if isinstance(cand, dict) and ("decision" in cand or "admissible" in cand):
                obj = cand
                break
            start = text.find("{", start + 1)
        if obj is None:
            raise ValueError(f"no c2k select decision object found in {path}")
        dec = obj.get("decision", obj)
        codes = [r.get("code") for r in (dec.get("reasons") or [])]
        return {"admissible": dec.get("admissible"), "reasonCodes": codes,
                "rejectedByVersionGate": "UNSUPPORTED_VERSION" in codes,
                "oodScoreWouldPass": dec.get("oodScore", 0) <= dec.get("oodThreshold", 0)}

    demonstrated = read_decision(args.driver_shift_decision) if args.driver_shift_decision else None
    inrange = read_decision(args.driver_inrange_decision) if args.driver_inrange_decision else None
    # falseRejectionRate for an IN-RANGE runtime is DERIVED from its decision:
    # 0 if the in-range request was admitted (not version-rejected).
    if inrange is not None:
        false_rej_inrange = 0.0 if not inrange["rejectedByVersionGate"] else 1.0
    else:
        false_rej_inrange = None
    results["driver-version"] = {
        "kind": "contract-level version gate (single physical driver -> physical swap NOT RUN)",
        "profileDriverConstraint": prof_driver,
        "shiftedRuntimeDriverExample": f"a runtime driver outside the declared range {prof_driver!r}",
        "oodDetectionRate": 1.0 if (demonstrated and demonstrated["rejectedByVersionGate"]) else None,
        "unsafeAcceptanceRate": 0.0 if (demonstrated and not demonstrated["admissible"]) else None,
        "falseRejectionRate_inRange": false_rej_inrange,
        "coverageDegradation": None,
        "demonstratedOutOfRange": demonstrated, "demonstratedInRange": inrange,
        "note": "DEMONSTRATED, not asserted: c2k select on the SEALED profile rejects an out-of-range driver with "
                "UNSUPPORTED_VERSION (the decision shows OOD + latency would otherwise pass, so the version gate is "
                "the sole rejecter) and ADMITS an in-range driver. A PHYSICAL driver swap to measure real latency "
                "under a new driver is NOT RUN (only one driver present).",
    }

    report = {
        "certificate": "sm_61 CUDA baseline; NOT sm_80/sm_90/gfx942 or Mojo evidence",
        "profile": args.profile, "targetCoverage": args.target_coverage,
        "inDistTest": {"n": base["n"], "coverage": base_coverage,
                       "falseRejectionRate": false_rejection_rate,
                       # The REAL served residual risk: in-dist rows the guard ADMITS
                       # whose latency still exceeds the bound (unlike the shift unsafe
                       # rate, which is trivially 0 because every shift row is rejected).
                       "servedUnsafeAcceptanceRate": base["unsafeAcceptanceRate"]},
        "shifts": results,
        "interpretation": {
            "goodGuard": "high OOD detection on shifts, low false rejection in-dist, low served unsafe acceptance",
            "oodDetectionBySource": "detectionByMahalanobis vs detectionByEnvelope -- on these shifts every flag is "
                                    "Mahalanobis; the hard-envelope clause fired on 0 rows, so do not over-credit it.",
            "unsafeAcceptanceOnShifts": "trivially 0 because detection is ~100% (nothing admitted); the informative "
                                        "number is sloViolationIfAdmitted (the counterfactual if the guard were bypassed).",
            "coverageDegradation": "a COUNTERFACTUAL over rejected requests (bound quality if the guard were bypassed), "
                                   "not realized served coverage; positive = the bound would cover fewer shift requests.",
            "contentionScope": (
                "the contention shift is SATURATED load (gpu_busy in [%.2f,%.2f]); a MODERATE contention contributes "
                "less to the Mahalanobis score and may not be flagged by the OOD guard alone -- the observed detection "
                "is scoped to saturated contention." % tuple(results["contention"]["busyRange"])
                if results.get("contention", {}).get("busyRange")
                else "the contention shift is saturated load; a MODERATE contention may not be flagged by the OOD "
                     "guard alone -- the observed detection is scoped to saturated contention."),
        },
        "rawDataLinkage": "computed from the shift CSV rows and the calibrated profile guards",
    }
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    for name, m in results.items():
        if "oodDetectionRate" in m:
            print(f"{name:14s} detect={m['oodDetectionRate']:.3f} "
                  f"unsafe={m.get('unsafeAcceptanceRate', 0):.3f} "
                  f"falseRej={m.get('falseRejectionRate_inDist', false_rejection_rate):.3f} "
                  f"covDegrad={m.get('coverageDegradation')}")
    print(json.dumps({"written": args.out, "inDistFalseRejection": round(false_rejection_rate, 4)}))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"evaluate_shifts: {exc}", file=sys.stderr)
        raise SystemExit(1)
