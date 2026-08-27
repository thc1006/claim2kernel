#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Reproduce the RZF sm_61 CUDA-baseline hardware calibration + conformal
# certificate end to end. Every number in the report is produced by these
# commands from REAL measurements on the local GPU.
#
# HONESTY: the device is a GeForce GTX 1050 (sm_61) -- a real but NON-TARGET GPU.
# The result is an "sm_61 CUDA baseline" certificate; it is NOT evidence for the
# declared targets (NVIDIA sm_80/sm_90, AMD gfx942) or for the Mojo kernel.
#
# The independent-test gate can FAIL CLOSED on a fresh holdout (that is the point
# of an independent test). This script handles both outcomes: on success it seals
# and signs the profile and evaluates shifts; on a fail-closed certificate it skips
# sealing and still emits the honest report documenting the failure, then exits 2.
#
# Prereqs: an NVIDIA GPU + nvcc; Python with numpy + jsonschema (uv recommended);
# Go (for the c2k CLI). Usage:
#   ./tools/calibration/run_calibration.sh              # default seed
#   SEED=99260821 ./tools/calibration/run_calibration.sh   # FRESH untouched holdout
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
OUT="$ROOT/artifacts/calibration"
SEAL="$OUT/seal"
PY="${PY:-$ROOT/.venv/bin/python}"
[ -x "$PY" ] || PY=python3
mkdir -p "$OUT" "$SEAL/keys"

# Seeds. Override SEED to measure a genuinely fresh, untouched holdout (the honest
# response to a fail-closed gate -- never tweak a threshold and reuse a failed set).
SEED="${SEED:-20260821}"
SEED_SHAPE=$(( SEED + 10000000 ))
SEED_CONT=$(( SEED + 20000000 ))
# The certificate is calibrated to bound-content 0.98 (>= the certified coverage
# 0.95) so the strict cluster-LCB gate is reproducibly met; the coverage CLAIM
# stays 0.95 and the residual bound is only ever MORE conservative, never looser.
COVERAGE=0.95
BOUND_CONTENT=0.98
DEADLINE_US=2500

# 0. Build the CUDA backend for the local GPU (auto-detects the arch).
./kernels/cuda/build.sh "$ROOT/artifacts/rzf"
# nvcc emits the .so with a umask-dependent mode; bind_artifact rejects a group/
# world-writable artifact, so normalize to 0755 for reproducibility across hosts.
chmod 0755 "$ROOT/artifacts/rzf/libc2k_rzf_cuda.so"
export C2K_RZF_LIB="$ROOT/artifacts/rzf/libc2k_rzf_cuda.so"
SRC="sha256:$(sha256sum kernels/cuda/rzf_cuda.cu | cut -d' ' -f1)"
go build -trimpath -o "$SEAL/c2k" ./cmd/c2k

run_py() { PYTHONPATH=tools/calibration "$PY" "$@"; }

# 1. Real measurements: calibration (continuous random exchangeable features,
#    session groups, group-aware split) + the two measured shifts. The per-row
#    deadline annotation matches the certificate deadline for consistency.
run_py tools/calibration/measure_rzf_hardware.py --mode calibration \
  --sessions-per-level 30 --session-rows 40 --seed "$SEED" --deadline-us "$DEADLINE_US" --out-dir "$OUT"
run_py tools/calibration/measure_rzf_hardware.py --mode shift-shape \
  --sessions-per-level 8 --session-rows 30 --seed "$SEED_SHAPE" --deadline-us "$DEADLINE_US" --out-dir "$OUT"
run_py tools/calibration/measure_rzf_hardware.py --mode shift-contention \
  --sessions-per-level 12 --session-rows 30 --seed "$SEED_CONT" --deadline-us "$DEADLINE_US" --out-dir "$OUT"

# 2. Honest sm_61 CUDA-baseline template (target/artifact/versions/assertions).
OUT="$OUT" run_py - <<'PYEOF'
import json, os, pathlib
out = pathlib.Path(os.environ["OUT"])
t = json.load(open("examples/profile-rzf-template.json"))
t["metadata"]["name"] = "rzf-cuda-sm61-baseline"
t["spec"]["target"] = {"backend": "cuda", "vendor": "nvidia", "architecture": "sm_61",
                        "deviceClass": "gpu.nvidia.com"}
so = pathlib.Path("artifacts/rzf/libc2k_rzf_cuda.so")
t["spec"]["artifact"] = {"path": "artifacts/rzf/libc2k_rzf_cuda.so", "digest": "sha256:" + "0" * 64,
                         "sizeBytes": so.stat().st_size, "maxBytes": 268435456, "protocol": "stdin-json-v1"}
t["spec"]["versions"] = {"driver": ">=580.0.0,<581.0.0", "cuda": ">=12.0.0,<13.0.0",
                         "kubernetes": ">=1.36.0,<1.38.0"}
t["spec"]["deviceAssertions"] = [
    {"attribute": "claim2kernel.dev/architecture", "op": "eq", "value": "sm_61"},
    {"attribute": "claim2kernel.dev/healthy", "op": "eq", "value": True},
    {"attribute": "claim2kernel.dev/memory-bytes", "op": "gte", "value": 2147483648}]
t["spec"]["provenance"]["notes"] = "sm_61 CUDA baseline on a real GTX 1050. NOT a target or Mojo result."
json.dump(t, open(out / "baseline-template.json", "w"), indent=2)
PYEOF

# 3. Rigorous certificate: train-fit; design-effect-adjusted calibration tolerance
#    bounds (bound-content >= certified coverage for margin); test-only gate on the
#    observed coverage (the noisy cluster-LCB is reported as uncertainty, not gated);
#    marginal vs conditional coverage. May FAIL CLOSED -- captured, not fatal.
set +e
run_py tools/calibration/certify_rzf.py \
  --template "$OUT/baseline-template.json" --csv "$OUT/calibration-input.csv" \
  --out "$OUT/profile-rzf-sm61-calibrated.json" --report "$OUT/calibration-report.json" \
  --coverage "$COVERAGE" --bound-content "$BOUND_CONTENT" --confidence 0.95 \
  --deadline-us "$DEADLINE_US" --error-budget 1e-3 \
  --compiler "nvcc 12.0 (CUDA); measured kernel is CUDA sm_61, NOT Mojo" \
  --source-digest "$SRC" --calibrated-at 2026-08-27T00:00:00Z
CERT_RC=$?
set -e

if [ "$CERT_RC" -eq 0 ]; then
  # 4. Bind the real CUDA .so, seal, keygen, sign, verify. keygen uses O_EXCL, so
  #    clear any prior key material first to keep the script re-runnable in place.
  run_py tools/calibration/bind_artifact.py \
    --profile "$OUT/profile-rzf-sm61-calibrated.json" --artifact artifacts/rzf/libc2k_rzf_cuda.so \
    --root artifacts/rzf --source kernels/cuda/rzf_cuda.cu --dataset "$OUT/calibration-input.csv" \
    --compiler "nvcc 12.0 (CUDA sm_61 baseline)" --out "$SEAL/profile-bound.json"
  "$SEAL/c2k" seal --profile "$SEAL/profile-bound.json" --out "$SEAL/profile-sealed.json" --at 2026-08-27T00:01:00Z
  rm -f "$SEAL/keys/signing-private.pem" "$SEAL/keys/signing-public.pem"
  "$SEAL/c2k" keygen --private "$SEAL/keys/signing-private.pem" --public "$SEAL/keys/signing-public.pem" >/dev/null
  "$SEAL/c2k" sign --profile "$SEAL/profile-sealed.json" --private-key "$SEAL/keys/signing-private.pem" \
    --out "$SEAL/profile-signature.json" --at 2026-08-27T00:02:00Z
  "$SEAL/c2k" verify-signature --profile "$SEAL/profile-sealed.json" --signature "$SEAL/profile-signature.json" \
    --public-key "$SEAL/keys/signing-public.pem" --at 2026-08-27T00:03:00Z >/dev/null
  "$SEAL/c2k" validate --profile "$SEAL/profile-sealed.json" --sealed >/dev/null

  # 5. Driver/runtime version shift: demonstrate the version gate on the SEALED
  #    profile (a physical driver swap is NOT RUN -- only one driver present).
  OUT="$OUT" SEAL="$SEAL" run_py - <<'PYEOF'
import json, os
out, seal = os.environ["OUT"], os.environ["SEAL"]
prof = json.load(open(f"{seal}/profile-sealed.json"))
json.dump({"apiVersion": "claim2kernel.dev/v1alpha1", "kind": "KernelCatalog",
           "metadata": {"name": "rzf-sm61-cat"}, "profiles": [prof]},
          open(f"{seal}/catalog-sealed.json", "w"), indent=2)
json.dump({"apiVersion": "claim2kernel.dev/v1alpha1", "kind": "KernelRequest",
           "metadata": {"name": "driver-shift"},
           "spec": {"deadlineUS": 100000, "safetyMarginUS": 10, "maxNumericalError": 0.01,
                    "inputs": {"antennas": 64, "ues": 8, "batch": 4, "mode": "rzf"},
                    "interference": {"gpu_busy": 0.2},
                    "versions": {"driver": "590.0.0", "cuda": "12.0.5", "kubernetes": "1.36.3"}}},
          open(f"{out}/request-driver-shift.json", "w"), indent=2)
r = json.load(open(f"{out}/request-driver-shift.json"))
r["metadata"]["name"] = "driver-inrange"; r["spec"]["versions"]["driver"] = "580.5.0"
json.dump(r, open(f"{out}/request-driver-inrange.json", "w"), indent=2)
PYEOF
  "$SEAL/c2k" select --catalog "$SEAL/catalog-sealed.json" --request "$OUT/request-driver-shift.json" \
    --phase plan --at 2026-08-27T00:05:00Z > "$SEAL/driver-shift-decision.json" 2>&1 || true
  "$SEAL/c2k" select --catalog "$SEAL/catalog-sealed.json" --request "$OUT/request-driver-inrange.json" \
    --phase plan --at 2026-08-27T00:05:00Z > "$SEAL/driver-inrange-decision.json" 2>&1 || true

  # 6. Distribution-shift safety metrics (OOD detection / false-reject / unsafe
  #    accept / coverage degradation) from the real shift measurements.
  run_py tools/calibration/evaluate_shifts.py \
    --profile "$OUT/profile-rzf-sm61-calibrated.json" --in-dist-test-csv "$OUT/calibration-input.csv" \
    --shape-shift-csv "$OUT/shift-shape.csv" --contention-shift-csv "$OUT/shift-contention.csv" \
    --driver-shift-decision "$SEAL/driver-shift-decision.json" \
    --driver-inrange-decision "$SEAL/driver-inrange-decision.json" --out "$OUT/shift-report.json"
else
  echo "certify FAILED CLOSED (rc=$CERT_RC): no certificate issued; skipping seal/sign/shift evaluation." >&2
fi

# 7. Assemble the human-readable statistical report (links every number to raw
#    data). Renders both the issued and the fail-closed outcome honestly.
run_py tools/calibration/report_certificate.py --out-dir "$OUT" --report "$OUT/CALIBRATION_REPORT.md"

if [ "$CERT_RC" -ne 0 ]; then
  echo "{\"done\": true, \"certificateIssued\": false, \"report\": \"$OUT/CALIBRATION_REPORT.md\"}"
  exit 2
fi
echo "{\"done\": true, \"certificateIssued\": true, \"report\": \"$OUT/CALIBRATION_REPORT.md\"}"
