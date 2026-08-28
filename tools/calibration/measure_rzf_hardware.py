#!/usr/bin/env python3
"""Collect REAL RZF latency measurements on the local GPU for calibration.

Genuine per-sample hardware measurements (never synthetic): the CUDA RZF kernel
run through the c2k_rzf C ABI on the local device, under MEASURED GPU contention,
in warm / cold / warm-up states, over CONTINUOUS RANDOM in-envelope features.

Why random features (not a fixed grid): the conformal latency + OOD guarantees
require the calibration and test rows to be EXCHANGEABLE draws from one feature
distribution. A fixed grid replicated N times is not sample-exchangeable (its
effective size is the number of grid points), which makes the OOD coverage a
function of a few points. Each row here draws a fresh random shape; contention is
a per-session load level; rows are grouped by SESSION (the temporal correlation
unit) and whole sessions -- never split -- go to train | calibration | test.

HONESTY: the local device is an NVIDIA GeForce GTX 1050 (sm_61) -- a real but
NON-TARGET GPU. Any certificate is an "sm_61 CUDA baseline"; NOT evidence for the
declared targets (sm_80/sm_90/gfx942) or the Mojo kernel. Contention
(`interference.gpu_busy`) is MEASURED from nvidia-smi, not assumed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "kernels" / "host"))
sys.path.insert(0, str(_ROOT / "kernels" / "rzf"))

from rzf_host import open_backend, C2K_RZF_OK  # noqa: E402
from rzf_reference import metrics, rzf_precoder  # noqa: E402

ALPHA = 0.1
MONO = getattr(time, "CLOCK_MONOTONIC_RAW", time.CLOCK_MONOTONIC)
ENVELOPE_BUSY_MAX = 0.8  # template interference.gpu_busy maximum

# Contention levels: (label, stressor batch intensity or None, duty-cycle sleep
# ms). Duties are chosen to land MEASURED gpu_busy across [~0, ~0.65], all inside
# the declared envelope (<=0.8). The saturating level is for the contention shift.
CALIBRATION_CONTENTION = [
    ("c0-idle", None, 0.0), ("c1", 6, 12.0), ("c2", 8, 6.0),
    ("c3", 12, 2.5), ("c4", 16, 1.0), ("c5", 24, 0.4),
]
SHIFT_CONTENTION = [("saturated", 48, 0.0)]  # saturating load; drives gpu_busy toward/at the 0.8 envelope


def now_ns() -> int:
    return time.clock_gettime_ns(MONO)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def nvsmi(query: str) -> str:
    out = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
                         capture_output=True, text=True, timeout=15, check=True)
    return out.stdout.strip().splitlines()[0].strip()


def gpu_util_percent() -> float:
    try:
        return float(nvsmi("utilization.gpu").rstrip(" %"))
    except Exception:
        return float("nan")


def capture_env(lib_path: Path, mojo_version: str) -> dict:
    name, uuid, cc, drv, vbios, mem = [s.strip() for s in
        nvsmi("name,uuid,compute_cap,driver_version,vbios_version,memory.total").split(",")]
    nvcc = "unknown"
    try:
        v = subprocess.run(["nvcc", "--version"], capture_output=True, text=True, timeout=10)
        for ln in v.stdout.splitlines():
            if "release" in ln:
                nvcc = ln.strip()
    except Exception:
        pass
    return {
        "gpu_name": name, "gpu_uuid": uuid, "compute_cap": cc,
        "driver_version": drv, "firmware_version": vbios, "gpu_memory_total": mem,
        "nvcc_version": nvcc, "os_version": f"{platform.system()} {platform.release()}",
        "kernel_version": platform.release(),
        "python": platform.python_version(), "numpy": np.__version__,
        "mojo_version": mojo_version,
        "artifact_path": str(lib_path), "artifact_digest": sha256_file(lib_path),
        "kernel_source_digest": sha256_file(_ROOT / "kernels" / "cuda" / "rzf_cuda.cu"),
        "abi_header_digest": sha256_file(_ROOT / "kernels" / "include" / "c2k_rzf.h"),
        "container_digest": "NOT RUN: no container image built in this environment",
        "measured_on": "sm_61 CUDA baseline (real GTX 1050); NOT a target GPU, NOT the Mojo kernel",
    }


class BusySampler:
    """Background thread sampling nvidia-smi GPU utilization; the mean over a
    window is the session's measured `interference.gpu_busy`."""

    def __init__(self, period_s: float = 0.05):
        self.period = period_s
        self._samples: list[float] = []
        self._run = False
        self._t: threading.Thread | None = None

    def _loop(self):
        while self._run:
            u = gpu_util_percent()
            if u == u:
                self._samples.append(u / 100.0)
            time.sleep(self.period)

    def start(self):
        self._samples = []
        self._run = True
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def stop(self) -> float:
        self._run = False
        if self._t:
            self._t.join(timeout=1.0)
        return float(np.mean(self._samples)) if self._samples else 0.0


def rand_channel(b, u, n, seed):
    rng = np.random.default_rng(seed)
    return ((rng.normal(size=(b, u, n)) + 1j * rng.normal(size=(b, u, n))) / np.sqrt(2)).astype(np.complex64)


def random_shape(rng: np.random.Generator, mode: str) -> tuple[int, int, int]:
    """Continuous random in-envelope shape. `calibration`/`shift-contention` draw
    from the calibrated cloud; `shift-shape` draws from an UNSEEN region."""
    if mode == "shift-shape":
        antennas = int(rng.integers(180, 257))          # much wider arrays
        ues = int(rng.integers(1, min(4, antennas)))    # and far fewer users
        batch = int(rng.integers(40, 121))              # much larger batches
    else:
        antennas = int(rng.integers(16, 161))
        ues = int(rng.integers(2, min(48, antennas) + 1))
        batch = int(rng.integers(1, 25))
    return batch, ues, antennas


def stress_forever(intensity: int, sleep_ms: float):
    be = open_backend(intensity, 32, 256)
    if be is None:
        # Make silent contention loss observable: if the child cannot see the
        # backend .so, this level runs at ~idle and the measured gpu_busy will show it.
        print("stress child: no backend .so visible; contention level runs at idle",
              file=sys.stderr)
        return
    h = rand_channel(intensity, 32, 256, 999)
    with be:
        while True:
            be.run(h, ALPHA)
            if sleep_ms > 0:
                time.sleep(sleep_ms / 1000.0)


FULL_COLUMNS = [
    "sample_id", "group_id", "split",
    "input.antennas", "input.ues", "input.batch", "interference.gpu_busy",
    "latency_us", "numerical_error",
    "artifact_digest", "container_digest", "gpu_uuid", "driver_version",
    "firmware_version", "compute_cap", "nvcc_version", "mojo_version",
    "kernel_version", "os_version", "kernel_ms", "h2d_ms", "d2h_ms",
    "event_timed", "warm_cold", "backend", "status_all_ok", "deadline_us",
    "timestamp", "run_seed",
]
PROJECTION_COLUMNS = FULL_COLUMNS[:9]


def build_row(sid, gid, split, shape, gpu_busy, e2e_us, timing, ok, rel, env, wc, seed, deadline):
    b, u, n = shape
    return {
        "sample_id": sid, "group_id": gid, "split": split,
        "input.antennas": n, "input.ues": u, "input.batch": b,
        "interference.gpu_busy": round(gpu_busy, 4), "latency_us": round(e2e_us, 4),
        "numerical_error": float(rel) if ok else 1.0,
        "artifact_digest": env["artifact_digest"], "container_digest": env["container_digest"],
        "gpu_uuid": env["gpu_uuid"], "driver_version": env["driver_version"],
        "firmware_version": env["firmware_version"], "compute_cap": env["compute_cap"],
        "nvcc_version": env["nvcc_version"], "mojo_version": env["mojo_version"],
        "kernel_version": env["kernel_version"], "os_version": env["os_version"],
        "kernel_ms": round(timing["kernelMs"], 6), "h2d_ms": round(timing["h2dMs"], 6),
        "d2h_ms": round(timing["d2hMs"], 6), "event_timed": int(timing["eventTimed"]),
        "warm_cold": wc, "backend": env.get("backend", "cuda"),
        "status_all_ok": int(ok), "deadline_us": deadline,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "run_seed": seed,
    }


def measure_session(be, rng, session_rows, mode, busy, env, gid, deadline, seed):
    """One session-block: warm-up (excluded), then `session_rows` warm samples,
    each a fresh random shape. gpu_busy is the mean utilization over the block."""
    rows = []
    busy.start()
    # warm-up (retained separately, excluded from splits)
    for _ in range(3):
        b, u, n = random_shape(rng, mode)
        be.run(rand_channel(b, u, n, int(rng.integers(1, 2**31))), ALPHA)
    per = []
    for _ in range(session_rows):
        b, u, n = random_shape(rng, mode)
        rseed = int(rng.integers(1, 2**31))
        h = rand_channel(b, u, n, rseed)
        ref = rzf_precoder(h, ALPHA, np.complex128)
        t0 = now_ns()
        w, status, timing = be.run(h, ALPHA)
        e2e = (now_ns() - t0) / 1e3
        ok = bool((status == C2K_RZF_OK).all())
        rel = float(metrics(ref, w, h)["relativeL2"])
        per.append(((b, u, n), e2e, timing, ok, rel, rseed))
    gpu_busy = busy.stop()
    for i, (shape, e2e, timing, ok, rel, rseed) in enumerate(per):
        rows.append(build_row(f"{gid}-w-{i:04d}", gid, "PENDING", shape, gpu_busy, e2e,
                              timing, ok, rel, env, "warm", rseed, deadline))
    return rows


def assign_splits(groups, seed):
    rng = np.random.default_rng(seed)
    order = list(groups); rng.shuffle(order)
    n = len(order); n_tr = int(round(n * 0.5)); n_ca = int(round(n * 0.25))
    return {g: ("train" if i < n_tr else "calibration" if i < n_tr + n_ca else "test")
            for i, g in enumerate(order)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stress", type=int)
    p.add_argument("--stress-sleep", type=float, default=0.0)
    p.add_argument("--mode", choices=("calibration", "shift-shape", "shift-contention"), default="calibration")
    p.add_argument("--out-dir", default=str(_ROOT / "artifacts" / "calibration"))
    p.add_argument("--sessions-per-level", type=int, default=30)
    p.add_argument("--session-rows", type=int, default=40)
    p.add_argument("--cold", type=int, default=30, help="cold-start samples (fresh context each)")
    p.add_argument("--seed", type=int, default=20260821)
    p.add_argument("--deadline-us", type=float, default=1500.0)
    p.add_argument("--backend-lib", default=None)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    if args.stress is not None:
        stress_forever(args.stress, args.stress_sleep)
        return

    contention = SHIFT_CONTENTION if args.mode == "shift-contention" else CALIBRATION_CONTENTION
    if args.mode == "shift-shape":
        contention = [("c0-idle", None, 0.0), ("c3", 12, 2.5)]
    sessions_per_level = 3 if args.smoke else args.sessions_per_level
    session_rows = 12 if args.smoke else args.session_rows

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    mojo_version = os.environ.get("C2K_MOJO_VERSION",
        "Mojo 1.0.0 / MAX 26.5 (installed; NOT the measured kernel -- CUDA is)")
    # Backend sized for the largest random shape any mode can draw.
    be = open_backend(120, 60, 256, lib=args.backend_lib)
    if be is None:
        print(json.dumps({"error": "NOT RUN: no c2k_rzf backend .so present"})); raise SystemExit(2)
    env = capture_env(be.lib_path, mojo_version); env["backend"] = be.backend_name
    busy = BusySampler()
    master = np.random.default_rng(args.seed)
    all_rows: list[dict] = []
    groups: list[str] = []

    with be:
        for cname, intensity, sleep_ms in contention:
            stressor = None
            if intensity is not None:
                stressor = subprocess.Popen(
                    [sys.executable, __file__, "--stress", str(intensity), "--stress-sleep", str(sleep_ms)],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                time.sleep(2.0)
            try:
                for s in range(sessions_per_level):
                    gid = f"sess-{args.mode}-{cname}-{s:03d}"
                    rng = np.random.default_rng(int(master.integers(1, 2**63)))
                    rows = measure_session(be, rng, session_rows, args.mode, busy, env,
                                           gid, args.deadline_us, args.seed)
                    groups.append(gid)
                    all_rows += rows
            finally:
                if stressor:
                    stressor.terminate()
                    try:
                        stressor.wait(timeout=5)
                    except Exception:
                        stressor.kill()

        # Cold-start samples (fresh context each) -- retained in the full table,
        # excluded from the calibration splits.
        cold_rng = np.random.default_rng(args.seed + 7)
        for c in range(0 if args.smoke else args.cold):
            b, u, n = random_shape(cold_rng, "calibration")
            cbe = open_backend(b, u, n, lib=args.backend_lib)
            if cbe is None:
                print(f"cold-{c:04d}: no backend; skipping cold sample", file=sys.stderr)
                continue
            try:
                h = rand_channel(b, u, n, int(cold_rng.integers(1, 2**31)))
                ref = rzf_precoder(h, ALPHA, np.complex128)
                busy.start(); t0 = now_ns()
                w, status, timing = cbe.run(h, ALPHA)
                e2e = (now_ns() - t0) / 1e3; gb = busy.stop()
                ok = bool((status == C2K_RZF_OK).all())
                all_rows.append(build_row(f"cold-{c:04d}", "cold", "excluded", (b, u, n), gb, e2e,
                                          timing, ok, float(metrics(ref, w, h)["relativeL2"]),
                                          env, "cold", args.seed, args.deadline_us))
            finally:
                cbe.close()

    warm_rows = [r for r in all_rows if r["warm_cold"] == "warm"]
    if args.mode == "calibration":
        split_of = assign_splits(sorted(set(groups)), args.seed)
        for r in warm_rows:
            r["split"] = (split_of[r["group_id"]]
                          if float(r["interference.gpu_busy"]) <= ENVELOPE_BUSY_MAX else "excluded-oob")
        full_name, proj_name = "hardware-measurements.csv", "calibration-input.csv"
    else:
        for r in warm_rows:
            r["split"] = "shift"
        full_name, proj_name = f"{args.mode}.csv", None
    calib_rows = [r for r in warm_rows if r["split"] in ("train", "calibration", "test")]

    full = out_dir / full_name
    with full.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FULL_COLUMNS); w.writeheader()
        for r in all_rows:
            w.writerow({k: r[k] for k in FULL_COLUMNS})
    proj_digest = None
    if proj_name:
        proj = out_dir / proj_name
        with proj.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=PROJECTION_COLUMNS); w.writeheader()
            for r in calib_rows:
                w.writerow({k: r[k] for k in PROJECTION_COLUMNS})
        proj_digest = sha256_file(proj)

    counts = {s: sum(1 for r in warm_rows if r["split"] == s)
              for s in (("train", "calibration", "test", "excluded-oob")
                        if args.mode == "calibration" else ("shift",))}
    manifest = {
        "mode": args.mode,
        "measurement": "sm_61 CUDA baseline (real hardware); NOT target/Mojo evidence",
        "featureSampling": "continuous random in-envelope shapes; session-grouped; group-aware split",
        "environment": env, "fullTable": str(full), "fullTableDigest": sha256_file(full),
        "calibrationProjection": (str(out_dir / proj_name) if proj_name else None),
        "calibrationProjectionDigest": proj_digest,
        "totalRows": len(all_rows), "warmRows": len(warm_rows),
        "warmSplitCounts": counts, "groups": len(set(groups)),
        "contention": [c[0] for c in contention], "deadlineUS": args.deadline_us,
        "warmColdBreakdown": {s: sum(1 for r in all_rows if r["warm_cold"] == s)
                              for s in ("warm", "cold")},
        "generatedWith": "tools/calibration/measure_rzf_hardware.py",
    }
    (out_dir / f"measurement-manifest-{args.mode}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"mode": args.mode, "fullTable": str(full),
                      "warmSplitCounts": counts, "totalRows": len(all_rows),
                      "groups": len(set(groups))}, indent=2))


if __name__ == "__main__":
    main()
