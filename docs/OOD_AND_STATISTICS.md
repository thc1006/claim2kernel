# OOD and statistical validity

## 1. Valid statistical claim

Claim2Kernel makes only this claim:

> A one-sided latency certificate is statistically calibrated for marginal
> coverage under exchangeability and the explicitly declared workload and
> interference envelope.

It does not claim hard real-time execution, conditional coverage for every
feature vector, validity after distribution shift, or universal OOD detection.

## 2. Mandatory data separation

The calibration CSV requires:

```text
sample_id, group_id, split, <numeric features...>, latency_us, numerical_error
```

Enforced controls:

- `sample_id` is globally unique;
- one `group_id` cannot occur in more than one split;
- split names are exactly `train`, `calibration`, or `test`;
- all features and outcomes are finite;
- latency and numerical error are non-negative;
- columns must exactly match the selected feature set;
- file size and row count are bounded.

A group should represent a correlation unit such as one trace, radio run,
node/driver configuration, site, or time block. Splitting individual samples
from one correlated run across sets is prohibited.

## 3. Latency model

1. Fit a standardized ridge model on `train` only.
2. Compute one-sided residuals `y - y_hat` on `calibration` only.
3. Choose either:
   - split-conformal order statistic `ceil((n+1)q)`, or
   - one-sided nonparametric tolerance order statistic for content `q` and
     confidence `γ`.
4. Clamp a negative residual bound to zero, which is conservative.
5. Evaluate observed coverage once on the frozen independent test split.
6. Refuse release when observed test coverage is below the target.

The test gate is evidence, not a new mathematical guarantee. Repeatedly tuning
and retesting against the same holdout invalidates its role; preregister the
pipeline and rotate the test set after a failed release attempt.

## 4. Numerical accuracy

The v1alpha1 numerical certificate uses the maximum calibration error as the
bound and requires the independent test maximum not to exceed it. It is
conservative but not a universal proof for unseen inputs. Production studies
should also report application-level metrics such as EVM, spectral-efficiency
loss, beamforming gain, solver residual, and failure rates.

## 5. OOD guard

The implementation fits a regularized covariance on training features, checks
conditioning, computes Mahalanobis scores, and sets a split-conformal threshold
on calibration scores. The independent in-distribution test inlier rate must
meet the target.

This verifies coverage of the declared inlier population. It does **not** prove
that every foreign distribution will be detected. Mahalanobis distance can miss
near-OOD, multimodal, manifold, semantic, or adversarial shifts.

Defense order:

1. reject undeclared features and categories;
2. reject hard range and cross-feature violations;
3. reject interference outside the measured envelope;
4. reject version/device mismatches;
5. apply the calibrated Mahalanobis inlier guard;
6. monitor post-deployment drift and revoke/recalibrate profiles.

## 6. OOD evaluation matrix

A publishable evaluation should include:

- range extrapolation and unseen categorical modes;
- new antenna/UE/batch relations;
- contention beyond the calibrated load envelope;
- driver, firmware, compiler, and architecture changes;
- MIG/full-GPU partition changes;
- thermal/power throttling and memory pressure;
- temporal and site shift;
- near-OOD points with low Mahalanobis distance;
- covariance ill-conditioning and singular features;
- malicious NaN/Infinity, duplicate keys, huge dimensions, and integer overflow.

Report false-accept and false-reject rates separately. Do not summarize OOD
quality with only the inlier coverage target.

## 7. Hardware calibration tooling

`tools/calibration/` implements sections 1-6 against real hardware and seals the
result. `measure_rzf_hardware.py` collects per-sample latency and numerical error by
running the kernel under measured contention over continuous random in-envelope
shapes, grouped by measurement session. `certify_rzf.py` fits, calibrates, and tests
as above and emits a `KernelProfile`; `evaluate_shifts.py` produces the section 6
matrix; `report_certificate.py` links every number back to the measurement table by
digest; `run_calibration.sh` runs the whole chain and signs the profile. Raw
measurements are retained and regenerable, never synthetic.

Two refinements over the bare description in section 3:

- **Calibration margin.** The tolerance bound is calibrated to a content
  (`--bound-content`, default `coverage + 0.03`) at or above the certified coverage
  claim (`--coverage`). Because a bound calibrated to content *c* yields test coverage
  approximately *c*, a gate placed exactly at the certified coverage is a coin flip on
  measurement noise; the margin lifts the observed point clear of the target so the
  section-3 gate is reproducible. The residual bound only moves in the more
  conservative direction, and the certified claim is never lowered.

- **Design-effect adjustment for clustering.** Calibration rows are correlated within
  a session (for example, a per-session contention level feeds the Mahalanobis
  distance, so OOD scores cluster more strongly than latency residuals). The tolerance
  order statistic is chosen on the effective sample size `n / DEFF`, where
  `DEFF = 1 + (m0 - 1) * ICC` from the by-session intra-class correlation. This
  recovers the i.i.d. bound when ICC is zero and is more conservative otherwise,
  keeping the guarantee clustering-robust. The session cluster-bootstrap and
  Clopper-Pearson lower bounds are reported as sampling uncertainty; a coverage caveat
  is recorded on the profile when a cluster bound falls below the certified coverage.

The reference measurements here are an sm_61 CUDA baseline on a non-target GPU; the
report marks target-GPU, Mojo, container, and physical driver-swap results as NOT RUN.
