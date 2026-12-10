# Validation record and remaining scope

## Implemented estimators

The repository contains two implementations of the same error-state extended Kalman filter over stacked `6N` camera extrinsics:

- `include/de/ekf.hpp`: the CPU reference, with analytic Jacobians, a random-walk drift model, Joseph-form covariance updates, and a chi-square innovation gate applied before any state change.
- `src/ekf.cu` and `include/de/ekf_gpu.hpp`: a persistent CUDA implementation. One launch processes the sequence while nominals and the `6N x 6N` covariance remain resident in one block's shared memory. For the current three-camera case, the covariance is 18x18.

Both paths support detect-before-correct operation. In that mode the nominal trajectory remains bitwise untouched and only the misfit statistic is reported.

## Synthetic drift results

On the reference synthetic sequences, the filtered drift error was `1.7554e-03` versus `2.5712e-02` without correction, a **14.7x reduction**. These are synthetic results only. No EuRoC numerical result exists.

With 10% gross outliers, the gated error was `1.7355e-03`, versus `5.1026e-02` without the gate. The GPU accepted the same observations as the CPU reference across all 6,000 observations.

Additional checks recorded in the tests:

- Device Jacobians differed from numerical differentiation by `3.8e-10`; the reference check measured `7.3e-10` under the same gate.
- Covariance remained symmetric and positive semidefinite over 5,000 steps, with minimum eigenvalue `2.2e-07`.
- Detect-before-correct misfit was `6.156` on the clean sequence and `7742.052` on the drifting sequence.
- Every tested rejection path left the state bitwise untouched.
- Maximum GPU-versus-CPU covariance difference was `2.6e-19` over 2,000 steps and `2.2e-18` over 5,000 steps.

CTest has two targets. The GPU suite contributes 29 checks. These are correctness results; no GPU performance claim has been measured.

## CPU reference hardening

The CPU suite contains 25 checks. In addition to the drift and outlier cases, it covers invalid camera indices, non-finite measurements, non-positive-definite observation noise, negative or NaN time steps and process densities, wrong-sized nominals, updates before initialization, and degenerate rig sizes.

One fixed defect allowed a NaN residual through the rejection test because `NaN > threshold` is false. Every rejection path is now explicit.

The SE(3) series threshold was raised from `1e-12` to `1e-4` after closed-form coefficients collapsed to exactly zero below approximately `1.5e-8`. The worst translation round-trip error across the antipode and both sides of the switch improved from `8.7e-11` to `7.7e-15`.

## Planned work, not current capabilities

- WMMA Joseph-form updates for batched symmetric 18x18 covariance matrices.
- One-bit Hamming nearest-neighbor matching with XOR/popcount and a fused top-two/Lowe-ratio epilogue.
- EuRoC ground-truth drift injection and an end-to-end drift benchmark with JSON timing output.

The CPU matcher comparison target is 30 to 80 ms per pair, but there is no matcher implementation or benchmark result here yet.

The evaluation criteria remain explicit: report the drift change against no correction on synthetic and EuRoC data, and report the result if a future one-bit matcher loses to plain CPU AKAZE matching.

## Dataset caveat

`data/fetch_euroc.sh` targets the ASL EuRoC format and defaults to `V1_01`. On 2026-10-28, `robotics.ethz.ch` was unreachable on ports 80 and 443. The script was committed without a successful fetch. Verify the URL before relying on it.
