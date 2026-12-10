# drift-estimator

A multi-camera rig is only as stable as its extrinsics: the position and orientation of each camera relative to the others. Slow calibration drift can break sensor fusion even while every individual camera still produces good images.

This repository implements an extended Kalman filter, or EKF, that estimates that drift from external pose observations. An innovation gate rejects inconsistent observations before they can change the state. A detect-before-correct mode reports drift without modifying the nominal calibration.

The CPU reference and a persistent CUDA implementation operate on the stacked extrinsics of `N` cameras. The CUDA path keeps the nominal states and covariance resident in shared memory across the sequence instead of reloading them for separate library calls.

## Synthetic result

On the recorded synthetic random-walk sequences, the filter reduced the drift error from **`2.5712e-02` without correction to `1.7554e-03`**, a **14.7x reduction**. With 10% gross outliers, the innovation-gated error was `1.7355e-03`, compared with `5.1026e-02` for the ungated control.

The CPU and GPU paths accepted the same observations across all 6,000 test observations. Their covariance matrices differed by at most `2.2e-18` over 5,000 steps. CTest has two test targets covering the reference and CUDA implementations.

These are **synthetic correctness results, not EuRoC results or speed measurements**. The current EuRoC fetch script was committed without a successful download, and the end-to-end benchmark remains unimplemented. The exact checks, defect history, and dataset caveat are in [docs/VALIDATION.md](docs/VALIDATION.md).

## How the filter behaves

- The error-state model applies small SE(3) corrections to the current camera poses.
- Joseph-form covariance updates preserve symmetry and positive semidefiniteness.
- Invalid measurements and parameters are rejected explicitly, including NaNs that a simple threshold comparison could otherwise admit.
- Every tested rejection path leaves the state bitwise untouched.
- Detect-before-correct leaves nominals bitwise unchanged and exposes only the misfit statistic.

WMMA covariance updates, one-bit descriptor matching, EuRoC drift injection, and performance benchmarks are planned but not implemented.

## Build and test

Requires CMake, a CUDA toolchain, and Eigen3.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

The public interfaces are `include/de/ekf.hpp`, `include/de/ekf_gpu.hpp`, and `include/de/se3.hpp`. The persistent CUDA implementation is in `src/ekf.cu`.

[docs/VALIDATION.md](docs/VALIDATION.md) carries the full numerical record and the boundary between current code and planned work.
