#pragma once

// Host interface to the persistent-EKF kernel (src/ekf.cu): the GPU
// realization of the reference filter in include/de/ekf.hpp, gated against
// it check-for-check by tests/test_ekf_gpu.cu. Same state, same math, same
// rejection contract — the kernel keeps the whole filter (nominals plus the
// 6N x 6N covariance) in one thread block's shared memory, so ONE launch
// runs the whole sequence and P never leaves shared memory between frames.
// That residency is the "no library call sequence can express this" claim;
// this rung is correctness-only (no perf claims yet).
//
// Layouts are plain row-major doubles so the upload is a memcpy. Rig size
// is single-digit by design (state dimension 6N, N <= kMaxCams).

#include <vector>

namespace de {

// One matcher-agnostic relative-pose observation (z ~ T_a^-1 T_b) — the
// device upload image of RelPoseObs.
struct GpuObs {
  int cam_a = 0, cam_b = 0;  // observes T_a^-1 T_b; indices into the rig
  double z_R[9] = {0};       // measured rotation, row-major
  double z_t[3] = {0};
  double r[36] = {0};  // 6x6 noise covariance, row-major; must be positive
                       // definite (same contract as the reference)
};

// One predict+update frame: inject q*dt process noise, then process the
// frame's observations in order. dt semantics mirror DriftEkf::predict —
// negative or non-finite dt skips the noise injection (never subtracts
// process noise) and the observations still run.
struct GpuFrame {
  double dt = 0.0;
  int obs_begin = 0, obs_end = 0;  // half-open range into the obs array
};

struct GpuEkfResult {
  std::vector<int> accepted;        // per frame: valid gate-passing count
  std::vector<double> detect_stat;  // per frame: mean r^T R^-1 r over valid
  std::vector<double> nom_trace;    // per frame N*12 post-update nominals
  std::vector<double> nom;          // final nominals, N * 12 (R row-major, t)
  std::vector<double> p;            // final covariance, 6N x 6N row-major
};

// The persistent filter. n_cams <= 0 builds an empty filter that rejects
// every observation; negative/NaN process densities clamp to zero — both
// mirrored from the reference. CUDA failures throw std::runtime_error.
class PersistentGpuEkf {
 public:
  // Shared-memory budget at the cap: 48x48 P + scratch fits the default
  // 48 KB dynamic shared memory limit.
  static constexpr int kMaxCams = 8;

  PersistentGpuEkf(int n_cams, double q_rot, double q_trans);

  bool correct_enabled = true;  // false = detect-before-correct (reference
                                // semantics: gate and statistics run, no
                                // correction, nominals bitwise untouched)

  // nom12: N poses as 12 doubles each (R row-major 9, then t). Wrong-sized
  // vectors are rejected and the previous value kept — the rig is identity
  // poses until the first valid call, so run-before-setNominal is defined.
  void setNominal(const std::vector<double>& nom12);
  const std::vector<double>& nominal() const { return nom0_; }

  // Runs the whole sequence in ONE kernel launch; the state lives in shared
  // memory for the entire sequence. gate_chi2 = 11.07 is the 95% point on
  // 6 dof. Throws std::out_of_range on malformed frame ranges.
  GpuEkfResult run(const std::vector<GpuFrame>& frames,
                   const std::vector<GpuObs>& obs,
                   double gate_chi2 = 11.07) const;

 private:
  int n_;
  double q_rot_, q_trans_;
  std::vector<double> nom0_;  // identity rig until setNominal
};

// --- Exposed for the test suite (finite-difference gates, same pattern as
// gba's edge_residual_jacobian_host) ---

// Device SE(3) self-check against the reference suite's section 1: worst3
// receives {Exp/Log round-trip, adjoint identity, branch-cut sweep} errors
// computed on device with the same draws and thresholds.
void run_se3_selfcheck_gpu(double worst3[3]);

// Device observation Jacobians (the kernel's ha_eff / hb_eff blocks) vs
// numerical differentiation at the given rig (poses 0 and 1 of nom12) and
// measurement z12; returns the worst column error.
double run_jacobian_check_gpu(const std::vector<double>& nom12,
                              const std::vector<double>& z12);

}  // namespace de
