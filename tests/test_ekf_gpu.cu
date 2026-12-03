// Persistent-EKF kernel gate (CV-7 TODO #1): the CUDA filter of src/ekf.cu
// against the CPU reference oracle (include/de/ekf.hpp) on identical
// synthetic sequences, plus the reference suite's checks re-run device-side.
//
//   1. Device se3 sanity: Exp/Log round-trip, adjoint identity, branch-cut
//      sweep (same draws and thresholds as the reference suite).
//   2. Device observation Jacobians vs numerical differentiation.
//   3. Synthetic drift: GPU tail rig error vs baseline, AND agreement with
//      the reference filter on the same frames (accepted counts match
//      exactly; final P / nominals / detection stats within roundoff).
//   4. Innovation gate under 10% gross outliers, gated vs ungated (GPU).
//   5. P exactly symmetric / PSD over 5000 steps (GPU), plus GPU-vs-CPU
//      agreement on the final covariance.
//   6. Detect-before-correct: nominals bitwise untouched; detection stat
//      separates a drifting rig from a consistent one.
//   7. Input validation, mirrored kernel-side: out-of-range indices,
//      degenerate noise, NaN measurements, bad dt/densities, wrong-sized
//      nominals, degenerate rig sizes — state bitwise untouched.
//   8. Determinism: identical inputs, two runs, bitwise identical state.
//
// The synthetic harness below mirrors tests/test_ekf_cpu_ref.cpp's
// (deliberately — the oracle file stays untouched); the cross-checks of
// section 3 pin the two filters on the same generated frames.

#include <cuda_runtime.h>

#include <Eigen/Dense>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "de/ekf.hpp"
#include "de/ekf_gpu.hpp"

using namespace de;

namespace {

int failures = 0;

void check(bool ok, const std::string& name) {
  std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", name.c_str());
  if (!ok) ++failures;
}

uint64_t sm64(uint64_t& s) {
  uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

double uniform01(uint64_t& s) {
  return static_cast<double>(sm64(s) >> 11) * (1.0 / 9007199254740992.0);
}

double gauss(uint64_t& s) {
  const double u1 = 1e-300 + (1.0 - 1e-300) * uniform01(s);
  return std::sqrt(-2.0 * std::log(u1)) *
         std::cos(6.28318530717958647692 * uniform01(s));
}

Eigen::Matrix<double, 6, 1> gauss6(uint64_t& s) {
  Eigen::Matrix<double, 6, 1> v;
  for (int i = 0; i < 6; ++i) v(i) = gauss(s);
  return v;
}

// The test rig: three cameras, ~25 cm baselines (same as the reference suite).
std::vector<Pose> rigNominals() {
  Pose c0;
  Pose c1{exp3({0.02, -0.03, 0.01}), {0.25, 0.02, 0.03}};
  Pose c2{exp3({-0.015, 0.02, -0.025}), {0.10, -0.18, 0.06}};
  return {c0, c1, c2};
}

struct SimCfg {
  int steps = 2000;
  double dt = 0.1;
  double q_rot = 5e-7;
  double q_trans = 5e-7;
  double s_rot = 2e-3;
  double s_trans = 2e-3;
  double outlier_frac = 0.0;
  double outlier_rad = 0.5;
};

double rigError(const std::vector<Pose>& est, const std::vector<Pose>& tru) {
  double acc = 0.0;
  int cnt = 0;
  for (const auto& [a, b] : {std::pair{0, 1}, {std::pair{0, 2}}, {1, 2}}) {
    const Pose e = est[a].inverse() * est[b];
    const Pose t = tru[a].inverse() * tru[b];
    acc += logSE3(e.inverse() * t).norm();
    ++cnt;
  }
  return acc / cnt;
}

// One generated sequence, consumed identically by the CPU reference and the
// GPU kernel (same frames, same order — the generator replays the reference
// suite's runSim rng call sequence exactly).
struct SimSeq {
  std::vector<double> dt;
  std::vector<std::vector<RelPoseObs>> obs;
  std::vector<std::vector<Pose>> truth;
};

SimSeq generate(const SimCfg& cfg, uint64_t seed) {
  const std::vector<Pose> nom0 = rigNominals();
  std::vector<Pose> tru = nom0;
  uint64_t rng = seed;
  Eigen::Matrix<double, 6, 6> R = Eigen::Matrix<double, 6, 6>::Identity();
  R.topLeftCorner<3, 3>() *= cfg.s_rot * cfg.s_rot;
  R.bottomRightCorner<3, 3>() *= cfg.s_trans * cfg.s_trans;
  const double sqr_qr = std::sqrt(cfg.q_rot * cfg.dt);
  const double sqr_qt = std::sqrt(cfg.q_trans * cfg.dt);
  SimSeq out;
  for (int k = 0; k < cfg.steps; ++k) {
    for (int i = 0; i < 3; ++i) {
      Eigen::Matrix<double, 6, 1> w = gauss6(rng);
      w.head<3>() *= sqr_qr;
      w.tail<3>() *= sqr_qt;
      tru[i] = tru[i] * expSE3(w);
    }
    std::vector<RelPoseObs> obs;
    for (const auto& [a, b] : {std::pair{0, 1}, {std::pair{0, 2}}, {1, 2}}) {
      RelPoseObs o;
      o.cam_a = a;
      o.cam_b = b;
      o.r = R;
      Eigen::Matrix<double, 6, 1> n = gauss6(rng);
      n.head<3>() *= cfg.s_rot;
      n.tail<3>() *= cfg.s_trans;
      o.t_ab = tru[a].inverse() * tru[b] * expSE3(n);
      if (uniform01(rng) < cfg.outlier_frac) {
        Eigen::Matrix<double, 6, 1> g = Eigen::Matrix<double, 6, 1>::Zero();
        g(0) = cfg.outlier_rad;
        o.t_ab = o.t_ab * expSE3(g);
      }
      obs.push_back(o);
    }
    out.dt.push_back(cfg.dt);
    out.obs.push_back(obs);
    out.truth.push_back(tru);
  }
  return out;
}

std::vector<double> packPose(const Pose& p) {
  std::vector<double> v(12);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) v[3 * i + j] = p.R(i, j);
  for (int i = 0; i < 3; ++i) v[9 + i] = p.t(i);
  return v;
}

Pose unpackPose(const double* v) {
  Pose p;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) p.R(i, j) = v[3 * i + j];
  for (int i = 0; i < 3; ++i) p.t(i) = v[9 + i];
  return p;
}

std::vector<double> packRig(const std::vector<Pose>& rig) {
  std::vector<double> v;
  for (const auto& p : rig) {
    const std::vector<double> pv = packPose(p);
    v.insert(v.end(), pv.begin(), pv.end());
  }
  return v;
}

GpuObs packObs(const RelPoseObs& o) {
  GpuObs g;
  g.cam_a = o.cam_a;
  g.cam_b = o.cam_b;
  const std::vector<double> z = packPose(o.t_ab);
  std::memcpy(g.z_R, z.data(), 9 * sizeof(double));
  std::memcpy(g.z_t, z.data() + 9, 3 * sizeof(double));
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) g.r[6 * i + j] = o.r(i, j);
  return g;
}

struct CpuRun {
  std::vector<int> accepted;
  std::vector<double> detect;
  Eigen::MatrixXd p;
  std::vector<Pose> nom;
  double tail_rig = 0.0;
  double tail_base = 0.0;
};

CpuRun runCpu(const SimSeq& seq, const SimCfg& cfg, bool correct, bool gate_on) {
  const std::vector<Pose> nom0 = rigNominals();
  DriftEkf ekf(3, cfg.q_rot, cfg.q_trans);
  ekf.setNominal(nom0);
  ekf.correct_enabled = correct;
  CpuRun out;
  const int steps = static_cast<int>(seq.dt.size());
  const int tail = std::min(100, steps);
  for (int k = 0; k < steps; ++k) {
    ekf.predict(seq.dt[k]);
    out.accepted.push_back(ekf.update(seq.obs[k], gate_on ? 11.07 : 1e300));
    out.detect.push_back(ekf.detection_stat());
    if (k >= steps - tail) {
      out.tail_rig += rigError(ekf.nominal(), seq.truth[k]);
      out.tail_base += rigError(nom0, seq.truth[k]);
    }
  }
  out.tail_rig /= tail;
  out.tail_base /= tail;
  out.p = ekf.covariance();
  out.nom = ekf.nominal();
  return out;
}

GpuEkfResult runGpu(const SimSeq& seq, const SimCfg& cfg, bool correct,
                    bool gate_on) {
  PersistentGpuEkf ekf(3, cfg.q_rot, cfg.q_trans);
  ekf.setNominal(packRig(rigNominals()));
  ekf.correct_enabled = correct;
  std::vector<GpuFrame> frames;
  std::vector<GpuObs> obs;
  for (size_t k = 0; k < seq.dt.size(); ++k) {
    GpuFrame f;
    f.dt = seq.dt[k];
    f.obs_begin = static_cast<int>(obs.size());
    for (const auto& o : seq.obs[k]) obs.push_back(packObs(o));
    f.obs_end = static_cast<int>(obs.size());
    frames.push_back(f);
  }
  return ekf.run(frames, obs, gate_on ? 11.07 : 1e300);
}

// Mean gauge-free rig error of the GPU nom trace over the last `tail` frames.
double gpuTailRig(const GpuEkfResult& res, const SimSeq& seq, int steps) {
  const int tail = std::min(100, steps);
  double acc = 0.0;
  for (int k = steps - tail; k < steps; ++k) {
    std::vector<Pose> est(3);
    for (int i = 0; i < 3; ++i)
      est[i] = unpackPose(res.nom_trace.data() + (static_cast<size_t>(k) * 3 + i) * 12);
    acc += rigError(est, seq.truth[k]);
  }
  return acc / tail;
}

double maxAbsDiffP(const GpuEkfResult& res, const Eigen::MatrixXd& cpu_p) {
  double w = 0.0;
  for (int i = 0; i < cpu_p.rows(); ++i)
    for (int j = 0; j < cpu_p.cols(); ++j)
      w = std::max(w, std::fabs(res.p[static_cast<size_t>(i) * cpu_p.cols() + j] -
                                cpu_p(i, j)));
  return w;
}

// Max over cams of |Log(nom_gpu^-1 * nom_cpu)|.
double maxNomDiff(const GpuEkfResult& res, const std::vector<Pose>& cpu_nom) {
  double w = 0.0;
  for (size_t i = 0; i < cpu_nom.size(); ++i) {
    const Pose g = unpackPose(res.nom.data() + 12 * i);
    w = std::max(w, logSE3(g.inverse() * cpu_nom[i]).norm());
  }
  return w;
}

bool bitwiseEqual(const std::vector<double>& a, const std::vector<double>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}

}  // namespace

int main() {
  try {
    // --- 1. device se3 sanity ---
    {
      double worst3[3] = {0.0, 0.0, 0.0};
      run_se3_selfcheck_gpu(worst3);
      std::printf("  gpu se3: round-trip %.3e, adjoint %.3e, branch-cut worst %.3e\n",
                  worst3[0], worst3[1], worst3[2]);
      check(worst3[0] < 1e-12, "gpu se3: Exp/Log round-trip");
      check(worst3[1] < 1e-12, "gpu se3: T Exp(d) == Exp(Adj_T d) T");
      check(worst3[2] < 1e-12, "gpu se3: Exp(Log(T)) == T across the branch cuts");
    }

    // --- 2. device Jacobians vs numerical differentiation ---
    {
      uint64_t s = 7;
      const std::vector<Pose> nom = rigNominals();
      const Pose z = nom[0].inverse() * nom[1] * expSE3(gauss6(s) * 1e-3);
      const double worst = run_jacobian_check_gpu(packRig(nom), packPose(z));
      std::printf("  gpu jacobian worst |num - analytic| = %.3e\n", worst);
      check(worst < 1e-5,
            "gpu observation Jacobians match numerical differentiation");
    }

    // --- 3. synthetic drift reduction + GPU-vs-CPU agreement ---
    {
      const SimCfg cfg;
      const SimSeq seq = generate(cfg, 0xDE17);
      const CpuRun cpu = runCpu(seq, cfg, true, true);
      const GpuEkfResult gpu = runGpu(seq, cfg, true, true);
      const double gpu_tail = gpuTailRig(gpu, seq, cfg.steps);
      std::printf("  gpu drift: tail rig-error %.4e (cpu %.4e) vs baseline %.4e\n",
                  gpu_tail, cpu.tail_rig, cpu.tail_base);
      check(gpu_tail < cpu.tail_base / 5.0,
            "gpu EKF reduces synthetic drift >= 5x vs no correction");
      check(gpu_tail < 5e-3, "gpu EKF tail rig error below 5e-3");

      int mismatch = 0;
      for (size_t k = 0; k < cpu.accepted.size(); ++k)
        if (cpu.accepted[k] != gpu.accepted[k]) ++mismatch;
      double d_det = 0.0;
      for (size_t k = 0; k < cpu.detect.size(); ++k)
        d_det = std::max(d_det, std::fabs(cpu.detect[k] - gpu.detect_stat[k]));
      const double d_p = maxAbsDiffP(gpu, cpu.p);
      const double d_nom = maxNomDiff(gpu, cpu.nom);
      std::printf("  gpu-vs-cpu: accepted mismatches %d/%d, max |dP| %.3e, "
                  "max |d nom| %.3e, max |d detect| %.3e\n",
                  mismatch, static_cast<int>(cpu.accepted.size()), d_p, d_nom,
                  d_det);
      check(mismatch == 0, "gpu per-frame accepted counts match the reference exactly");
      check(d_p < 1e-9, "gpu final covariance matches the reference to roundoff");
      check(d_nom < 1e-9, "gpu final nominals match the reference to roundoff");
      check(d_det < 1e-9, "gpu detection stats match the reference to roundoff");
    }

    // --- 4. innovation gate under 10% gross outliers (GPU) ---
    {
      SimCfg cfg;
      cfg.outlier_frac = 0.10;
      const SimSeq seq = generate(cfg, 0x6A7E);
      const CpuRun cpu = runCpu(seq, cfg, true, true);
      const GpuEkfResult gated = runGpu(seq, cfg, true, true);
      const GpuEkfResult raw = runGpu(seq, cfg, true, false);
      const double g_tail = gpuTailRig(gated, seq, cfg.steps);
      const double r_tail = gpuTailRig(raw, seq, cfg.steps);
      std::printf("  gpu gate: tail rig-error gated %.4e (cpu %.4e) vs ungated %.4e\n",
                  g_tail, cpu.tail_rig, r_tail);
      check(g_tail < 5e-3, "gpu gated run stays on the rig under outliers");
      check(r_tail > 3.0 * g_tail,
            "gpu ungated control is contaminated (the gate does the work)");
    }

    // --- 5. P symmetric PSD over 5000 steps (GPU) ---
    {
      SimCfg cfg;
      cfg.steps = 5000;
      const SimSeq seq = generate(cfg, 0x9C0D);
      const CpuRun cpu = runCpu(seq, cfg, true, true);
      const GpuEkfResult gpu = runGpu(seq, cfg, true, true);
      const int D = 18;
      const Eigen::Map<const Eigen::Matrix<double, -1, -1, Eigen::RowMajor>> P(
          gpu.p.data(), D, D);
      const double asym = (P - P.transpose()).cwiseAbs().maxCoeff();
      const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es{
          Eigen::MatrixXd(P)};
      const double min_ev = es.eigenvalues().minCoeff();
      const double d_p = maxAbsDiffP(gpu, cpu.p);
      std::printf("  gpu psd: max asym %.3e, min eigenvalue %.3e, "
                  "max |dP vs cpu| %.3e\n",
                  asym, min_ev, d_p);
      check(asym == 0.0, "gpu P exactly symmetric (re-symmetrized every write)");
      check(min_ev > -1e-12, "gpu P positive semidefinite to roundoff");
      check(d_p < 1e-9, "gpu covariance matches the reference over 5000 steps");
    }

    // --- 6. detect-before-correct (GPU) ---
    {
      const std::vector<Pose> nom0 = rigNominals();
      SimCfg clean_cfg;
      clean_cfg.steps = 400;
      clean_cfg.q_rot = 0.0;
      clean_cfg.q_trans = 0.0;
      SimCfg drift_cfg;
      drift_cfg.steps = 400;
      drift_cfg.q_rot = 5e-5;
      drift_cfg.q_trans = 5e-5;
      const GpuEkfResult clean = runGpu(generate(clean_cfg, 0xC1EA), clean_cfg, false, true);
      const GpuEkfResult drifted = runGpu(generate(drift_cfg, 0xD21F), drift_cfg, false, true);
      auto tailMean = [](const std::vector<double>& v, int tail) {
        double acc = 0.0;
        for (size_t i = v.size() - tail; i < v.size(); ++i) acc += v[i];
        return acc / tail;
      };
      const double d_clean = tailMean(clean.detect_stat, 100);
      const double d_drift = tailMean(drifted.detect_stat, 100);
      std::printf("  gpu detect: tail mean d2 clean %.3f vs drifted %.3f\n",
                  d_clean, d_drift);
      check(d_clean > 2.0 && d_clean < 14.0,
            "gpu clean rig detection stat near the 6-dof chi-square mean");
      check(d_drift > 4.0 * d_clean,
            "gpu drifted rig elevates the detection stat");

      // Bitwise: one exactly-consistent observation in detect mode must not
      // touch the nominals.
      PersistentGpuEkf probe(3, 1e-7, 1e-7);
      probe.correct_enabled = false;
      const std::vector<double> nom12 = packRig(nom0);
      probe.setNominal(nom12);
      RelPoseObs o;
      o.cam_a = 0;
      o.cam_b = 1;
      o.t_ab = nom0[0].inverse() * nom0[1];
      o.r *= 1e-6;
      const GpuEkfResult r =
          probe.run({GpuFrame{0.1, 0, 1}}, {packObs(o)});
      check(bitwiseEqual(r.nom, nom12),
            "gpu detect mode leaves nominals bitwise untouched");
    }

    // --- 7. invalid inputs: every rejection path is explicit (GPU) ---
    {
      const std::vector<Pose> nom = rigNominals();
      const std::vector<double> nom12 = packRig(nom);
      RelPoseObs good;
      good.cam_a = 0;
      good.cam_b = 1;
      good.t_ab = nom[0].inverse() * nom[1];  // exactly consistent: r = 0
      RelPoseObs oob = good;
      oob.cam_b = 5;
      RelPoseObs neg_idx = good;
      neg_idx.cam_a = -1;
      RelPoseObs zero_r = good;
      zero_r.r.setZero();
      RelPoseObs neg_r = good;
      neg_r.r(0, 0) = -1.0;
      RelPoseObs nan_z = good;
      nan_z.t_ab.t.x() = std::numeric_limits<double>::quiet_NaN();

      PersistentGpuEkf ekf(3, 1e-6, 1e-6);
      ekf.setNominal(nom12);
      const std::vector<GpuObs> bad = {packObs(oob), packObs(neg_idx),
                                       packObs(zero_r), packObs(neg_r),
                                       packObs(nan_z)};
      const GpuEkfResult r_bad = ekf.run({GpuFrame{0.1, 0, 5}}, bad);
      const GpuEkfResult r_empty = ekf.run({GpuFrame{0.1, 0, 0}}, {});
      check(r_bad.accepted[0] == 0,
            "gpu invalid observations rejected (oob index, zero/indefinite R, NaN z)");
      check(bitwiseEqual(r_bad.p, r_empty.p) && bitwiseEqual(r_bad.nom, r_empty.nom),
            "gpu rejected observations leave the state bitwise untouched");
      check(r_bad.detect_stat[0] == 0.0,
            "gpu rejected observations excluded from the detection stat");

      // A valid observation in the same frame is still processed; the NaN one
      // must not drag it down (a NaN residual would PASS the chi-square gate
      // if it ever reached it: NaN > threshold is false).
      const GpuEkfResult r_mix =
          ekf.run({GpuFrame{0.1, 0, 2}}, {packObs(good), packObs(nan_z)});
      check(r_mix.accepted[0] == 1 && r_mix.detect_stat[0] < 1e-24,
            "gpu valid observation in a mixed frame still accepted");

      // Negative/NaN dt: never subtract process noise (P bitwise unchanged).
      const GpuEkfResult r_dt =
          ekf.run({GpuFrame{0.1, 0, 1}, GpuFrame{-0.05, 1, 1},
                   GpuFrame{std::numeric_limits<double>::quiet_NaN(), 1, 1}},
                  {packObs(good)});
      const GpuEkfResult r_dt0 = ekf.run({GpuFrame{0.1, 0, 1}}, {packObs(good)});
      check(bitwiseEqual(r_dt.p, r_dt0.p),
            "gpu negative/NaN dt rejected by predict");

      // Negative/NaN process densities clamp to zero at construction.
      PersistentGpuEkf ekf3(3, -1e-6, std::numeric_limits<double>::quiet_NaN());
      ekf3.setNominal(nom12);
      const GpuEkfResult r_q = ekf3.run({GpuFrame{0.1, 0, 0}}, {});
      double p_max = 0.0;
      for (const double v : r_q.p) p_max = std::max(p_max, std::fabs(v));
      check(p_max == 0.0, "gpu negative/NaN process densities clamp to zero");

      // Wrong-sized setNominal rejected; the previous value is kept.
      const std::vector<double> two(packRig({nom[0], nom[1]}));
      const std::vector<double> before = ekf3.nominal();
      ekf3.setNominal(two);
      check(bitwiseEqual(ekf3.nominal(), before) && before == nom12,
            "gpu wrong-sized setNominal rejected");

      // Run before setNominal: identity rig, defined not undefined.
      PersistentGpuEkf bare(3, 1e-6, 1e-6);
      const GpuEkfResult r_bare = bare.run({GpuFrame{0.1, 0, 1}}, {packObs(good)});
      bool fin = true;
      for (const double v : r_bare.p) fin = fin && std::isfinite(v);
      check(fin && r_bare.accepted[0] == 1,
            "gpu update before setNominal is defined");

      // Degenerate rig sizes reject everything.
      PersistentGpuEkf zero_cam(0, 1e-6, 1e-6);
      check(zero_cam.run({GpuFrame{0.1, 0, 1}}, {packObs(good)}).accepted[0] == 0,
            "gpu zero-camera rig rejects all observations");
      PersistentGpuEkf neg_cam(-2, 1e-6, 1e-6);
      check(neg_cam.run({GpuFrame{0.1, 0, 1}}, {packObs(good)}).accepted[0] == 0,
            "gpu negative camera count builds an empty filter");
    }

    // --- 8. determinism: two runs, bitwise identical state ---
    {
      SimCfg cfg;
      cfg.steps = 400;
      const SimSeq seq = generate(cfg, 0xDE7E);
      const GpuEkfResult r1 = runGpu(seq, cfg, true, true);
      const GpuEkfResult r2 = runGpu(seq, cfg, true, true);
      check(bitwiseEqual(r1.p, r2.p) && bitwiseEqual(r1.nom, r2.nom),
            "gpu persistent kernel is deterministic (bitwise, same input)");
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "exception: %s\n", e.what());
    return 1;
  }

  std::printf(failures == 0 ? "\nALL CHECKS PASSED\n" : "\n%d CHECKS FAILED\n",
              failures);
  return failures == 0 ? 0 : 1;
}
