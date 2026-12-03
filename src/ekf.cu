// Persistent error-state EKF over stacked rig extrinsics — the GPU
// realization of the reference filter in include/de/ekf.hpp, which is the
// correctness anchor (the rejection contract there is mirrored here path
// for path; the suites cross-check the two on identical sequences).
//
// One kernel launch runs the whole sequence: the nominals and the 6N x 6N
// covariance P live in one block's shared memory from the first predict to
// the last retraction, so P never round-trips through global memory (or a
// library call boundary) between frames — the residency claim of the
// README. Rig N is single-digit; the per-observation 6x6 work (residual,
// Jacobians, LDLT, gate) is sequential on thread 0 and the 6N-sized work
// (HP row, gain, Joseph write) is spread over the block with a fixed
// summation order per element, so the kernel is deterministic run to run.
//
// State and conventions match the reference exactly: error dx = [omega; v]
// stacked 6N against the nominals (nom_i ≈ true_i * Exp(dx_i)), random-walk
// process noise q*dt per axis, residual r = Log(z^-1 (nom_a^-1 nom_b)),
// H = JrInv(r) * [-Adj(t_ab^-1) | I], chi-square gate r^T S^-1 r BEFORE any
// state touch, Kalman gain on the a/b block rows only, Joseph form for
// every covariance write plus exact re-symmetrization (each upper-triangle
// pair is computed once and written to both entries, so P is bitwise
// symmetric), then the negative retraction nom_i <- nom_i * Exp(-dx_i)
// with dx zeroed. Detect-before-correct (correct_enabled = 0) runs the
// predict/gate/statistics machinery without ever writing the nominals.
// Detection statistic: mean r^T R^-1 r over the frame's valid observations
// (the P-aware distance cannot detect drift in detect mode — see the
// reference header).

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "de/ekf_gpu.hpp"

#define DE_CUDA_CHECK(call)                                              \
  do {                                                                   \
    const cudaError_t de_err_ = (call);                                  \
    if (de_err_ != cudaSuccess)                                          \
      throw std::runtime_error(std::string("CUDA error (" #call "): ") + \
                               cudaGetErrorString(de_err_));             \
  } while (0)

namespace de {
namespace dev {

constexpr double kPi = 3.14159265358979323846;

struct DevPose {
  double R[9];  // row-major
  double t[3];
};

__device__ inline void pose_load(const double* p12, DevPose& P) {
  for (int i = 0; i < 9; ++i) P.R[i] = p12[i];
  for (int i = 0; i < 3; ++i) P.t[i] = p12[9 + i];
}

__device__ inline void pose_store(const DevPose& P, double* p12) {
  for (int i = 0; i < 9; ++i) p12[i] = P.R[i];
  for (int i = 0; i < 3; ++i) p12[9 + i] = P.t[i];
}

__device__ inline void skew3(const double* w, double* W) {
  W[0] = 0.0;    W[1] = -w[2]; W[2] = w[1];
  W[3] = w[2];   W[4] = 0.0;   W[5] = -w[0];
  W[6] = -w[1];  W[7] = w[0];  W[8] = 0.0;
}

__device__ inline void m3_mul(const double* A, const double* B, double* C) {
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double s = 0.0;
      for (int k = 0; k < 3; ++k) s += A[3 * i + k] * B[3 * k + j];
      C[3 * i + j] = s;
    }
}

__device__ inline void m3_vec(const double* A, const double* x, double* y) {
  for (int i = 0; i < 3; ++i)
    y[i] = A[3 * i] * x[0] + A[3 * i + 1] * x[1] + A[3 * i + 2] * x[2];
}

// Series branch below 1e-4, same as the host se3.hpp: in the closed forms
// 1 - cos(th) and th - sin(th) cancel catastrophically below ~1.5e-8.
__device__ inline void exp3(const double* w, double* R) {
  const double th2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
  const double th = sqrt(th2);
  double W[9], W2[9];
  skew3(w, W);
  m3_mul(W, W, W2);
  double a, b;
  if (th < 1e-4) {
    a = 1.0 - th2 / 6.0;
    b = 0.5 - th2 / 24.0;
  } else {
    a = sin(th) / th;
    b = (1.0 - cos(th)) / th2;
  }
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      R[3 * i + j] = (i == j ? 1.0 : 0.0) + a * W[3 * i + j] + b * W2[3 * i + j];
}

// Robust at the antipode: the angle comes from atan2 (small/moderate th)
// or pi - asin(|antisymmetric|/2) near pi (asin is well-conditioned where
// acos loses sqrt(eps) precision); the axis comes from the antisymmetric
// part, or from the symmetric part (R + R^T)/2 - cos(th) I = (1-cos th) uu^T
// near pi, where sin th vanishes. Verified by the branch-cut sweep.
__device__ inline void log3(const double* R, double* w) {
  const double tr = R[0] + R[4] + R[8];
  const double c = 0.5 * (tr - 1.0);  // cos(th)
  const double v[3] = {R[7] - R[5], R[2] - R[6], R[3] - R[1]};  // 2 sin(th) u
  const double s = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  if (c > 0.0 && s < 2e-4) {  // th < 1e-4: w = th/(2 sin th) * v ~ .5(1+th2/6) v
    const double th2 = 0.25 * s * s;
    const double k = 0.5 * (1.0 + th2 / 6.0);
    w[0] = k * v[0];
    w[1] = k * v[1];
    w[2] = k * v[2];
    return;
  }
  if (c >= 0.0) {  // th <= pi/2
    const double th = atan2(0.5 * s, c);
    const double k = th / s;
    w[0] = k * v[0];
    w[1] = k * v[1];
    w[2] = k * v[2];
    return;
  }
  // th in (pi/2, pi]: axis from uu^T (largest diagonal entry, signs from
  // the off-diagonals — either global sign exponentiates to the same R).
  const double omc = 1.0 - c;  // 1 - cos(th) >= 1 here: no cancellation
  double m[9];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      m[3 * i + j] =
          (0.5 * (R[3 * i + j] + R[3 * j + i]) - (i == j ? c : 0.0)) / omc;
  int p = 0;
  if (m[4] > m[0]) p = 1;
  if (m[8] > m[4 * p]) p = 2;
  const double up = sqrt(m[4 * p] > 0.0 ? m[4 * p] : 0.0);
  double u[3];
  u[p] = up;
  u[(p + 1) % 3] = up > 0.0 ? m[3 * p + (p + 1) % 3] / up : 0.0;
  u[(p + 2) % 3] = up > 0.0 ? m[3 * p + (p + 2) % 3] / up : 0.0;
  const double th = kPi - asin(0.5 * s < 1.0 ? 0.5 * s : 1.0);
  w[0] = th * u[0];
  w[1] = th * u[1];
  w[2] = th * u[2];
}

__device__ inline void pose_mul(const DevPose& a, const DevPose& b, DevPose& c) {
  m3_mul(a.R, b.R, c.R);
  double bt[3];
  m3_vec(a.R, b.t, bt);
  c.t[0] = bt[0] + a.t[0];
  c.t[1] = bt[1] + a.t[1];
  c.t[2] = bt[2] + a.t[2];
}

__device__ inline void pose_inv(const DevPose& a, DevPose& c) {
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) c.R[3 * i + j] = a.R[3 * j + i];
  const double nt[3] = {-a.t[0], -a.t[1], -a.t[2]};
  m3_vec(c.R, nt, c.t);
}

// Exp([omega; v]) with the left-Jacobian V = I + b [w]_x + c [w]_x^2.
__device__ inline void expSE3(const double* d, DevPose& T) {
  double W[9], W2[9];
  skew3(d, W);
  m3_mul(W, W, W2);
  exp3(d, T.R);
  const double th2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
  const double th = sqrt(th2);
  double b, c;
  if (th < 1e-4) {
    b = 0.5 - th2 / 24.0;
    c = 1.0 / 6.0 - th2 / 120.0;
  } else {
    b = (1.0 - cos(th)) / th2;
    c = (th - sin(th)) / (th2 * th);
  }
  double V[9];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      V[3 * i + j] = (i == j ? 1.0 : 0.0) + b * W[3 * i + j] + c * W2[3 * i + j];
  m3_vec(V, d + 3, T.t);
}

// Log(T) = [omega; V^-1 t].
__device__ inline void logSE3(const DevPose& T, double* d) {
  log3(T.R, d);
  const double th2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
  const double th = sqrt(th2);
  double W[9], W2[9];
  skew3(d, W);
  m3_mul(W, W, W2);
  double b, c;
  if (th < 1e-4) {
    b = -0.5;
    c = 1.0 / 12.0 + th2 / 720.0;
  } else {
    b = -0.5;
    const double half = 0.5 * th;
    c = (1.0 - 0.5 * th * cos(half) / sin(half)) / th2;
  }
  double Vinv[9];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      Vinv[3 * i + j] =
          (i == j ? 1.0 : 0.0) + b * W[3 * i + j] + c * W2[3 * i + j];
  m3_vec(Vinv, T.t, d + 3);
}

__device__ inline void mul66(const double* A, const double* B, double* C) {
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) {
      double s = 0.0;
      for (int k = 0; k < 6; ++k) s += A[6 * i + k] * B[6 * k + j];
      C[6 * i + j] = s;
    }
}

// ad_[w;v] = [[w_x, 0], [v_x, w_x]].
__device__ inline void ad_se3(const double* d, double* A) {
  double W[9], V[9];
  skew3(d, W);
  skew3(d + 3, V);
  for (int i = 0; i < 36; ++i) A[i] = 0.0;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      A[6 * i + j] = W[3 * i + j];
      A[6 * (i + 3) + j] = V[3 * i + j];
      A[6 * (i + 3) + (j + 3)] = W[3 * i + j];
    }
}

// Inverse right Jacobian of SE(3): I + ad/2 + ad^2/12 - ad^4/720 + ...
// (Bernoulli series), truncated at ad^2 like the reference — the next term
// is O(|r|^4), below 1e-11 for the innovation magnitudes here.
__device__ inline void jr_inv6(const double* r, double* J) {
  double A[36], A2[36];
  ad_se3(r, A);
  mul66(A, A, A2);
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j)
      J[6 * i + j] = (i == j ? 1.0 : 0.0) + 0.5 * A[6 * i + j] +
                     (1.0 / 12.0) * A2[6 * i + j];
}

// Unpivoted L D L^T of a symmetric 6x6 (lower triangle read). Returns false
// at the first pivot that is not > 0 — catches zero, indefinite, and NaN
// input; this is the R-must-be-PD check of the reference (Eigen checks
// info() plus vectorD() > 0; same verdicts on the rejection-suite inputs).
__device__ inline bool ldlt6_factor(const double* A, double* L, double* D) {
  for (int j = 0; j < 6; ++j) {
    double s = A[6 * j + j];
    for (int k = 0; k < j; ++k) s -= L[6 * j + k] * L[6 * j + k] * D[k];
    if (!(s > 0.0)) return false;
    D[j] = s;
    L[6 * j + j] = 1.0;
    for (int i = j + 1; i < 6; ++i) {
      double t = A[6 * i + j];
      for (int k = 0; k < j; ++k) t -= L[6 * i + k] * L[6 * j + k] * D[k];
      L[6 * i + j] = t / s;
    }
  }
  return true;
}

__device__ inline void ldlt6_solve(const double* L, const double* D,
                                   const double* b, double* x) {
  double y[6];
  for (int i = 0; i < 6; ++i) {
    double s = b[i];
    for (int k = 0; k < i; ++k) s -= L[6 * i + k] * y[k];
    y[i] = s;
  }
  for (int i = 0; i < 6; ++i) y[i] /= D[i];
  for (int i = 5; i >= 0; --i) {
    double s = y[i];
    for (int k = i + 1; k < 6; ++k) s -= L[6 * k + i] * x[k];
    x[i] = s;
  }
}

// r = Log(z^-1 (nom_a^-1 nom_b)); also returns t_ab (the Jacobians need it).
__device__ inline void obs_residual(const DevPose& na, const DevPose& nb,
                                    const DevPose& z, DevPose& tab,
                                    double* r) {
  DevPose nai, zit, zi;
  pose_inv(na, nai);
  pose_mul(nai, nb, tab);
  pose_inv(z, zi);
  pose_mul(zi, tab, zit);
  logSE3(zit, r);
}

// The [-Adj(t_ab^-1)] block of the observation Jacobian (before the
// JrInv(r) factor): [[-R^T, 0], [R^T [t]_x, -R^T]] with (R, t) = t_ab.
__device__ inline void obs_ha(const DevPose& tab, double* ha) {
  double Rt[9], sk[9], bl[9];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) Rt[3 * i + j] = tab.R[3 * j + i];
  skew3(tab.t, sk);
  m3_mul(Rt, sk, bl);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      ha[6 * i + j] = -Rt[3 * i + j];
      ha[6 * i + (j + 3)] = 0.0;
      ha[6 * (i + 3) + j] = bl[3 * i + j];
      ha[6 * (i + 3) + (j + 3)] = -Rt[3 * i + j];
    }
}

// The persistent kernel. Single block; dynamic shared memory layout (all
// doubles, D = 6n): P (D*D) | nom (2D) | dx (D) | hp (6D) | K (6D) |
// ha (36) | jri (36) | S (36) | Sinv (36) | L6 (36) | Dv (6) | r6 (6).
__global__ void ekf_persistent_kernel(
    int n, double q_rot, double q_trans, int correct_enabled,
    const double* __restrict__ nom0, const GpuFrame* __restrict__ frames,
    int n_frames, const GpuObs* __restrict__ obs, double gate_chi2,
    int* __restrict__ accepted_out, double* __restrict__ detect_out,
    double* __restrict__ nom_trace, double* __restrict__ nom_out,
    double* __restrict__ p_out) {
  extern __shared__ double smem[];
  __shared__ double s_d2sum;
  __shared__ int s_nvalid, s_nacc, s_valid, s_accept;

  const int D = 6 * n;
  double* P = smem;
  double* nom = P + D * D;
  double* dx = nom + 2 * D;
  double* hp = dx + D;
  double* K = hp + 6 * D;
  double* ha = K + 6 * D;
  double* jri = ha + 36;
  double* S = jri + 36;
  double* Sinv = S + 36;
  double* L6 = Sinv + 36;
  double* Dv = L6 + 36;
  double* r6 = Dv + 6;

  const int tid = threadIdx.x;
  const int B = blockDim.x;

  for (int idx = tid; idx < 2 * D; idx += B) nom[idx] = nom0[idx];
  for (int idx = tid; idx < D * D; idx += B) P[idx] = 0.0;
  for (int idx = tid; idx < D; idx += B) dx[idx] = 0.0;
  __syncthreads();

  for (int f = 0; f < n_frames; ++f) {
    const double dt = frames[f].dt;
    if (isfinite(dt) && dt >= 0.0) {
      for (int idx = tid; idx < D; idx += B)
        P[idx * D + idx] += (idx % 6 < 3 ? q_rot : q_trans) * dt;
    }
    if (tid == 0) {
      s_d2sum = 0.0;
      s_nvalid = 0;
      s_nacc = 0;
    }
    __syncthreads();

    for (int o = frames[f].obs_begin; o < frames[f].obs_end; ++o) {
      // Barrier at the loop head: without it the s_valid write below races
      // the previous iteration's `if (!s_valid) continue` read on the
      // invalid-observation path (racecheck WAR hazard; benign in value,
      // still not allowed).
      __syncthreads();
      const int a = obs[o].cam_a;
      const int b = obs[o].cam_b;
      if (tid == 0) s_valid = 0;
      __syncthreads();

      // Residual, explicit rejections, detection contribution, Jacobians.
      if (tid == 0 && a >= 0 && a < n && b >= 0 && b < n) {
        DevPose na, nb, z, tab;
        pose_load(nom + 12 * a, na);
        pose_load(nom + 12 * b, nb);
        pose_load(obs[o].z_R, z);  // z_R/z_t are contiguous in GpuObs
        obs_residual(na, nb, z, tab, r6);
        bool fin = true;
        for (int i = 0; i < 6; ++i) fin = fin && isfinite(r6[i]);
        if (fin) {
          double LR[36], DR[6], x[6];
          if (ldlt6_factor(obs[o].r, LR, DR)) {
            ldlt6_solve(LR, DR, r6, x);
            double d2r = 0.0;
            for (int i = 0; i < 6; ++i) d2r += r6[i] * x[i];
            s_d2sum += d2r;
            ++s_nvalid;
            s_valid = 1;
            jr_inv6(r6, jri);
            double ha_l[36];
            obs_ha(tab, ha_l);
            mul66(jri, ha_l, ha);
          }
        }
      }
      __syncthreads();
      if (!s_valid) continue;

      // S = H P H^T + R over the a/b blocks.
      if (tid < 36) {
        const int i = tid / 6, j = tid % 6;
        double s = obs[o].r[6 * i + j];
        for (int k = 0; k < 6; ++k)
          for (int l = 0; l < 6; ++l) {
            s += ha[6 * i + k] * P[(6 * a + k) * D + 6 * a + l] * ha[6 * j + l];
            s += ha[6 * i + k] * P[(6 * a + k) * D + 6 * b + l] * jri[6 * j + l];
            s += jri[6 * i + k] * P[(6 * b + k) * D + 6 * a + l] * ha[6 * j + l];
            s += jri[6 * i + k] * P[(6 * b + k) * D + 6 * b + l] * jri[6 * j + l];
          }
        S[6 * i + j] = s;
      }
      __syncthreads();

      // Gate: d2 = r^T S^-1 r, applied BEFORE any state touch. S is PD in
      // exact arithmetic (R PD enforced, P PSD by Joseph); a factorization
      // failure is treated as a rejection — the conservative direction,
      // unreachable in the suite's regimes.
      if (tid == 0) {
        s_accept = 0;
        if (ldlt6_factor(S, L6, Dv)) {
          double x[6];
          ldlt6_solve(L6, Dv, r6, x);
          double d2 = 0.0;
          for (int i = 0; i < 6; ++i) d2 += r6[i] * x[i];
          if (d2 <= gate_chi2) {
            s_accept = 1;
            ++s_nacc;
          }
        }
      }
      __syncthreads();
      if (!s_accept || !correct_enabled) continue;

      // Sinv (column per thread), then the HP row and the gain. The gain
      // has support on the a/b block rows only (H touches nothing else);
      // when a == b the b block overwrites a, mirroring the reference.
      if (tid < 6) {
        double e[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double x[6];
        e[tid] = 1.0;
        ldlt6_solve(L6, Dv, e, x);
        for (int i = 0; i < 6; ++i) Sinv[6 * i + tid] = x[i];
      }
      for (int idx = tid; idx < 6 * D; idx += B) K[idx] = 0.0;
      __syncthreads();
      for (int idx = tid; idx < 6 * D; idx += B) {
        const int i = idx / D, j = idx % D;
        double s = 0.0;
        for (int k = 0; k < 6; ++k) s += ha[6 * i + k] * P[(6 * a + k) * D + j];
        for (int k = 0; k < 6; ++k) s += jri[6 * i + k] * P[(6 * b + k) * D + j];
        hp[idx] = s;
      }
      for (int idx = tid; idx < 72; idx += B) {
        const int which = idx / 36, jj = (idx % 36) / 6, i = idx % 6;
        if (which == 0 && a == b) continue;
        const int blk = which == 0 ? a : b;
        double acc = 0.0;
        for (int l = 0; l < 6; ++l) {
          double m = 0.0;
          for (int k = 0; k < 6; ++k) m += P[(6 * blk + jj) * D + 6 * a + k] * ha[6 * l + k];
          for (int k = 0; k < 6; ++k) m += P[(6 * blk + jj) * D + 6 * b + k] * jri[6 * l + k];
          acc += m * Sinv[6 * l + i];
        }
        K[(6 * blk + jj) * 6 + i] = acc;
      }
      __syncthreads();

      // dx += K r; Joseph: P += -K(HP) - (HP)^T K^T + K S K^T.
      for (int idx = tid; idx < D; idx += B) {
        double s = 0.0;
        for (int m = 0; m < 6; ++m) s += K[idx * 6 + m] * r6[m];
        dx[idx] += s;
      }
      for (int idx = tid; idx < D * D; idx += B) {
        const int i = idx / D, j = idx % D;
        double s = 0.0;
        for (int m = 0; m < 6; ++m) s -= K[i * 6 + m] * hp[m * D + j];
        for (int m = 0; m < 6; ++m) s -= K[j * 6 + m] * hp[m * D + i];
        for (int m = 0; m < 6; ++m)
          for (int l = 0; l < 6; ++l) s += K[i * 6 + m] * S[6 * m + l] * K[j * 6 + l];
        P[idx] += s;
      }
      __syncthreads();

      // Exact re-symmetrization: each upper-triangle pair is computed once
      // and written to both entries (FP addition is commutative, so the two
      // copies are bitwise identical; the diagonal is exact by 0.5*(x+x)=x).
      for (int idx = tid; idx < D * D; idx += B) {
        const int i = idx / D, j = idx % D;
        if (i < j) {
          const double v = 0.5 * (P[i * D + j] + P[j * D + i]);
          P[i * D + j] = v;
          P[j * D + i] = v;
        }
      }
      __syncthreads();

      // Retract the NEGATIVE error state into the nominals and zero it.
      if (tid < n) {
        double dn[6];
        for (int m = 0; m < 6; ++m) dn[m] = -dx[6 * tid + m];
        DevPose cur, e, out;
        pose_load(nom + 12 * tid, cur);
        expSE3(dn, e);
        pose_mul(cur, e, out);
        pose_store(out, nom + 12 * tid);
        for (int m = 0; m < 6; ++m) dx[6 * tid + m] = 0.0;
      }
      __syncthreads();
    }

    if (tid == 0) {
      accepted_out[f] = s_nacc;
      detect_out[f] = s_nvalid > 0 ? s_d2sum / static_cast<double>(s_nvalid) : 0.0;
    }
    for (int idx = tid; idx < 2 * D; idx += B) nom_trace[f * 2 * D + idx] = nom[idx];
    __syncthreads();
  }

  for (int idx = tid; idx < 2 * D; idx += B) nom_out[idx] = nom[idx];
  for (int idx = tid; idx < D * D; idx += B) p_out[idx] = P[idx];
}

// --- Test-support kernels (finite-difference gates) ---

// The reference suite's splitmix64 + gaussian draws, so the device checks
// use the same inputs as the CPU suite (seed 42 for the se3 checks).
__device__ inline uint64_t sm64(uint64_t& s) {
  uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

__device__ inline double uniform01(uint64_t& s) {
  return static_cast<double>(sm64(s) >> 11) * (1.0 / 9007199254740992.0);
}

__device__ inline double gauss_dev(uint64_t& s) {
  const double u1 = 1e-300 + (1.0 - 1e-300) * uniform01(s);
  return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * uniform01(s));
}

__global__ void se3_selfcheck_kernel(double* worst3) {
  if (threadIdx.x != 0) return;
  uint64_t s = 42;
  double d[6];
  for (int i = 0; i < 6; ++i) d[i] = gauss_dev(s) * 0.01;

  // Exp/Log round-trip.
  DevPose T;
  expSE3(d, T);
  double rt[6];
  logSE3(T, rt);
  double err = 0.0;
  for (int i = 0; i < 6; ++i) err += (rt[i] - d[i]) * (rt[i] - d[i]);
  worst3[0] = sqrt(err);

  // T Exp(d) == Exp(Adj_T d) T.
  DevPose t;
  {
    const double w[3] = {0.1, -0.2, 0.3};
    exp3(w, t.R);
    t.t[0] = 0.4;
    t.t[1] = -0.5;
    t.t[2] = 0.6;
  }
  DevPose ed, lhs, rhs, tmp;
  expSE3(d, ed);
  pose_mul(t, ed, lhs);
  {
    double A[36];
    for (int i = 0; i < 36; ++i) A[i] = 0.0;
    double sk[9], bl[9];
    skew3(t.t, sk);
    m3_mul(sk, t.R, bl);
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) {
        A[6 * i + j] = t.R[3 * i + j];
        A[6 * (i + 3) + j] = bl[3 * i + j];
        A[6 * (i + 3) + (j + 3)] = t.R[3 * i + j];
      }
    double da[6];
    for (int i = 0; i < 6; ++i) {
      double acc = 0.0;
      for (int j = 0; j < 6; ++j) acc += A[6 * i + j] * d[j];
      da[i] = acc;
    }
    expSE3(da, tmp);
    pose_mul(tmp, t, rhs);
  }
  err = 0.0;
  for (int i = 0; i < 9; ++i) err += fabs(lhs.R[i] - rhs.R[i]);
  for (int i = 0; i < 3; ++i) err += fabs(lhs.t[i] - rhs.t[i]);
  worst3[1] = err;

  // Branch-cut sweep: Exp(Log(T)) == T across the antipode, both sides of
  // the 1e-4 series threshold, and the cancellation region.
  const double thetas[8] = {3.141592653589793, 3.141592652589793, 3.140592653589793,
                            0.5,            1.1e-4,           9e-5,
                            1e-8,           1e-13};
  const double ax_raw[3] = {0.3, -0.5, 0.8};
  const double an = sqrt(ax_raw[0] * ax_raw[0] + ax_raw[1] * ax_raw[1] +
                         ax_raw[2] * ax_raw[2]);
  double cut = 0.0;
  for (int ti = 0; ti < 8; ++ti) {
    double d6[6];
    for (int i = 0; i < 3; ++i) d6[i] = ax_raw[i] / an * thetas[ti];
    d6[3] = 0.1;
    d6[4] = -0.2;
    d6[5] = 0.3;
    DevPose tp, tr2;
    expSE3(d6, tp);
    double lg[6];
    logSE3(tp, lg);
    expSE3(lg, tr2);
    double e2 = 0.0;
    for (int i = 0; i < 9; ++i) e2 += fabs(tr2.R[i] - tp.R[i]);
    for (int i = 0; i < 3; ++i) e2 += fabs(tr2.t[i] - tp.t[i]);
    cut = cut > e2 ? cut : e2;
  }
  worst3[2] = cut;
}

__global__ void jacobian_check_kernel(const double* nom12, const double* z12,
                                      double* worst) {
  if (threadIdx.x != 0) return;
  DevPose na, nb, z, tab, zi;
  pose_load(nom12, na);
  pose_load(nom12 + 12, nb);
  pose_load(z12, z);
  pose_inv(z, zi);

  double r0[6];
  obs_residual(na, nb, z, tab, r0);
  double jri[36], ha[36], hae[36];
  jr_inv6(r0, jri);
  obs_ha(tab, ha);
  mul66(jri, ha, hae);

  const double eps = 1e-7;
  double w = 0.0;
  for (int j = 0; j < 12; ++j) {
    double e[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    e[j % 6] = eps;
    DevPose ep, na2 = na, nb2 = nb, tab2;
    expSE3(e, ep);
    if (j < 6) {
      pose_mul(na, ep, na2);
    } else {
      pose_mul(nb, ep, nb2);
    }
    double rp[6];
    obs_residual(na2, nb2, z, tab2, rp);
    double d2 = 0.0;
    for (int i = 0; i < 6; ++i) {
      const double num = (rp[i] - r0[i]) / eps;
      const double an = j < 6 ? hae[6 * i + j] : jri[6 * i + (j - 6)];
      const double dd = num - an;
      d2 += dd * dd;
    }
    w = w > sqrt(d2) ? w : sqrt(d2);
  }
  *worst = w;
}

}  // namespace dev

namespace {
constexpr int kBlock = 256;
// D^2 + 15D + 192 doubles — the layout documented at the kernel.
size_t smem_bytes(int n) {
  const size_t D = 6 * static_cast<size_t>(n);
  return (D * D + 15 * D + 192) * sizeof(double);
}
}  // namespace

PersistentGpuEkf::PersistentGpuEkf(int n_cams, double q_rot, double q_trans)
    : n_(n_cams > 0 ? n_cams : 0),
      q_rot_(q_rot > 0.0 ? q_rot : 0.0),
      q_trans_(q_trans > 0.0 ? q_trans : 0.0) {
  if (n_ > kMaxCams)
    throw std::invalid_argument("PersistentGpuEkf: n_cams > kMaxCams (8)");
  nom0_.assign(12 * n_, 0.0);
  for (int i = 0; i < n_; ++i) nom0_[12 * i] = nom0_[12 * i + 4] = nom0_[12 * i + 8] = 1.0;
}

void PersistentGpuEkf::setNominal(const std::vector<double>& nom12) {
  if (static_cast<int>(nom12.size()) != 12 * n_) return;
  nom0_ = nom12;
}

GpuEkfResult PersistentGpuEkf::run(const std::vector<GpuFrame>& frames,
                                   const std::vector<GpuObs>& obs,
                                   double gate_chi2) const {
  const int F = static_cast<int>(frames.size());
  const int M = static_cast<int>(obs.size());
  for (const auto& f : frames)
    if (f.obs_begin < 0 || f.obs_end < f.obs_begin || f.obs_end > M)
      throw std::out_of_range("PersistentGpuEkf::run: frame obs range");

  GpuEkfResult res;
  res.accepted.assign(F, 0);
  res.detect_stat.assign(F, 0.0);
  if (n_ == 0) return res;  // empty filter rejects everything
  const int D = 6 * n_;
  res.nom_trace.assign(static_cast<size_t>(F) * 2 * D, 0.0);
  res.nom.assign(2 * D, 0.0);
  res.p.assign(static_cast<size_t>(D) * D, 0.0);
  if (F == 0) {
    res.nom = nom0_;
    return res;
  }

  GpuFrame* d_frames = nullptr;
  GpuObs* d_obs = nullptr;
  double *d_nom0 = nullptr, *d_trace = nullptr, *d_nom = nullptr,
         *d_p = nullptr, *d_detect = nullptr;
  int* d_acc = nullptr;
  DE_CUDA_CHECK(cudaMalloc(&d_frames, F * sizeof(GpuFrame)));
  DE_CUDA_CHECK(cudaMalloc(&d_obs, (M > 0 ? M : 1) * sizeof(GpuObs)));
  DE_CUDA_CHECK(cudaMalloc(&d_nom0, 2 * D * sizeof(double)));
  DE_CUDA_CHECK(cudaMalloc(&d_trace, static_cast<size_t>(F) * 2 * D * sizeof(double)));
  DE_CUDA_CHECK(cudaMalloc(&d_nom, 2 * D * sizeof(double)));
  DE_CUDA_CHECK(cudaMalloc(&d_p, static_cast<size_t>(D) * D * sizeof(double)));
  DE_CUDA_CHECK(cudaMalloc(&d_detect, F * sizeof(double)));
  DE_CUDA_CHECK(cudaMalloc(&d_acc, F * sizeof(int)));
  DE_CUDA_CHECK(cudaMemcpy(d_frames, frames.data(), F * sizeof(GpuFrame),
                           cudaMemcpyHostToDevice));
  if (M > 0)
    DE_CUDA_CHECK(cudaMemcpy(d_obs, obs.data(), M * sizeof(GpuObs),
                             cudaMemcpyHostToDevice));
  DE_CUDA_CHECK(cudaMemcpy(d_nom0, nom0_.data(), 2 * D * sizeof(double),
                           cudaMemcpyHostToDevice));

  dev::ekf_persistent_kernel<<<1, kBlock, smem_bytes(n_)>>>(
      n_, q_rot_, q_trans_, correct_enabled ? 1 : 0, d_nom0, d_frames, F,
      d_obs, gate_chi2, d_acc, d_detect, d_trace, d_nom, d_p);
  DE_CUDA_CHECK(cudaGetLastError());

  DE_CUDA_CHECK(cudaMemcpy(res.accepted.data(), d_acc, F * sizeof(int),
                           cudaMemcpyDeviceToHost));
  DE_CUDA_CHECK(cudaMemcpy(res.detect_stat.data(), d_detect, F * sizeof(double),
                           cudaMemcpyDeviceToHost));
  DE_CUDA_CHECK(cudaMemcpy(res.nom_trace.data(), d_trace,
                           static_cast<size_t>(F) * 2 * D * sizeof(double),
                           cudaMemcpyDeviceToHost));
  DE_CUDA_CHECK(cudaMemcpy(res.nom.data(), d_nom, 2 * D * sizeof(double),
                           cudaMemcpyDeviceToHost));
  DE_CUDA_CHECK(cudaMemcpy(res.p.data(), d_p, static_cast<size_t>(D) * D * sizeof(double),
                           cudaMemcpyDeviceToHost));
  DE_CUDA_CHECK(cudaDeviceSynchronize());
  cudaFree(d_frames);
  cudaFree(d_obs);
  cudaFree(d_nom0);
  cudaFree(d_trace);
  cudaFree(d_nom);
  cudaFree(d_p);
  cudaFree(d_detect);
  cudaFree(d_acc);
  return res;
}

void run_se3_selfcheck_gpu(double worst3[3]) {
  double* d_out = nullptr;
  DE_CUDA_CHECK(cudaMalloc(&d_out, 3 * sizeof(double)));
  dev::se3_selfcheck_kernel<<<1, 32>>>(d_out);
  DE_CUDA_CHECK(cudaGetLastError());
  DE_CUDA_CHECK(cudaMemcpy(worst3, d_out, 3 * sizeof(double), cudaMemcpyDeviceToHost));
  DE_CUDA_CHECK(cudaFree(d_out));
}

double run_jacobian_check_gpu(const std::vector<double>& nom12,
                              const std::vector<double>& z12) {
  if (nom12.size() < 24 || z12.size() != 12)
    throw std::invalid_argument("run_jacobian_check_gpu: need >= 2 poses + z");
  double *d_nom = nullptr, *d_z = nullptr, *d_w = nullptr;
  DE_CUDA_CHECK(cudaMalloc(&d_nom, nom12.size() * sizeof(double)));
  DE_CUDA_CHECK(cudaMalloc(&d_z, 12 * sizeof(double)));
  DE_CUDA_CHECK(cudaMalloc(&d_w, sizeof(double)));
  DE_CUDA_CHECK(cudaMemcpy(d_nom, nom12.data(), nom12.size() * sizeof(double),
                           cudaMemcpyHostToDevice));
  DE_CUDA_CHECK(cudaMemcpy(d_z, z12.data(), 12 * sizeof(double), cudaMemcpyHostToDevice));
  dev::jacobian_check_kernel<<<1, 32>>>(d_nom, d_z, d_w);
  DE_CUDA_CHECK(cudaGetLastError());
  double w = 0.0;
  DE_CUDA_CHECK(cudaMemcpy(&w, d_w, sizeof(double), cudaMemcpyDeviceToHost));
  DE_CUDA_CHECK(cudaFree(d_nom));
  DE_CUDA_CHECK(cudaFree(d_z));
  DE_CUDA_CHECK(cudaFree(d_w));
  return w;
}

}  // namespace de
