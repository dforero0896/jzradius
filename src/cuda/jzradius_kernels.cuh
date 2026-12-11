// Shared math for jzradius forward/backward radius traversal.
//
// The same code is compiled twice:
//   * with nvcc for the CUDA FFI handlers (`__device__` kernels), and
//   * with g++ for the CPU mirror used by the test suite (`__host__` loops).
//
// Keeping one implementation guarantees the CPU tests exercise exactly the
// arithmetic that the GPU kernels run (up to reduction order / atomics).
//
// Conventions (PLAN.md 6, 11):
//   * Positions are in tree-sorted order; work items index into those arrays.
//   * Self-interaction work items skip i == j, and skip j <= i when
//     `unique_pairs != 0` (pairs are then counted once in sorted-index space).
//   * `pair_scale` is 1 for unique/cross, 0.5 for directed_half autocorrelation.
//   * Distances use the componentwise minimum-image convention with a scalar
//     cubic boxsize; `boxsize <= 0` disables the periodic wrap.
//
// No per-bin scratch arrays are used: softmax statistics (max, denominator,
// A, B, C) are recomputed in streaming passes, so any bin count works.
#ifndef JZRADIUS_KERNELS_CUH_
#define JZRADIUS_KERNELS_CUH_

#include <math.h>
#include <stdint.h>

#ifdef __CUDACC__
#define JZ_HD __host__ __device__
#define JZ_HOST __host__
#else
#define JZ_HD
#define JZ_HOST
#endif

namespace jzradius {

enum : int32_t {
  kModeSoftmax = 0,
  kModeGaussian = 1,
  kModeHard = 2,
};

struct Params {
  int64_t n_q;
  int64_t n_s;
  int32_t n_bins;
  int32_t n_work;
  int32_t self_query;    // 1: query and source are the same particle array
  int32_t unique_pairs;  // 1: count each unordered pair once (skip j <= i)
  int32_t mode;          // kModeSoftmax / kModeGaussian
  double r_max;
  double boxsize;        // 0 disables the wrap
  double temperature;
  double soft_alpha;     // gaussian: sigma_b = soft_alpha * (edges[b+1]-edges[b])
  double eps;
  double r_safe;
  double pair_scale;     // 1.0 or 0.5
  int32_t max_leaf_size; // shared-memory leaf capacity for the CUDA kernels
};

JZ_HD inline double mic_component(double d, double boxsize) {
  if (boxsize <= 0.0) return d;
  return d - boxsize * round(d / boxsize);
}

// Minimum image without a division: the cell offset is `rint(d * (1/L))` and
// the remainder is an FMA, which is exact for |d| <= L (Sterbenz), so the
// result is bit-identical to mic_component.  The only case where `rint` and
// `round` disagree is |d| exactly L/2, where they return +/- L/2 -- the same
// separation.  The pair loop calls this three times per pair, so removing the
// three FP64 divisions is the cheapest large win on an Ada-class card, where
// FP64 runs at 1/64 of FP32.  `inv_boxsize` is hoisted out of the loop.
JZ_HD inline double mic_component_fast(double d, double boxsize,
                                       double inv_boxsize) {
  if (boxsize <= 0.0) return d;
  const double k = rint(d * inv_boxsize);
  return fma(-k, boxsize, d);
}

JZ_HD inline double logit(double r, double center, double alpha) {
  const double diff = r - center;
  return -alpha * diff * diff;
}

JZ_HD inline double logit_deriv(double r, double center, double alpha) {
  return -2.0 * alpha * (r - center);
}

// Hard bin for separation `r`: the unique k with
// edges[k] <= r < edges[k + 1], or -1 when r is outside [edges[0], edges[n]).
// This is pyfcfc's convention (half-open bins, upper edge excluded).
template <typename TC>
JZ_HD inline int hard_bin(double r, const TC* edges, int n_bins) {
  if (r < edges[0] || r >= edges[n_bins]) return -1;
  int lo = 0;
  int hi = n_bins;
  while (hi - lo > 1) {
    const int mid = (lo + hi) >> 1;
    if (edges[mid] <= r) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

// --- Gaussian (quadrature) binning -----------------------------------------
// Taps whose weight is below this absolute cutoff are dropped, matching
// cucount's `soft_cutoff=1e-13` and pyfcfc.  The kernel expands outwards from
// the peak bin and stops at the first tap below the cutoff, so it evaluates a
// handful of exps per pair instead of one per bin.
constexpr double kGaussianCutoff = 1e-13;

// mode == kModeGaussian is the width-scaled Gaussian estimator of
// pyfcfc/cucount, not a scalar-temperature kernel.  Per bin b:
//
//   c_b = (e_b + e_{b+1}) / 2,   sigma_b = soft_alpha * (e_{b+1} - e_b),
//   W_b = A_b exp(-(r - c_b)^2 / (2 sigma_b^2)),
//   A_b = (e_{b+1} - e_b) / (sqrt(2 pi) sigma_b) = 1 / (sqrt(2 pi) soft_alpha).
//
// The prefactor is *constant* because sigma scales with the bin width; that is
// what makes the estimator mass-conserving (each pair deposits ~1 total weight)
// and scale invariant across a non-uniform grid.  The kernel derives both
// per-bin quantities from the edges, which is why in this mode the `centers`
// buffer holds the n_bins + 1 edges (hard mode's buffer) rather than centres.
JZ_HD inline double gaussian_inv2sig2(double lo, double hi, double soft_alpha) {
  const double ds = hi - lo;
  return 0.5 / (soft_alpha * soft_alpha * ds * ds);
}

JZ_HD inline double gaussian_log_norm(double soft_alpha) {
  const double two_pi = 6.283185307179586476925286766559;
  return -0.5 * log(two_pi) - log(soft_alpha);
}

JZ_HD inline double gaussian_logit(double r, double center, double inv2sig2,
                                   double log_norm) {
  const double diff = r - center;
  return log_norm - inv2sig2 * diff * diff;
}

JZ_HD inline double gaussian_logit_deriv(double r, double center,
                                         double inv2sig2) {
  return -2.0 * inv2sig2 * (r - center);
}

// Resolve bin b's centre, inverse variance and additive normalisation from the
// grid buffer, which holds centres (softmax) or edges (gaussian/hard).
template <typename TC>
JZ_HD inline void bin_geometry(int32_t mode, const TC* centers, int b,
                               double temperature, double soft_alpha,
                               double* center, double* inv2sig2,
                               double* log_norm) {
  if (mode == kModeGaussian) {
    const double lo = static_cast<double>(centers[b]);
    const double hi = static_cast<double>(centers[b + 1]);
    *center = 0.5 * (lo + hi);
    *inv2sig2 = gaussian_inv2sig2(lo, hi, soft_alpha);
    *log_norm = gaussian_log_norm(soft_alpha);
  } else {
    *center = static_cast<double>(centers[b]);
    *inv2sig2 = 1.0 / (temperature * temperature);
    *log_norm = 0.0;
  }
}

// Normalization state for one pair: max logit and softmax denominator.
// Gaussian mode is *not* normalized (PLAN.md 6.2): its weights already carry
// the quadrature prefactor and cannot overflow (q_b <= 0, A_b = O(1)).
struct PairNorm {
  double m;
  double denom;
  bool softmax;
};

template <typename TC>
JZ_HD inline PairNorm pair_norm(double r, const TC* centers, int n_bins,
                                double temperature, double soft_alpha,
                                int32_t mode) {
  const double alpha = 1.0 / (temperature * temperature);
  PairNorm out;
  out.softmax = (mode == kModeSoftmax);
  out.m = 0.0;
  out.denom = 1.0;
  if (out.softmax) {
    out.m = -INFINITY;
    for (int b = 0; b < n_bins; ++b) {
      const double q = logit(r, centers[b], alpha);
      if (q > out.m) out.m = q;
    }
    out.denom = 0.0;
    for (int b = 0; b < n_bins; ++b) {
      out.denom += exp(logit(r, centers[b], alpha) - out.m);
    }
  }
  return out;
}

JZ_HD inline double bin_weight(double r, double center, double inv2sig2,
                               double log_norm, const PairNorm& n) {
  const double q = gaussian_logit(r, center, inv2sig2, log_norm);
  if (!n.softmax) return exp(q);
  return exp(q - n.m) / n.denom;
}

// Streaming softmax/Gaussian statistics for one pair.  Returns A, B, C:
//   A = sum_b g_b W_b, B = sum_b W_b q'_b, C = sum_b g_b W_b q'_b.
//
// Hard mode is the degenerate case W_b = 1[b == k(r)] (half-open bin k, cf.
// `hard_bin`): the bin *assignment* is piecewise constant in r, so q'_b = 0 and
// therefore B = C = 0 and dL/dr = 0 -- coordinate cotangents vanish.  The pair
// *weight* still multiplies the indicator, so A = g_k is not zero and
// dL/dw_q = pair_scale * w_s * g_k is the exact derivative of a hard count.
// Returning zeros there would be wrong, so hard mode flows through the same
// backward kernel as the smooth modes.
template <typename T, typename TC>
JZ_HD inline void pair_statistics(double r, const TC* centers, int n_bins,
                                  double temperature, double soft_alpha,
                                  int32_t mode,
                                  const T* g, double* A, double* B,
                                  double* C, double* weight_sum,
                                  double* max_logit) {
  if (mode == kModeHard) {
    const int k = hard_bin(r, centers, n_bins);
    *A = k >= 0 ? static_cast<double>(g[k]) : 0.0;
    *B = 0.0;
    *C = 0.0;
    if (weight_sum != nullptr) *weight_sum = 1.0;
    if (max_logit != nullptr) *max_logit = 0.0;
    return;
  }
  if (mode == kModeGaussian && r < static_cast<double>(centers[0])) {
    // The width-scaled estimator is truncated to the requested binning range,
    // exactly like cucount `soft_pad=0` and pyfcfc: a pair below the first edge
    // is outside every bin, so it must not leak into bin 0.
    *A = 0.0;
    *B = 0.0;
    *C = 0.0;
    if (weight_sum != nullptr) *weight_sum = 0.0;
    if (max_logit != nullptr) *max_logit = 0.0;
    return;
  }
  const PairNorm n = pair_norm(r, centers, n_bins, temperature, soft_alpha, mode);
  if (mode == kModeGaussian) {
    const int k = hard_bin(r, centers, n_bins);
    if (k < 0) {
      *A = 0.0;
      *B = 0.0;
      *C = 0.0;
      if (weight_sum != nullptr) *weight_sum = 0.0;
      if (max_logit != nullptr) *max_logit = 0.0;
      return;
    }
    // Start at the peak bin and expand outwards, stopping at the first tap
    // below the absolute cutoff.  A fixed index half-width is wrong on
    // geometric grids: sigma_b grows with the bin, so a far wide bin can
    // still carry weight above the cutoff several bins away.
    double a = 0.0, bb = 0.0, c = 0.0;
    for (int b = k; b >= 0; --b) {
      double center, inv2sig2, log_norm;
      bin_geometry(mode, centers, b, temperature, soft_alpha,
                   &center, &inv2sig2, &log_norm);
      const double w = bin_weight(r, center, inv2sig2, log_norm, n);
      if (w < kGaussianCutoff) break;
      const double qp = gaussian_logit_deriv(r, center, inv2sig2);
      const double gb = static_cast<double>(g[b]);
      a += gb * w;
      bb += w * qp;
      c += gb * w * qp;
    }
    for (int b = k + 1; b < n_bins; ++b) {
      double center, inv2sig2, log_norm;
      bin_geometry(mode, centers, b, temperature, soft_alpha,
                   &center, &inv2sig2, &log_norm);
      const double w = bin_weight(r, center, inv2sig2, log_norm, n);
      if (w < kGaussianCutoff) break;
      const double qp = gaussian_logit_deriv(r, center, inv2sig2);
      const double gb = static_cast<double>(g[b]);
      a += gb * w;
      bb += w * qp;
      c += gb * w * qp;
    }
    *A = a;
    *B = bb;
    *C = c;
    if (weight_sum != nullptr) *weight_sum = n.denom;
    if (max_logit != nullptr) *max_logit = n.m;
    return;
  }
  double a = 0.0, bb = 0.0, c = 0.0;
  for (int b = 0; b < n_bins; ++b) {
    double center, inv2sig2, log_norm;
    bin_geometry(mode, centers, b, temperature, soft_alpha,
                 &center, &inv2sig2, &log_norm);
    const double w = bin_weight(r, center, inv2sig2, log_norm, n);
    const double qp = gaussian_logit_deriv(r, center, inv2sig2);
    const double gb = static_cast<double>(g[b]);
    a += gb * w;
    bb += w * qp;
    c += gb * w * qp;
  }
  *A = a;
  *B = bb;
  *C = c;
  if (weight_sum != nullptr) *weight_sum = n.denom;
  if (max_logit != nullptr) *max_logit = n.m;
}

// Forward contribution of one accepted pair.
template <typename T, typename TC>
JZ_HD inline void accumulate_pair_forward(double r, const TC* centers,
                                          int n_bins, double temperature,
                                          double soft_alpha,
                                          int32_t mode, double pair_weight,
                                          double pair_scale, T* hist) {
  if (mode == kModeGaussian && r < static_cast<double>(centers[0])) {
    return;  // outside the requested binning range (see pair_statistics)
  }
  const PairNorm n = pair_norm(r, centers, n_bins, temperature, soft_alpha, mode);
  const double scale = pair_weight * pair_scale;
  if (mode == kModeGaussian) {
    const int k = hard_bin(r, centers, n_bins);
    if (k < 0) return;
    for (int b = k; b >= 0; --b) {
      double center, inv2sig2, log_norm;
      bin_geometry(mode, centers, b, temperature, soft_alpha,
                   &center, &inv2sig2, &log_norm);
      const double w = bin_weight(r, center, inv2sig2, log_norm, n);
      if (w < kGaussianCutoff) break;
      hist[b] += static_cast<T>(scale * w);
    }
    for (int b = k + 1; b < n_bins; ++b) {
      double center, inv2sig2, log_norm;
      bin_geometry(mode, centers, b, temperature, soft_alpha,
                   &center, &inv2sig2, &log_norm);
      const double w = bin_weight(r, center, inv2sig2, log_norm, n);
      if (w < kGaussianCutoff) break;
      hist[b] += static_cast<T>(scale * w);
    }
    return;
  }
  for (int b = 0; b < n_bins; ++b) {
    double center, inv2sig2, log_norm;
    bin_geometry(mode, centers, b, temperature, soft_alpha,
                 &center, &inv2sig2, &log_norm);
    hist[b] += static_cast<T>(scale * bin_weight(r, center, inv2sig2,
                                                 log_norm, n));
  }
}

// Backward contribution of one accepted pair: position and weight cotangents.
template <typename T, typename TC>
JZ_HD inline void accumulate_pair_backward(double r, const double d[3],
                                           const TC* centers, int n_bins,
                                           double temperature, double soft_alpha,
                                           int32_t mode,
                                           double wq, double ws,
                                           double pair_scale,
                                           const T* g, T* gpos_q,
                                           T* gpos_s, T* gwq, T* gws) {
  double A = 0.0, B = 0.0, C = 0.0;
  pair_statistics(r, centers, n_bins, temperature, soft_alpha, mode, g, &A, &B,
                  &C, nullptr, nullptr);
  const double dL_dr = (mode == kModeSoftmax) ? (C - A * B) : C;
  // The pair weight a_ij = wq * ws (times pair_scale) multiplies every
  // derivative of the pair: dL/dr_pair = a_ij * dL/dr.
  const double s = (pair_scale * wq * ws) * dL_dr / r;

  for (int k = 0; k < 3; ++k) {
    const T inc = static_cast<T>(s * d[k]);
    gpos_q[k] += inc;
    gpos_s[k] -= inc;
  }
  *gwq += static_cast<T>(pair_scale * ws * A);
  *gws += static_cast<T>(pair_scale * wq * A);
}

// Periodic lower bound between two axis-aligned boxes (PLAN.md 10.3).
JZ_HD inline double interval_gap(double a0, double a1, double b0, double b1,
                                 double boxsize) {
  if (boxsize <= 0.0) {
    if (a1 < b0) return b0 - a1;
    if (b1 < a0) return a0 - b1;
    return 0.0;
  }
  double best = INFINITY;
  for (int s = -1; s <= 1; ++s) {
    const double shift = s * boxsize;
    double gap = 0.0;
    if (a1 < b0 + shift) {
      gap = (b0 + shift) - a1;
    } else if (b1 + shift < a0) {
      gap = a0 - (b1 + shift);
    }
    if (gap < best) best = gap;
  }
  return best > 0.0 ? best : 0.0;
}

JZ_HD inline double box_lower_bound(const double* qlo, const double* qhi,
                                    const double* slo, const double* shi,
                                    double boxsize) {
  double r2 = 0.0;
  for (int k = 0; k < 3; ++k) {
    const double g = interval_gap(qlo[k], qhi[k], slo[k], shi[k], boxsize);
    r2 += g * g;
  }
  return sqrt(r2);
}

// ---------------------------------------------------------------------------
// Dual-tree work queue (device-side replacement for the host descent)
//
// The host Python descent in `jzradius.traversal.build_work_items` is O(nodes)
// of interpreted work and dominates every GPU call (D012).  The same descent is
// expressed here so that it can run one level at a time on the device: each
// frontier item is pruned, emitted as a leaf pair, or expanded into child pairs.
// `plan_pair` is the single source of truth for that decision and is shared by
// the CUDA kernel and the CPU mirror, exactly like the pair arithmetic above.
// ---------------------------------------------------------------------------

enum PairAction {
  kPairPrune = 0,      // disjoint within r_max: drop
  kPairEmit = 1,       // both leaves: emit a work item
  kPairExpandQ = 2,    // split the query node
  kPairExpandS = 3,    // split the source node
  kPairExpandDiag = 4  // self-pair (nq == ns): expand the upper triangle
};

struct NodeArrays {
  const int32_t* start;
  const int32_t* count;
  const int32_t* left;  // first child id, negative for a leaf
  const int32_t* right; // one past the last child id
  const double* lo;     // (n, 3) tight lower corner
  const double* hi;     // (n, 3) tight upper corner
};

struct PairPlan {
  int action;
  int32_t c0;
  int32_t c1;
};

JZ_HD inline bool node_is_leaf(const NodeArrays& n, int32_t i) {
  return n.left[i] < 0;
}

JZ_HD inline PairPlan plan_pair(const NodeArrays& q, const NodeArrays& s,
                                int32_t nq, int32_t ns, double r_max,
                                double prune_tol, double boxsize,
                                int32_t self_query) {
  PairPlan p{kPairPrune, 0, 0};
  const double lb =
      box_lower_bound(q.lo + 3 * nq, q.hi + 3 * nq, s.lo + 3 * ns,
                      s.hi + 3 * ns, boxsize);
  if (lb > r_max + prune_tol) return p;
  const bool lq = node_is_leaf(q, nq);
  const bool ls = node_is_leaf(s, ns);
  if (lq && ls) {
    p.action = kPairEmit;
    return p;
  }
  if (self_query && nq == ns) {
    p.action = kPairExpandDiag;
    p.c0 = q.left[nq];
    p.c1 = q.right[nq];
    return p;
  }
  const bool expand_q =
      (!lq) && (ls || q.count[nq] >= s.count[ns]);
  if (expand_q) {
    p.action = kPairExpandQ;
    p.c0 = q.left[nq];
    p.c1 = q.right[nq];
  } else {
    p.action = kPairExpandS;
    p.c0 = s.left[ns];
    p.c1 = s.right[ns];
  }
  return p;
}

}  // namespace jzradius

#endif  // JZRADIUS_KERNELS_CUH_
