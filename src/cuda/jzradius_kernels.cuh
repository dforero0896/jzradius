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
//   * Distances use the componentwise minimum-image convention with per-axis
//     box lengths; a non-positive `boxsize[k]` disables the wrap on axis k.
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

// Line-of-sight convention, identical to cucount's LOS_TYPE so both can be
// compared pair by pair.  ``kLosNone`` is never a valid request.
enum : int32_t {
  kLosNone = 0,
  kLosFirstPoint = 1,
  kLosEndpoint = 2,
  kLosMidpoint = 3,
  kLosX = 4,
  kLosY = 5,
  kLosZ = 6,
};

//: Highest multipole order the kernel evaluates (cucount's ELLMAX).
constexpr int kMaxEll = 8;

// Compact work-item encoding (M11.1): one leaf range (start, count) per int32.
// The split point is derived from the particle count so both traversal and leaf
// kernels agree without extra metadata buffers.  `-1` is the sentinel row.
JZ_HD inline int32_t work_start_bits(int64_t n_q, int64_t n_s) {
  int64_t n = n_q > n_s ? n_q : n_s;
  if (n < 1) n = 1;
  int32_t bits = 1;
  while (bits < 31 && (int64_t(1) << bits) <= n) ++bits;
  return bits;
}

JZ_HD inline int32_t pack_work_range(int32_t start, int32_t count,
                                     int32_t start_bits) {
  const int32_t count_bits = 32 - start_bits;
  const uint32_t s = static_cast<uint32_t>(start);
  const uint32_t c = static_cast<uint32_t>(count - 1);
  return static_cast<int32_t>((s << count_bits) | c);
}

JZ_HD inline bool decode_work_range(int32_t raw, int32_t start_bits,
                                    int32_t* start, int32_t* count) {
  if (raw == -1) return false;
  const uint32_t u = static_cast<uint32_t>(raw);
  const int32_t count_bits = 32 - start_bits;
  *start = static_cast<int32_t>(u >> count_bits);
  *count = static_cast<int32_t>(
      (u & ((uint32_t(1) << count_bits) - uint32_t(1))) + uint32_t(1));
  return true;
}

struct Params {
  int64_t n_q;
  int64_t n_s;
  int32_t n_bins;
  int32_t n_work;
  int32_t work_bits;     // start-bit split for compact (M11.1) work rows
  int32_t self_query;    // 1: query and source are the same particle array
  int32_t unique_pairs;  // 1: count each unordered pair once (skip j <= i)
  int32_t n_splits;      // >0: jackknife split labels, 3*n_splits raw blocks
  int32_t mode;          // kModeSoftmax / kModeGaussian
  double r_max;
  double boxsize[3];     // per-axis lengths; <= 0 disables the wrap on that axis
  double temperature;
  double soft_alpha;     // gaussian: sigma_b = soft_alpha * (edges[b+1]-edges[b])
  double eps;
  double r_safe;
  double pair_scale;     // 1.0 or 0.5
  int32_t max_leaf_size; // shared-memory leaf capacity for the CUDA kernels
  int32_t n_ells;        // number of requested multipole orders (>= 1)
  int32_t ell_max;       // largest ell in `ells`, for the Legendre recurrence
  int32_t los;           // kLos* above; only read when ell_max > 0
  int32_t n_bins2;       // second binning axis (rp_pi): pi bins
  int32_t rp_pi;         // 1: bin by (s_perp, pi) instead of s
  // Soft axes of the binned coordinate(s).  Bit 0 is the first axis (s, theta
  // or rp) and bit 1 the pi axis; hard mode and the s/theta soft paths leave
  // this at 1, and only `(rp, pi)` can soften one axis without the other.
  int32_t soft_axes;
  // 1: the first soft axis is *theta*, in radians, and `edges2` holds its grid
  // (edges for gaussian, centres for softmax) instead of the pi edges.
  int32_t soft_theta;
  int32_t s_mu;      // 1: bin by (s, mu) instead of s; edges2 holds mu edges
  int32_t k_axis;    // 1: hard (s, k) + pole; edges2 holds explicit k values
  int32_t sattrs;    // pair-selection bitmask: 1 = s range, 2 = cos(theta)
  double sel_s_min;
  double sel_s_max;
  double sel_cos_lo;
  double sel_cos_hi;
};

// Cells in one per-block/flat histogram.
JZ_HD inline int32_t hist_cells(const Params& p) {
  if (p.rp_pi) return p.n_bins * p.n_bins2;
  if (p.s_mu || p.k_axis) return p.n_bins * p.n_bins2 * p.n_ells;
  return p.n_bins * p.n_ells;
}

// Raw split counts occupy three blocks per split (ii, ij, ji).  Without split
// labels the histogram is one flat block, exactly as before.
JZ_HD inline int32_t hist_blocks(const Params& p) {
  return p.n_splits > 0 ? 3 * p.n_splits : 1;
}

JZ_HD inline int32_t hist_total_cells(const Params& p) {
  return hist_cells(p) * hist_blocks(p);
}

JZ_HD inline int32_t split_target_blocks(const Params& p, int64_t split_q,
                                         int64_t split_s, int* blocks) {
  if (split_q == split_s) {
    blocks[0] = static_cast<int32_t>(split_q);
    return 1;
  }
  blocks[0] = p.n_splits + static_cast<int32_t>(split_q);
  blocks[1] = 2 * p.n_splits + static_cast<int32_t>(split_s);
  return 2;
}

JZ_HD inline double clamp_unit(double x) {
  return x > 1.0 ? 1.0 : (x < -1.0 ? -1.0 : x);
}

// Legendre polynomials P_0..P_lmax at ``mu`` (three-term recurrence).
template <int N>
JZ_HD inline void legendre_all(double mu, int lmax, double* P) {
  if (N > 0) P[0] = 1.0;
  if (lmax >= 1 && N > 1) P[1] = mu;
  for (int l = 2; l <= lmax && l < N; ++l) {
    P[l] = ((2.0 * l - 1.0) * mu * P[l - 1] - (l - 1.0) * P[l - 2]) /
           static_cast<double>(l);
  }
}

// Derivatives P_0'..P_lmax' by differentiating the same recurrence.  This
// avoids the 1/(1 - mu^2) form, which is singular at the poles where real
// pairs do land.
template <int N>
JZ_HD inline void legendre_deriv_all(double mu, int lmax, const double* P,
                                     double* dP) {
  if (N > 0) dP[0] = 0.0;
  if (lmax >= 1 && N > 1) dP[1] = 1.0;
  for (int l = 2; l <= lmax && l < N; ++l) {
    dP[l] = ((2.0 * l - 1.0) * (P[l - 1] + mu * dP[l - 1]) -
             (l - 1.0) * dP[l - 2]) /
            static_cast<double>(l);
  }
}

// Spherical Bessel j_l(x) and its derivative for the orders cucount's
// `get_bessel` evaluates (even ell 0, 2, 4).  Other orders return zero, as in
// cucount's default switch branch; the frontend rejects them for the k axis.
JZ_HD inline double spherical_bessel(int ell, double x) {
  if (x < 0.1) {
    const double x2 = x * x;
    switch (ell) {
      case 0:
        return 1.0 - x2 / 6.0 + x2 * x2 / 120.0 -
               x2 * x2 * x2 / 5040.0;
      case 2:
        return x2 / 15.0 - x2 * x2 / 210.0 + x2 * x2 * x2 / 11340.0;
      case 4:
        return x2 * x2 / 945.0 - x2 * x2 * x2 / 10395.0;
      default:
        return 0.0;
    }
  }
  const double invx = 1.0 / x;
  const double invx2 = invx * invx;
  switch (ell) {
    case 0:
      return sin(x) * invx;
    case 2:
      return (3.0 * invx2 - 1.0) * sin(x) * invx -
             3.0 * cos(x) * invx2;
    case 4: {
      const double invx3 = invx2 * invx;
      const double invx4 = invx2 * invx2;
      return 5.0 * (2.0 * invx2 - 21.0 * invx4) * cos(x) +
             (invx - 45.0 * invx3 + 105.0 * invx2 * invx3) * sin(x);
    }
    default:
      return 0.0;
  }
}

JZ_HD inline double spherical_bessel_deriv(int ell, double x) {
  if (x < 0.1) {
    const double x2 = x * x;
    switch (ell) {
      case 0:
        return -x / 3.0 + x * x2 / 30.0 - x * x2 * x2 / 840.0;
      case 2:
        return 2.0 * x / 15.0 - 2.0 * x * x2 / 105.0 +
               x * x2 * x2 / 1890.0;
      case 4:
        return 4.0 * x * x2 / 945.0 - 6.0 * x * x2 * x2 / 10395.0;
      default:
        return 0.0;
    }
  }
  const double invx = 1.0 / x;
  const double invx2 = invx * invx;
  const double invx3 = invx2 * invx;
  const double invx4 = invx2 * invx2;
  switch (ell) {
    case 0:
      return (x * cos(x) - sin(x)) * invx2;
    case 2:
      return (9.0 * invx3 - invx) * cos(x) +
             (4.0 * invx2 - 9.0 * invx4) * sin(x);
    case 4:
      return (invx - 65.0 * invx3 + 525.0 * invx4 * invx) * cos(x) +
             (-11.0 * invx2 + 240.0 * invx4 - 525.0 * invx4 * invx2) *
                 sin(x);
    default:
      return 0.0;
  }
}

// Gradients of the parallel separation s_parallel = d . u with respect to the
// two particle positions (d = q - s).  ``mu`` is obtained by dividing by r.
struct LosGrad {
  double gq[3];
  double gs[3];
};

JZ_HD inline void normalize3(const double v[3], double* out, double* norm) {
  const double n2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
  const double n = sqrt(n2);
  if (n > 0.0) {
    out[0] = v[0] / n;
    out[1] = v[1] / n;
    out[2] = v[2] / n;
  } else {
    out[0] = out[1] = out[2] = 0.0;
  }
  *norm = n;
}

// Unit line-of-sight vector under cucount's conventions.
//
// ``d`` is the (minimum-image) separation q - s, while ``q`` and ``s`` are the
// *stored* positions.  cucount normalises the stored positions to unit
// vectors before projecting, even in a periodic Cartesian box; the periodic
// wrap is applied to the separation only.  Mirroring that exactly is what
// makes the multipoles and (rp, pi) comparable.
//
// When ``grad`` is non-null it receives d(s_parallel)/dx_q and
// d(s_parallel)/dx_s, so the caller forms
//     dmu/dx_q = gq / r - mu * d / r^2,
//     dmu/dx_s = gs / r + mu * d / r^2.
JZ_HD inline void los_unit(const double d[3], const double q[3],
                           const double s[3], int32_t los, double* u,
                           LosGrad* grad) {
  double gq[3] = {0.0, 0.0, 0.0};
  double gs[3] = {0.0, 0.0, 0.0};

  if (los == kLosX || los == kLosY || los == kLosZ) {
    const int axis = (los == kLosX) ? 0 : (los == kLosY ? 1 : 2);
    u[0] = u[1] = u[2] = 0.0;
    u[axis] = 1.0;
    gq[axis] = 1.0;
    gs[axis] = -1.0;
  } else {
    double uq[3], us[3];
    double qn, sn;
    normalize3(q, uq, &qn);
    normalize3(s, us, &sn);
    double v[3];
    if (los == kLosFirstPoint) {
      u[0] = uq[0];
      u[1] = uq[1];
      u[2] = uq[2];
      const double du = d[0] * uq[0] + d[1] * uq[1] + d[2] * uq[2];
      // gq = u + P_q d / |q|;  gs = -u.
      for (int c = 0; c < 3; ++c) {
        gq[c] = u[c] + (qn > 0.0 ? (d[c] - du * uq[c]) / qn : 0.0);
        gs[c] = -u[c];
      }
    } else if (los == kLosEndpoint) {
      u[0] = us[0];
      u[1] = us[1];
      u[2] = us[2];
      const double du = d[0] * us[0] + d[1] * us[1] + d[2] * us[2];
      for (int c = 0; c < 3; ++c) {
        gq[c] = u[c];
        gs[c] = -u[c] + (sn > 0.0 ? (d[c] - du * us[c]) / sn : 0.0);
      }
    } else {  // midpoint: lhat = unit(q + s), cucount's convention
      v[0] = q[0] + s[0];
      v[1] = q[1] + s[1];
      v[2] = q[2] + s[2];
      double vn;
      normalize3(v, u, &vn);
      const double du = d[0] * u[0] + d[1] * u[1] + d[2] * u[2];
      // d u / d q = d u / d s = (I - u u^T) / |q + s|.
      const double c = vn > 0.0 ? 1.0 / vn : 0.0;
      for (int c3 = 0; c3 < 3; ++c3) {
        const double w = c * (d[c3] - du * u[c3]);
        gq[c3] = u[c3] + w;
        gs[c3] = -u[c3] + w;
      }
    }
  }

  if (grad != nullptr) {
    for (int c = 0; c < 3; ++c) {
      grad->gq[c] = gq[c];
      grad->gs[c] = gs[c];
    }
  }
}

// Cosine of the line-of-sight angle under cucount's orientation convention:
// ``d`` is the jzradius separation ``q - s``, while cucount measures
// ``mu = (s - q) . u / |q - s|`` (the same sign flip as ``pi`` below).  When
// ``grad`` is non-null it receives the derivatives of ``d . u`` multiplied by
// -1 too, so the caller's ``dmu/dx = grad / r -/+ mu d / r^2`` formulas stay
// valid for the negated ``mu``.
JZ_HD inline double pair_mu(const double d[3], const double q[3],
                            const double s[3], int32_t los, double r,
                            LosGrad* grad) {
  double u[3];
  los_unit(d, q, s, los, u, grad);
  const double sp = d[0] * u[0] + d[1] * u[1] + d[2] * u[2];
  if (grad != nullptr) {
    for (int c = 0; c < 3; ++c) {
      grad->gq[c] = -grad->gq[c];
      grad->gs[c] = -grad->gs[c];
    }
  }
  return r > 0.0 ? -sp / r : 0.0;
}

// Signed (s_perp, pi) of one pair.  ``d`` is the jzradius separation
// ``q - s``; cucount measures ``pi = (s - q) . u``, hence the minus sign.
// Folded-pi oracles must fold explicitly; ``s_perp`` is non-negative and
// guarded at the rp = 0 pole where float round-off can make r^2 < pi^2.
JZ_HD inline void pair_rp_pi(double r, const double d[3], const double q[3],
                             const double s[3], int32_t los, double* rp,
                             double* pi) {
  double u[3];
  los_unit(d, q, s, los, u, nullptr);
  const double par = d[0] * u[0] + d[1] * u[1] + d[2] * u[2];
  const double perp2 = r * r - par * par;
  *pi = -par;  // cucount's orientation: (s - q) . u
  *rp = perp2 > 0.0 ? sqrt(perp2) : 0.0;
}

// Pair selection (cucount's SelectionAttrs).  ``sattrs`` bit 0 restricts the
// separation to [sel_s_min, sel_s_max] (inclusive, compared as r^2 like
// cucount); bit 1 restricts the opening angle between the two *stored*
// position vectors to cos(theta) in [sel_cos_lo, sel_cos_hi] (inclusive).
// Bounds behind an unset bit are dormant, so no default rejects a pair.
JZ_HD inline bool pair_selected(const Params& p, double r, const double q[3],
                                const double s[3]) {
  if (p.sattrs & 1) {
    const double r2 = r * r;
    if (r2 < p.sel_s_min * p.sel_s_min ||
        r2 > p.sel_s_max * p.sel_s_max) {
      return false;
    }
  }
  if (p.sattrs & 2) {
    const double q2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2];
    const double s2 = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
    double c = -2.0;
    if (q2 > 0.0 && s2 > 0.0) {
      c = (q[0] * s[0] + q[1] * s[1] + q[2] * s[2]) /
          sqrt(q2 * s2);
      c = clamp_unit(c);
    }
    if (c < p.sel_cos_lo || c > p.sel_cos_hi) return false;
  }
  return true;
}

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

// Device/host atomic accumulation.  The CPU mirror is serial, and the header is
// also compiled by nvcc's host pass, where ``atomicAdd`` is not available.
template <typename T>
JZ_HD inline void atomic_add(T* dst, T value) {
#if defined(__CUDA_ARCH__)
  atomicAdd(dst, value);
#else
  *dst += value;
#endif
}

// Forward contribution of one accepted pair to the *hard* multipoles.
//
// H[b, l] = a_ij * (2l+1) P_l(mu) 1[edges[b] <= r < edges[b+1]]
//
// ``q`` and ``s`` must already be oriented like ``d`` (q - s).  With
// ``symmetrise`` the pair contributes the average of both orientations,
// 0.5 * [P_l(mu(q,s)) + P_l(mu(s,q))]; that is the quantity whose ordered
// double equals cucount's autocorrelation for *every* line of sight (for the
// global axes and midpoint it reduces to the single orientation).  With
// ``n_ells == 1 && ell_max == 0`` this is the isotropic count and the code
// path is exactly the old one.
template <typename T, typename TG, typename TC>
JZ_HD inline void accumulate_pair_forward_multi(
    double r, const double d[3], const double q[3], const double s[3],
    const TC* centers, int n_bins, int32_t los, const int32_t* ells,
    int n_ells, int ell_max, double pair_weight, double pair_scale, TG* hist,
    bool symmetrise = false) {
  const int k = hard_bin(r, centers, n_bins);
  if (k < 0) return;
  const double scale = pair_weight * pair_scale;
  if (n_ells <= 1 && ell_max == 0) {
    atomic_add<TG>(hist + k, static_cast<TG>(scale));
    return;
  }
  const int n_dir = symmetrise ? 2 : 1;
  const double avg = symmetrise ? 0.5 : 1.0;
  const int base = k * n_ells;
  for (int dir = 0; dir < n_dir; ++dir) {
    const double dd[3] = {dir ? -d[0] : d[0], dir ? -d[1] : d[1],
                          dir ? -d[2] : d[2]};
    const double mu = clamp_unit(
        pair_mu(dd, dir ? s : q, dir ? q : s, los, r, nullptr));
    double P[kMaxEll + 1];
    legendre_all<kMaxEll + 1>(mu, ell_max, P);
    for (int ill = 0; ill < n_ells; ++ill) {
      const int l = ells[ill];
      atomic_add<TG>(hist + base + ill,
                     static_cast<TG>(avg * scale * (2.0 * l + 1.0) * P[l]));
    }
  }
}

// Backward contribution of one accepted hard-multipole pair.  The histogram is
// linear in mu and the hard bin assignment is piecewise constant in r, so
//
//   A = sum_l g[k,l] (2l+1) P_l(mu),   D = sum_l g[k,l] (2l+1) P_l'(mu)
//
// give the weight cotangents (A) and the position cotangents (D dmu/dx).
// ``symmetrise`` mirrors the forward convention: each pair contributes
// 0.5 * [f(q, s) + f(s, q)], with the cotangents routed to the particle that
// plays each role.
template <typename T, typename TG, typename TC>
JZ_HD inline void accumulate_pair_backward_multi(
    double r, const double d[3], const double q[3], const double s[3],
    const TC* centers, int n_bins, int32_t los, const int32_t* ells,
    int n_ells, int ell_max, double wq, double ws, double pair_scale,
    const TG* g, T* gpos_q, T* gpos_s, T* gwq, T* gws,
    bool symmetrise = false) {
  const int k = hard_bin(r, centers, n_bins);
  if (k < 0) return;
  if (n_ells <= 1 && ell_max == 0) {
    const double gk = static_cast<double>(g[k]);
    atomic_add<T>(gwq, static_cast<T>(pair_scale * ws * gk));
    atomic_add<T>(gws, static_cast<T>(pair_scale * wq * gk));
    return;
  }
  const int n_dir = symmetrise ? 2 : 1;
  const double ps = symmetrise ? 0.5 * pair_scale : pair_scale;
  for (int dir = 0; dir < n_dir; ++dir) {
    const double dd[3] = {dir ? -d[0] : d[0], dir ? -d[1] : d[1],
                          dir ? -d[2] : d[2]};
    const double* qq = dir ? s : q;
    const double* ss = dir ? q : s;
    const double wq_c = dir ? ws : wq;
    const double ws_c = dir ? wq : ws;
    const double mu = clamp_unit(pair_mu(dd, qq, ss, los, r, nullptr));
    double P[kMaxEll + 1], dP[kMaxEll + 1];
    legendre_all<kMaxEll + 1>(mu, ell_max, P);
    legendre_deriv_all<kMaxEll + 1>(mu, ell_max, P, dP);
    double A = 0.0, D = 0.0;
    for (int ill = 0; ill < n_ells; ++ill) {
      const int l = ells[ill];
      const double gl = static_cast<double>(g[k * n_ells + ill]);
      const double w = 2.0 * l + 1.0;
      A += w * gl * P[l];
      D += w * gl * dP[l];
    }
    if (D != 0.0) {
      LosGrad grad;
      pair_mu(dd, qq, ss, los, r, &grad);
      const double a = ps * wq_c * ws_c * D;
      const double inv_r = 1.0 / r;
      const double inv_r2 = inv_r * inv_r;
      T* gq_c = dir ? gpos_s : gpos_q;
      T* gs_c = dir ? gpos_q : gpos_s;
      for (int c = 0; c < 3; ++c) {
        const double dmq = grad.gq[c] * inv_r - mu * dd[c] * inv_r2;
        const double dms = grad.gs[c] * inv_r + mu * dd[c] * inv_r2;
        atomic_add<T>(gq_c + c, static_cast<T>(a * dmq));
        atomic_add<T>(gs_c + c, static_cast<T>(a * dms));
      }
    }
    atomic_add<T>(dir ? gws : gwq, static_cast<T>(ps * ws_c * A));
    atomic_add<T>(dir ? gwq : gws, static_cast<T>(ps * wq_c * A));
  }
}

// --- Cartesian projections: (s_perp, pi) ------------------------------------
//
// Like the hard-s count, the bin assignment is piecewise constant in the
// positions, so the coordinate cotangents vanish and only the pair weight
// carries a derivative.  ``pi`` is signed (cucount); pyfcfc reports |pi|.
template <typename T, typename TC>
JZ_HD inline int rp_pi_slot(double r, const double d[3], const double q[3],
                            const double s[3], const TC* rp_edges, int n_rp,
                            const TC* pi_edges, int n_pi, int32_t los) {
  double rp, pi;
  pair_rp_pi(r, d, q, s, los, &rp, &pi);
  const int i1 = hard_bin(rp, rp_edges, n_rp);
  if (i1 < 0) return -1;
  const int i2 = hard_bin(pi, pi_edges, n_pi);
  if (i2 < 0) return -1;
  return i1 * n_pi + i2;
}

template <typename T, typename TC, typename TG>
JZ_HD inline void accumulate_pair_forward_rp_pi(
    double r, const double d[3], const double q[3], const double s[3],
    const TC* rp_edges, int n_rp, const TC* pi_edges, int n_pi, int32_t los,
    double pair_weight, double pair_scale, TG* hist, bool symmetrise) {
  const double scale = pair_weight * pair_scale;
  if (symmetrise) {
    // pi is odd under swapping the pair, so the two orientations usually land
    // in *different* pi bins: store half in each and let the 2x of the
    // autocorrelation convention reproduce cucount's ordered counts.
    const int k0 = rp_pi_slot<T, TC>(r, d, q, s, rp_edges, n_rp, pi_edges,
                                     n_pi, los);
    if (k0 >= 0) atomic_add<TG>(hist + k0, static_cast<TG>(0.5 * scale));
    const double dd[3] = {-d[0], -d[1], -d[2]};
    const int k1 = rp_pi_slot<T, TC>(r, dd, s, q, rp_edges, n_rp, pi_edges,
                                     n_pi, los);
    if (k1 >= 0) atomic_add<TG>(hist + k1, static_cast<TG>(0.5 * scale));
    return;
  }
  const int k = rp_pi_slot<T, TC>(r, d, q, s, rp_edges, n_rp, pi_edges, n_pi,
                                  los);
  if (k >= 0) atomic_add<TG>(hist + k, static_cast<TG>(scale));
}

template <typename T, typename TC, typename TG>
JZ_HD inline void accumulate_pair_backward_rp_pi(
    double r, const double d[3], const double q[3], const double s[3],
    const TC* rp_edges, int n_rp, const TC* pi_edges, int n_pi, int32_t los,
    double wq, double ws, double pair_scale, const TG* g, T* gwq, T* gws,
    bool symmetrise) {
  double gk = 0.0;
  if (symmetrise) {
    const int k0 = rp_pi_slot<T, TC>(r, d, q, s, rp_edges, n_rp, pi_edges,
                                     n_pi, los);
    const double dd[3] = {-d[0], -d[1], -d[2]};
    const int k1 = rp_pi_slot<T, TC>(r, dd, s, q, rp_edges, n_rp, pi_edges,
                                     n_pi, los);
    if (k0 >= 0) gk += 0.5 * static_cast<double>(g[k0]);
    if (k1 >= 0) gk += 0.5 * static_cast<double>(g[k1]);
  } else {
    const int k = rp_pi_slot<T, TC>(r, d, q, s, rp_edges, n_rp, pi_edges,
                                    n_pi, los);
    if (k < 0) return;
    gk = static_cast<double>(g[k]);
  }
  atomic_add<T>(gwq, static_cast<T>(pair_scale * ws * gk));
  atomic_add<T>(gws, static_cast<T>(pair_scale * wq * gk));
}

// --- (s, mu) ---------------------------------------------------------------
//
// Hard 2-D binning on the separation and the signed cosine of the line-of-
// sight angle (cucount's `BinAttrs(s=..., mu=...)`).  Like `(rp, pi)` the bin
// assignment is piecewise constant, so only the weight cotangents are non-zero
// and an unordered self pair stores half in each orientation's mu bin (mu is
// odd under swapping the pair).
template <typename T, typename TC>
JZ_HD inline int s_mu_slot(double r, const double d[3], const double q[3],
                           const double s[3], const TC* s_edges, int n_s,
                           const TC* mu_edges, int n_mu, int32_t los) {
  const int i1 = hard_bin(r, s_edges, n_s);
  if (i1 < 0) return -1;
  const double mu =
      clamp_unit(pair_mu(d, q, s, los, r, nullptr));
  const int i2 = hard_bin(mu, mu_edges, n_mu);
  if (i2 < 0) return -1;
  return i1 * n_mu + i2;
}

template <typename T, typename TC, typename TG>
JZ_HD inline void accumulate_pair_forward_s_mu(
    double r, const double d[3], const double q[3], const double s[3],
    const TC* s_edges, int n_s, const TC* mu_edges, int n_mu, int32_t los,
    double pair_weight, double pair_scale, TG* hist, bool symmetrise) {
  const double scale = pair_weight * pair_scale;
  if (symmetrise) {
    const int k0 = s_mu_slot<T, TC>(r, d, q, s, s_edges, n_s, mu_edges, n_mu,
                                    los);
    if (k0 >= 0) atomic_add<TG>(hist + k0, static_cast<TG>(0.5 * scale));
    const double dd[3] = {-d[0], -d[1], -d[2]};
    const int k1 = s_mu_slot<T, TC>(r, dd, s, q, s_edges, n_s, mu_edges, n_mu,
                                    los);
    if (k1 >= 0) atomic_add<TG>(hist + k1, static_cast<TG>(0.5 * scale));
    return;
  }
  const int k = s_mu_slot<T, TC>(r, d, q, s, s_edges, n_s, mu_edges, n_mu,
                                 los);
  if (k >= 0) atomic_add<TG>(hist + k, static_cast<TG>(scale));
}

// Hard `(s, mu)` with a pole axis: the layout is
//   slot(i_s, i_mu, i_l) = ((i_s * n_mu + i_mu) * n_ells) + i_l
// and each pair contributes (2l+1) P_l(mu).  Like the plain `(s, mu)` path
// the bins are piecewise constant, so only the weight cotangents are non-zero.
template <typename T, typename TC, typename TG>
JZ_HD inline void accumulate_pair_forward_s_mu_multi(
    double r, const double d[3], const double q[3], const double s[3],
    const TC* s_edges, int n_s, const TC* mu_edges, int n_mu, int32_t los,
    const int32_t* ells, int n_ells, int ell_max, double pair_weight,
    double pair_scale, TG* hist, bool symmetrise) {
  const int i1 = hard_bin(r, s_edges, n_s);
  if (i1 < 0) return;
  const int n_dir = symmetrise ? 2 : 1;
  const double avg = symmetrise ? 0.5 : 1.0;
  const double scale = pair_weight * pair_scale;
  for (int dir = 0; dir < n_dir; ++dir) {
    const double dd[3] = {dir ? -d[0] : d[0], dir ? -d[1] : d[1],
                          dir ? -d[2] : d[2]};
    const double* qq = dir ? s : q;
    const double* ss = dir ? q : s;
    const double mu = clamp_unit(pair_mu(dd, qq, ss, los, r, nullptr));
    const int i2 = hard_bin(mu, mu_edges, n_mu);
    if (i2 < 0) continue;
    double P[kMaxEll + 1];
    legendre_all<kMaxEll + 1>(mu, ell_max, P);
    const int base = (i1 * n_mu + i2) * n_ells;
    for (int ill = 0; ill < n_ells; ++ill) {
      const int l = ells[ill];
      atomic_add<TG>(hist + base + ill,
                     static_cast<TG>(avg * scale * (2.0 * l + 1.0) * P[l]));
    }
  }
}

template <typename T, typename TC, typename TG>
JZ_HD inline void accumulate_pair_backward_s_mu_multi(
    double r, const double d[3], const double q[3], const double s[3],
    const TC* s_edges, int n_s, const TC* mu_edges, int n_mu, int32_t los,
    const int32_t* ells, int n_ells, int ell_max, double wq, double ws,
    double pair_scale, const TG* g, T* gwq, T* gws, bool symmetrise) {
  const int i1 = hard_bin(r, s_edges, n_s);
  if (i1 < 0) return;
  const int n_dir = symmetrise ? 2 : 1;
  const double avg = symmetrise ? 0.5 : 1.0;
  double gk = 0.0;
  for (int dir = 0; dir < n_dir; ++dir) {
    const double dd[3] = {dir ? -d[0] : d[0], dir ? -d[1] : d[1],
                          dir ? -d[2] : d[2]};
    const double* qq = dir ? s : q;
    const double* ss = dir ? q : s;
    const double mu = clamp_unit(pair_mu(dd, qq, ss, los, r, nullptr));
    const int i2 = hard_bin(mu, mu_edges, n_mu);
    if (i2 < 0) continue;
    double P[kMaxEll + 1];
    legendre_all<kMaxEll + 1>(mu, ell_max, P);
    const int base = (i1 * n_mu + i2) * n_ells;
    double A = 0.0;
    for (int ill = 0; ill < n_ells; ++ill) {
      const int l = ells[ill];
      A += (2.0 * l + 1.0) * static_cast<double>(g[base + ill]) * P[l];
    }
    gk += avg * A;
  }
  atomic_add<T>(gwq, static_cast<T>(pair_scale * ws * gk));
  atomic_add<T>(gws, static_cast<T>(pair_scale * wq * gk));
}

template <typename T, typename TC, typename TG>
JZ_HD inline void accumulate_pair_backward_s_mu(
    double r, const double d[3], const double q[3], const double s[3],
    const TC* s_edges, int n_s, const TC* mu_edges, int n_mu, int32_t los,
    double wq, double ws, double pair_scale, const TG* g, T* gwq, T* gws,
    bool symmetrise) {
  double gk = 0.0;
  if (symmetrise) {
    const int k0 = s_mu_slot<T, TC>(r, d, q, s, s_edges, n_s, mu_edges, n_mu,
                                    los);
    const double dd[3] = {-d[0], -d[1], -d[2]};
    const int k1 = s_mu_slot<T, TC>(r, dd, s, q, s_edges, n_s, mu_edges, n_mu,
                                    los);
    if (k0 >= 0) gk += 0.5 * static_cast<double>(g[k0]);
    if (k1 >= 0) gk += 0.5 * static_cast<double>(g[k1]);
  } else {
    const int k = s_mu_slot<T, TC>(r, d, q, s, s_edges, n_s, mu_edges, n_mu,
                                   los);
    if (k < 0) return;
    gk = static_cast<double>(g[k]);
  }
  atomic_add<T>(gwq, static_cast<T>(pair_scale * ws * gk));
  atomic_add<T>(gws, static_cast<T>(pair_scale * wq * gk));
}

// --- Hard (s, k) with a pole axis ------------------------------------------
//
// ``k`` is an explicit list of wavenumbers, not edges; the output layout is
//   slot(i_s, i_k, i_l) = ((i_s * n_k + i_k) * n_ells) + i_l
// with the cucount factor
//   (-1)^(l/2) (2l+1) P_l(mu) j_l(k r)
// (only even orders 0, 2, 4 are evaluated by cucount's get_bessel; the
// frontend rejects any other order before reaching the kernel).  As with
// (s, mu), an unordered pair is averaged over both orientations.
template <typename T, typename TC, typename TG>
JZ_HD inline void accumulate_pair_forward_k_multi(
    double r, const double d[3], const double q[3], const double s[3],
    const TC* s_edges, int n_s, const TC* k_vals, int n_k, int32_t los,
    const int32_t* ells, int n_ells, int ell_max, double pair_weight,
    double pair_scale, TG* hist, bool symmetrise) {
  const int i1 = hard_bin(r, s_edges, n_s);
  if (i1 < 0) return;
  const int n_dir = symmetrise ? 2 : 1;
  const double avg = symmetrise ? 0.5 : 1.0;
  const double scale = pair_weight * pair_scale;
  for (int dir = 0; dir < n_dir; ++dir) {
    const double dd[3] = {dir ? -d[0] : d[0], dir ? -d[1] : d[1],
                          dir ? -d[2] : d[2]};
    const double* qq = dir ? s : q;
    const double* ss = dir ? q : s;
    const double mu = clamp_unit(pair_mu(dd, qq, ss, los, r, nullptr));
    double P[kMaxEll + 1];
    legendre_all<kMaxEll + 1>(mu, ell_max, P);
    for (int ik = 0; ik < n_k; ++ik) {
      const double kv = static_cast<double>(k_vals[ik]);
      const double x = kv * r;
      const int base = (i1 * n_k + ik) * n_ells;
      for (int ill = 0; ill < n_ells; ++ill) {
        const int l = ells[ill];
        const double sign = (((l / 2) & 1) ? -1.0 : 1.0);
        const double jb = spherical_bessel(l, x);
        const double factor =
            sign * (2.0 * l + 1.0) * P[l] * jb;
        atomic_add<TG>(hist + base + ill,
                       static_cast<TG>(avg * scale * factor));
      }
    }
  }
}

template <typename T, typename TC, typename TG>
JZ_HD inline void accumulate_pair_backward_k_multi(
    double r, const double d[3], const double q[3], const double s[3],
    const TC* s_edges, int n_s, const TC* k_vals, int n_k, int32_t los,
    const int32_t* ells, int n_ells, int ell_max, double wq, double ws,
    double pair_scale, const TG* g, T* gwq, T* gws, T* gpos_q, T* gpos_s,
    bool symmetrise) {
  const int i1 = hard_bin(r, s_edges, n_s);
  if (i1 < 0) return;
  const int n_dir = symmetrise ? 2 : 1;
  const double h = symmetrise ? 0.5 : 1.0;
  for (int dir = 0; dir < n_dir; ++dir) {
    const double dd[3] = {dir ? -d[0] : d[0], dir ? -d[1] : d[1],
                          dir ? -d[2] : d[2]};
    const double* qq = dir ? s : q;
    const double* ss = dir ? q : s;
    const double wq_c = dir ? ws : wq;
    const double ws_c = dir ? wq : ws;
    LosGrad grad;
    const double mu = pair_mu(dd, qq, ss, los, r, &grad);
    double P[kMaxEll + 1], dP[kMaxEll + 1];
    legendre_all<kMaxEll + 1>(mu, ell_max, P);
    legendre_deriv_all<kMaxEll + 1>(mu, ell_max, P, dP);
    double A = 0.0, Dmu = 0.0, Dr = 0.0;
    for (int ik = 0; ik < n_k; ++ik) {
      const double kv = static_cast<double>(k_vals[ik]);
      const double x = kv * r;
      const int base = (i1 * n_k + ik) * n_ells;
      for (int ill = 0; ill < n_ells; ++ill) {
        const int l = ells[ill];
        const double sign = (((l / 2) & 1) ? -1.0 : 1.0);
        const double weight = h * sign * (2.0 * l + 1.0);
        const double gl = static_cast<double>(g[base + ill]);
        const double jb = spherical_bessel(l, x);
        const double djb = spherical_bessel_deriv(l, x);
        A += gl * weight * P[l] * jb;
        Dmu += gl * weight * dP[l] * jb;
        Dr += gl * weight * P[l] * kv * djb;
      }
    }
    atomic_add<T>(dir ? gws : gwq, static_cast<T>(pair_scale * ws_c * A));
    atomic_add<T>(dir ? gwq : gws, static_cast<T>(pair_scale * wq_c * A));
    if (r > 0.0 && (Dmu != 0.0 || Dr != 0.0)) {
      const double inv_r = 1.0 / r;
      const double inv_r2 = inv_r * inv_r;
      const double a = pair_scale * wq_c * ws_c;
      T* gq_c = dir ? gpos_s : gpos_q;
      T* gs_c = dir ? gpos_q : gpos_s;
      for (int c = 0; c < 3; ++c) {
        const double dmq = grad.gq[c] * inv_r - mu * dd[c] * inv_r2;
        const double dms = grad.gs[c] * inv_r + mu * dd[c] * inv_r2;
        const double drq = dd[c] * inv_r;
        const double drs = -dd[c] * inv_r;
        atomic_add<T>(gq_c + c, static_cast<T>(a * (Dmu * dmq + Dr * drq)));
        atomic_add<T>(gs_c + c, static_cast<T>(a * (Dmu * dms + Dr * drs)));
      }
    }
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
    atomic_add<T>(gpos_q + k, inc);
    atomic_add<T>(gpos_s + k, -inc);
  }
  atomic_add<T>(gwq, static_cast<T>(pair_scale * ws * A));
  atomic_add<T>(gws, static_cast<T>(pair_scale * wq * A));
}

// --- Soft multipoles (cucount `soft_add_pole`) ------------------------------
//
// The mu axis is a *bounded* domain, so its kernel is always renormalised:
//
//   M_l(mu) = sum_j Wmu_j(mu) (2l+1) P_l(c_j) / sum_j Wmu_j(mu),
//
// with a uniform 40-cell grid over [-1, 1], sigma_j = 0.5 * dmu and taps
// dropped below 1e-13 (cucount's defaults).  Renormalisation makes M_0 == 1
// exactly, so the monopole slot is the isotropic soft count bit for bit.
constexpr int kSoftMuCells = 40;
constexpr double kSoftMuCutoff = 1e-13;

// Fill M[ill] (and, when ``dM`` is non-null, dM_ill/dmu) for one pair.  The
// taps sit on the fixed grid, so P_l(c_j) does not move with mu and the
// derivative only differentiates the Gaussian weight:
//     dW_j/dmu = W_j (c_j - mu) / sigma^2.
// ``ell == 0`` is written as exactly 1 with zero derivative, which keeps the
// monopole bit-identical to the pre-multipole kernel.
template <int N>
JZ_HD inline void soft_mu_profile(double mu, const int32_t* ells, int n_ells,
                                  int ell_max, double* M, double* dM) {
  const int nmu = kSoftMuCells;
  const double dmu = 2.0 / static_cast<double>(nmu);
  const double c0 = -1.0 + 0.5 * dmu;
  const double inv2sig2 = 2.0 / (dmu * dmu);
  mu = clamp_unit(mu);
  int m = static_cast<int>(floor((mu - c0) / dmu + 0.5));
  if (m < 0) {
    m = 0;
  } else if (m >= nmu) {
    m = nmu - 1;
  }
  double num[N], dnum[N];
  for (int ill = 0; ill < n_ells && ill < N; ++ill) {
    num[ill] = 0.0;
    if (dM != nullptr) dnum[ill] = 0.0;
  }
  double sum = 0.0, dsum = 0.0;
  for (int t = 0; t < nmu; ++t) {
    bool any = false;
    for (int side = 0; side < 2; ++side) {
      if (t == 0 && side == 1) continue;
      const int j = side ? m + t : m - t;
      if (j < 0 || j >= nmu) continue;
      const double c = c0 + j * dmu;
      const double diff = mu - c;
      const double w = exp(-diff * diff * inv2sig2);
      if (w <= kSoftMuCutoff) continue;
      any = true;
      sum += w;
      double P[N];
      legendre_all<N>(clamp_unit(c), ell_max, P);
      const double dw = (dM != nullptr) ? w * (c - mu) * 2.0 * inv2sig2 : 0.0;
      for (int ill = 0; ill < n_ells && ill < N; ++ill) {
        const int l = ells[ill];
        const double pf = 2.0 * l + 1.0;
        num[ill] += w * pf * P[l];
        if (dM != nullptr) dnum[ill] += dw * pf * P[l];
      }
      if (dM != nullptr) dsum += dw;
    }
    if (!any && t > 0) break;
  }
  const double inv = sum > 0.0 ? 1.0 / sum : 0.0;
  for (int ill = 0; ill < n_ells && ill < N; ++ill) {
    const bool mono = (ells[ill] == 0);
    M[ill] = mono ? 1.0 : (sum > 0.0 ? num[ill] * inv : 0.0);
    if (dM != nullptr) {
      dM[ill] = mono ? 0.0 : (sum > 0.0 ? (dnum[ill] - M[ill] * dsum) * inv : 0.0);
    }
  }
}

// Walk the separation window for one pair, exactly like
// `accumulate_pair_forward` (Gaussian: expand from the peak and stop at the
// cutoff; softmax: every bin), calling v(b, W_b, q'_b) per contributing tap.
template <typename TC, typename V>
JZ_HD inline void soft_window_each(double r, const TC* centers, int n_bins,
                                   double temperature, double soft_alpha,
                                   int32_t mode, V& v) {
  if (mode == kModeGaussian && r < static_cast<double>(centers[0])) return;
  const PairNorm n =
      pair_norm(r, centers, n_bins, temperature, soft_alpha, mode);
  if (mode == kModeGaussian) {
    const int k = hard_bin(r, centers, n_bins);
    if (k < 0) return;
    for (int b = k; b >= 0; --b) {
      double center, inv2sig2, log_norm;
      bin_geometry(mode, centers, b, temperature, soft_alpha, &center,
                   &inv2sig2, &log_norm);
      const double w = bin_weight(r, center, inv2sig2, log_norm, n);
      if (w < kGaussianCutoff) break;
      v(b, w, gaussian_logit_deriv(r, center, inv2sig2));
    }
    for (int b = k + 1; b < n_bins; ++b) {
      double center, inv2sig2, log_norm;
      bin_geometry(mode, centers, b, temperature, soft_alpha, &center,
                   &inv2sig2, &log_norm);
      const double w = bin_weight(r, center, inv2sig2, log_norm, n);
      if (w < kGaussianCutoff) break;
      v(b, w, gaussian_logit_deriv(r, center, inv2sig2));
    }
    return;
  }
  for (int b = 0; b < n_bins; ++b) {
    double center, inv2sig2, log_norm;
    bin_geometry(mode, centers, b, temperature, soft_alpha, &center,
                 &inv2sig2, &log_norm);
    v(b, bin_weight(r, center, inv2sig2, log_norm, n),
      gaussian_logit_deriv(r, center, inv2sig2));
  }
}

template <typename TG>
struct SoftForwardMulti {
  const int32_t* ells;
  int n_ells;
  const double* M;
  double scale;
  TG* hist;
  JZ_HD void operator()(int b, double w, double) const {
    const int base = b * n_ells;
    for (int ill = 0; ill < n_ells; ++ill) {
      atomic_add<TG>(hist + base + ill, static_cast<TG>(scale * M[ill] * w));
    }
  }
};

// Forward soft multipoles: deposit scale * M_l(mu) * W_b(s) for each ell.
// ``symmetrise`` averages the two orientations of the pair, mirroring the hard
// multipole convention so that doubling a self-correlation equals cucount's
// ordered sum for every LOS.
template <typename T, typename TG, typename TC>
JZ_HD inline void accumulate_pair_forward_soft_multi(
    double r, const double d[3], const double q[3], const double s[3],
    const TC* centers, int n_bins, double temperature, double soft_alpha,
    int32_t mode, int32_t los, const int32_t* ells, int n_ells, int ell_max,
    double pair_weight, double pair_scale, TG* hist, bool symmetrise = false) {
  const int n_dir = symmetrise ? 2 : 1;
  const double h = symmetrise ? 0.5 : 1.0;
  double M[kMaxEll + 1];
  for (int ill = 0; ill < n_ells; ++ill) M[ill] = 0.0;
  for (int dir = 0; dir < n_dir; ++dir) {
    const double dd[3] = {dir ? -d[0] : d[0], dir ? -d[1] : d[1],
                          dir ? -d[2] : d[2]};
    const double mu = clamp_unit(
        pair_mu(dd, dir ? s : q, dir ? q : s, los, r, nullptr));
    double Md[kMaxEll + 1];
    soft_mu_profile<kMaxEll + 1>(mu, ells, n_ells, ell_max, Md, nullptr);
    for (int ill = 0; ill < n_ells; ++ill) M[ill] += h * Md[ill];
  }
  SoftForwardMulti<TG> v{ells, n_ells, M, pair_weight * pair_scale, hist};
  soft_window_each(r, centers, n_bins, temperature, soft_alpha, mode, v);
}

template <typename TG>
struct SoftBackwardMulti {
  const int32_t* ells;
  int n_ells;
  const TG* g;
  const double* dM0;
  const double* dM1;
  int n_dir;
  double A[kMaxEll + 1];
  double C[kMaxEll + 1];
  double B;
  double D0;
  double D1;
  JZ_HD void operator()(int b, double w, double qp) {
    B += w * qp;
    const int base = b * n_ells;
    for (int ill = 0; ill < n_ells; ++ill) {
      const double gb = static_cast<double>(g[base + ill]);
      A[ill] += gb * w;
      C[ill] += gb * w * qp;
      D0 += gb * w * dM0[ill];
      if (n_dir > 1) D1 += gb * w * dM1[ill];
    }
  }
};

// Backward soft multipoles.  The s window is gathered once for the (symmetric)
// radial and weight terms; the mu cotangents are gathered per orientation
// because dmu/dx differs between them.
template <typename T, typename TG, typename TC>
JZ_HD inline void accumulate_pair_backward_soft_multi(
    double r, const double d[3], const double q[3], const double s[3],
    const TC* centers, int n_bins, double temperature, double soft_alpha,
    int32_t mode, int32_t los, const int32_t* ells, int n_ells, int ell_max,
    double wq, double ws, double pair_scale, const TG* g, T* gpos_q,
    T* gpos_s, T* gwq, T* gws, bool symmetrise = false) {
  const int n_dir = symmetrise ? 2 : 1;
  const double h = symmetrise ? 0.5 : 1.0;
  double M[kMaxEll + 1], dM0[kMaxEll + 1], dM1[kMaxEll + 1];
  for (int ill = 0; ill < n_ells; ++ill) {
    M[ill] = 0.0;
    dM0[ill] = 0.0;
    dM1[ill] = 0.0;
  }
  for (int dir = 0; dir < n_dir; ++dir) {
    const double dd[3] = {dir ? -d[0] : d[0], dir ? -d[1] : d[1],
                          dir ? -d[2] : d[2]};
    const double mu = clamp_unit(
        pair_mu(dd, dir ? s : q, dir ? q : s, los, r, nullptr));
    double Md[kMaxEll + 1], dMd[kMaxEll + 1];
    soft_mu_profile<kMaxEll + 1>(mu, ells, n_ells, ell_max, Md, dMd);
    for (int ill = 0; ill < n_ells; ++ill) {
      M[ill] += h * Md[ill];
      if (dir) {
        dM1[ill] = dMd[ill];
      } else {
        dM0[ill] = dMd[ill];
      }
    }
  }
  SoftBackwardMulti<TG> v;
  v.ells = ells;
  v.n_ells = n_ells;
  v.g = g;
  v.dM0 = dM0;
  v.dM1 = dM1;
  v.n_dir = n_dir;
  v.B = 0.0;
  v.D0 = 0.0;
  v.D1 = 0.0;
  for (int ill = 0; ill < n_ells; ++ill) {
    v.A[ill] = 0.0;
    v.C[ill] = 0.0;
  }
  soft_window_each(r, centers, n_bins, temperature, soft_alpha, mode, v);

  const bool softmax = (mode == kModeSoftmax);
  double A_all = 0.0, dL_dr = 0.0;
  for (int ill = 0; ill < n_ells; ++ill) {
    A_all += v.A[ill] * M[ill];
    dL_dr += M[ill] * (v.C[ill] - (softmax ? v.A[ill] * v.B : 0.0));
  }
  atomic_add<T>(gwq, static_cast<T>(pair_scale * ws * A_all));
  atomic_add<T>(gws, static_cast<T>(pair_scale * wq * A_all));
  if (dL_dr != 0.0) {
    const double sr = pair_scale * wq * ws * dL_dr / r;
    for (int c = 0; c < 3; ++c) {
      atomic_add<T>(gpos_q + c, static_cast<T>(sr * d[c]));
      atomic_add<T>(gpos_s + c, static_cast<T>(-sr * d[c]));
    }
  }
  const double D[2] = {v.D0, v.D1};
  const double inv_r = 1.0 / r;
  const double inv_r2 = inv_r * inv_r;
  for (int dir = 0; dir < n_dir; ++dir) {
    if (D[dir] == 0.0) continue;
    const double dd[3] = {dir ? -d[0] : d[0], dir ? -d[1] : d[1],
                          dir ? -d[2] : d[2]};
    LosGrad grad;
    const double mu = pair_mu(dd, dir ? s : q, dir ? q : s, los, r, &grad);
    const double a = pair_scale * wq * ws * h * D[dir];
    T* gq_c = dir ? gpos_s : gpos_q;
    T* gs_c = dir ? gpos_q : gpos_s;
    for (int c = 0; c < 3; ++c) {
      const double dmq = grad.gq[c] * inv_r - mu * dd[c] * inv_r2;
      const double dms = grad.gs[c] * inv_r + mu * dd[c] * inv_r2;
      atomic_add<T>(gq_c + c, static_cast<T>(a * dmq));
      atomic_add<T>(gs_c + c, static_cast<T>(a * dms));
    }
  }
}

// --- Soft theta and soft (s_perp, pi) (M7) -----------------------------------
//
// Both reuse the one-dimensional machinery above: `soft_window_each` is
// already parameterised by (value, edges, n_bins), so a *different* axis only
// needs its own grid buffer (`edges2`) and the matching coordinate.
//
// estimator, per axis (documented in PLAN_MULTIPOLES.md M7):
//   gaussian: W_b(x) = A_b exp(-(x - c_b)^2 / (2 sigma_b^2)), sigma_b and A_b
//             from that axis's bin widths -- a separable quadrature, so the
//             joint weight W_b1(rp) W_b2(pi) carries unit mass;
//   softmax:  W_b(x) = softmax_b(-(x - c_b)^2 / (2 T^2)), normalised over that
//             axis alone, matching pyfcfc's `soft_hist` x `soft_pi` product.
//
// A *hard* axis contributes its indicator, so `(soft rp, hard pi)` is the same
// estimator as pyfcfc with `soft_hist=True, soft_pi=False`.

// Upper bound on the number of taps (or bins) one axis may spread over.  The
// Python frontend refuses wider grids for the soft paths rather than letting
// the kernel silently truncate a window.
constexpr int kSoftMaxAxisBins = 128;

// Taps of one axis of one pair: bin index, weight and dlogit/dx.
struct AxisTaps {
  int* idx;
  double* w;
  double* qp;
  int n;
  int cap;
  JZ_HD void operator()(int b, double wb, double qpb) {
    if (n >= cap) return;
    idx[n] = b;
    w[n] = wb;
    qp[n] = qpb;
    ++n;
  }
};

// Fill `idx`/`w`/`qp` with the taps of `x` on `edges` (edges for gaussian, as
// everywhere else; centres for softmax) when `soft`, else with the single hard
// bin.  Returns 0 when the pair does not touch the axis at all.
template <typename TC>
JZ_HD inline int soft_axis_taps(double x, const TC* edges, int n_bins,
                                double temperature, double soft_alpha,
                                int32_t mode, bool soft, int* idx, double* w,
                                double* qp) {
  if (!soft) {
    const int b = hard_bin(x, edges, n_bins);
    if (b < 0) return 0;
    idx[0] = b;
    w[0] = 1.0;
    qp[0] = 0.0;  // hard indicator: the assignment is piecewise constant
    return 1;
  }
  AxisTaps t{idx, w, qp, 0, kSoftMaxAxisBins};
  soft_window_each(x, edges, n_bins, temperature, soft_alpha, mode, t);
  return t.n;
}

// theta of a chord separation r: theta = 2 asin(r / 2), in radians.
JZ_HD inline double chord_to_theta(double r) {
  return 2.0 * asin(clamp_unit(0.5 * r));
}

// dtheta/dr for the same map (1 / cos(theta / 2)); zero at the antipode.
JZ_HD inline double dtheta_dr(double r) {
  const double c = sqrt(fmax(1.0 - 0.25 * r * r, 0.0));
  return c > 0.0 ? 1.0 / c : 0.0;
}

// Soft theta forward: one window on the angular axis, whose edges (gaussian)
// or centres (softmax) live in `theta_edges` in radians.
template <typename T, typename TG, typename TC>
JZ_HD inline void accumulate_pair_forward_soft_theta(
    double r, const TC* theta_edges, int n_bins, double temperature,
    double soft_alpha, int32_t mode, double pair_weight, double pair_scale,
    TG* hist) {
  const double theta = chord_to_theta(r);
  const double scale = pair_weight * pair_scale;
  int idx[kSoftMaxAxisBins];
  double w[kSoftMaxAxisBins], qp[kSoftMaxAxisBins];
  AxisTaps taps{idx, w, qp, 0, kSoftMaxAxisBins};
  soft_window_each(theta, theta_edges, n_bins, temperature, soft_alpha, mode,
                   taps);
  for (int i = 0; i < taps.n; ++i) {
    atomic_add<TG>(hist + idx[i], static_cast<TG>(scale * w[i]));
  }
}

// Soft theta backward: dL/dtheta = C - B A (softmax) or C (gaussian), chained
// through dtheta/dr and then the same r cotangent as the isotropic kernel.
template <typename T, typename TG, typename TC>
JZ_HD inline void accumulate_pair_backward_soft_theta(
    double r, const double d[3], const TC* theta_edges, int n_bins,
    double temperature, double soft_alpha, int32_t mode, double wq, double ws,
    double pair_scale, const TG* g, T* gpos_q, T* gpos_s, T* gwq, T* gws) {
  const double theta = chord_to_theta(r);
  int idx[kSoftMaxAxisBins];
  double w[kSoftMaxAxisBins], qp[kSoftMaxAxisBins];
  AxisTaps taps{idx, w, qp, 0, kSoftMaxAxisBins};
  soft_window_each(theta, theta_edges, n_bins, temperature, soft_alpha, mode,
                   taps);
  double A = 0.0, B = 0.0, C = 0.0;
  for (int i = 0; i < taps.n; ++i) {
    const double gb = static_cast<double>(g[idx[i]]);
    A += gb * w[i];
    B += w[i] * qp[i];
    C += gb * w[i] * qp[i];
  }
  const double dL_dtheta =
      (mode == kModeSoftmax) ? (C - A * B) : C;
  const double s = (pair_scale * wq * ws) * dL_dtheta * dtheta_dr(r) / r;
  for (int c = 0; c < 3; ++c) {
    atomic_add<T>(gpos_q + c, static_cast<T>(s * d[c]));
    atomic_add<T>(gpos_s + c, static_cast<T>(-s * d[c]));
  }
  atomic_add<T>(gwq, static_cast<T>(pair_scale * ws * A));
  atomic_add<T>(gws, static_cast<T>(pair_scale * wq * A));
}

// Soft (s_perp, pi) forward.  `symmetrise` averages the two orientations of an
// unordered pair (pi changes sign, and with a local line of sight so does the
// axis), which is what makes doubling a self-correlation equal cucount's
// ordered sum.
template <typename T, typename TG, typename TC>
JZ_HD inline void accumulate_pair_forward_soft_rp_pi(
    double r, const double d[3], const double q[3], const double s[3],
    const TC* rp_edges, int n_rp, const TC* pi_edges, int n_pi, int32_t los,
    double temperature, double soft_alpha, int32_t mode, int32_t soft_axes,
    double pair_weight, double pair_scale, TG* hist, bool symmetrise) {
  const double scale = pair_weight * pair_scale;
  const bool soft_rp = (soft_axes & 1) != 0;
  const bool soft_pi = (soft_axes & 2) != 0;
  const int n_dir = symmetrise ? 2 : 1;
  const double h = symmetrise ? 0.5 : 1.0;
  for (int dir = 0; dir < n_dir; ++dir) {
    const double dd[3] = {dir ? -d[0] : d[0], dir ? -d[1] : d[1],
                          dir ? -d[2] : d[2]};
    double rp, pi;
    pair_rp_pi(r, dd, dir ? s : q, dir ? q : s, los, &rp, &pi);
    int i1[kSoftMaxAxisBins], i2[kSoftMaxAxisBins];
    double w1[kSoftMaxAxisBins], q1[kSoftMaxAxisBins];
    double w2[kSoftMaxAxisBins], q2[kSoftMaxAxisBins];
    const int n1 = soft_axis_taps(rp, rp_edges, n_rp, temperature, soft_alpha,
                                  mode, soft_rp, i1, w1, q1);
    if (n1 == 0) continue;
    const int n2 = soft_axis_taps(pi, pi_edges, n_pi, temperature, soft_alpha,
                                  mode, soft_pi, i2, w2, q2);
    if (n2 == 0) continue;
    for (int a = 0; a < n1; ++a) {
      const int base = i1[a] * n_pi;
      for (int b = 0; b < n2; ++b) {
        atomic_add<TG>(hist + base + i2[b],
                       static_cast<TG>(h * scale * w1[a] * w2[b]));
      }
    }
  }
}

// Soft (s_perp, pi) backward.  Both axes are gathered once per orientation;
// the coordinate cotangents chain through rp(pi) -> positions, including the
// line-of-sight derivative of pi for the local (first/end/midpoint) frames.
template <typename T, typename TG, typename TC>
JZ_HD inline void accumulate_pair_backward_soft_rp_pi(
    double r, const double d[3], const double q[3], const double s[3],
    const TC* rp_edges, int n_rp, const TC* pi_edges, int n_pi, int32_t los,
    double temperature, double soft_alpha, int32_t mode, int32_t soft_axes,
    double wq, double ws, double pair_scale, const TG* g, T* gpos_q, T* gpos_s,
    T* gwq, T* gws, bool symmetrise) {
  const bool soft_rp = (soft_axes & 1) != 0;
  const bool soft_pi = (soft_axes & 2) != 0;
  const bool softmax = (mode == kModeSoftmax);
  const int n_dir = symmetrise ? 2 : 1;
  const double h = symmetrise ? 0.5 : 1.0;
  double A = 0.0;
  // Position cotangents are accumulated per orientation, because the sign of
  // pi (and the LOS gradient itself) differs between them.
  double dL_dq[3] = {0.0, 0.0, 0.0};
  double dL_ds[3] = {0.0, 0.0, 0.0};
  for (int dir = 0; dir < n_dir; ++dir) {
    const double dd[3] = {dir ? -d[0] : d[0], dir ? -d[1] : d[1],
                          dir ? -d[2] : d[2]};
    const double* qq = dir ? s : q;
    const double* ss = dir ? q : s;
    LosGrad grad;
    double u[3];
    los_unit(dd, qq, ss, los, u, &grad);
    const double par = dd[0] * u[0] + dd[1] * u[1] + dd[2] * u[2];
    const double pi = -par;
    const double rp2 = r * r - par * par;
    const double rp = rp2 > 0.0 ? sqrt(rp2) : 0.0;
    int i1[kSoftMaxAxisBins], i2[kSoftMaxAxisBins];
    double w1[kSoftMaxAxisBins], q1[kSoftMaxAxisBins];
    double w2[kSoftMaxAxisBins], q2[kSoftMaxAxisBins];
    const int n1 = soft_axis_taps(rp, rp_edges, n_rp, temperature, soft_alpha,
                                  mode, soft_rp, i1, w1, q1);
    if (n1 == 0) continue;
    const int n2 = soft_axis_taps(pi, pi_edges, n_pi, temperature, soft_alpha,
                                  mode, soft_pi, i2, w2, q2);
    if (n2 == 0) continue;
    double Ad = 0.0, B1 = 0.0, B2 = 0.0, C1 = 0.0, C2 = 0.0;
    for (int a = 0; a < n1; ++a) {
      const int base = i1[a] * n_pi;
      for (int b = 0; b < n2; ++b) {
        const double gb = static_cast<double>(g[base + i2[b]]);
        const double ww = w1[a] * w2[b];
        Ad += gb * ww;
        C1 += gb * ww * q1[a];
        C2 += gb * ww * q2[b];
        B1 += ww * q1[a];
        B2 += ww * q2[b];
      }
    }
    A += h * Ad;
    const double dL_drp = softmax ? (C1 - B1 * Ad) : C1;
    const double dL_dpi = softmax ? (C2 - B2 * Ad) : C2;
    // pi = -(d . u): dpi/dq = -grad.gq, dpi/ds = -grad.gs.
    // rp^2 = r^2 - pi^2, so drp = (r dr - pi dpi) / rp with dr/dq = dd / r.
    const double inv_rp = rp > 0.0 ? 1.0 / rp : 0.0;
    for (int c = 0; c < 3; ++c) {
      const double dpi_q = -grad.gq[c];
      const double dpi_s = -grad.gs[c];
      const double drp_q = (dd[c] - pi * dpi_q) * inv_rp;
      const double drp_s = (-dd[c] - pi * dpi_s) * inv_rp;
      dL_dq[c] += h * (dL_drp * drp_q + dL_dpi * dpi_q);
      dL_ds[c] += h * (dL_drp * drp_s + dL_dpi * dpi_s);
    }
  }
  if (A != 0.0) {
    atomic_add<T>(gwq, static_cast<T>(pair_scale * ws * A));
    atomic_add<T>(gws, static_cast<T>(pair_scale * wq * A));
  }
  for (int c = 0; c < 3; ++c) {
    const double aq = pair_scale * wq * ws * dL_dq[c];
    const double as = pair_scale * wq * ws * dL_ds[c];
    if (aq != 0.0) atomic_add<T>(gpos_q + c, static_cast<T>(aq));
    if (as != 0.0) atomic_add<T>(gpos_s + c, static_cast<T>(as));
  }
}

// Periodic lower bound between two 1-D intervals (PLAN.md 10.3).  One axis
// at a time, so a rectangular box wraps each axis with its own period.
JZ_HD inline double interval_gap_axis(double a0, double a1, double b0,
                                      double b1, double boxsize) {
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

JZ_HD inline double interval_gap(double a0, double a1, double b0, double b1,
                                 double boxsize) {
  return interval_gap_axis(a0, a1, b0, b1, boxsize);
}

JZ_HD inline double box_lower_bound_axes(const double* qlo, const double* qhi,
                                         const double* slo, const double* shi,
                                         const double* boxsize) {
  double r2 = 0.0;
  for (int k = 0; k < 3; ++k) {
    const double g = interval_gap_axis(qlo[k], qhi[k], slo[k], shi[k],
                                       boxsize[k]);
    r2 += g * g;
  }
  return sqrt(r2);
}

JZ_HD inline double box_lower_bound(const double* qlo, const double* qhi,
                                    const double* slo, const double* shi,
                                    double boxsize) {
  const double b[3] = {boxsize, boxsize, boxsize};
  return box_lower_bound_axes(qlo, qhi, slo, shi, b);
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
                                double prune_tol, const double* boxsize,
                                int32_t self_query) {
  PairPlan p{kPairPrune, 0, 0};
  const double lb =
      box_lower_bound_axes(q.lo + 3 * nq, q.hi + 3 * nq, s.lo + 3 * ns,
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

// Scalar cubic convenience overload (existing callers).
JZ_HD inline PairPlan plan_pair(const NodeArrays& q, const NodeArrays& s,
                                int32_t nq, int32_t ns, double r_max,
                                double prune_tol, double boxsize,
                                int32_t self_query) {
  const double b[3] = {boxsize, boxsize, boxsize};
  return plan_pair(q, s, nq, ns, r_max, prune_tol, b, self_query);
}

// --- Split/jackknife routing ------------------------------------------------
//
// Each directed pair orientation is dispatched to one or two raw blocks.  With
// no split labels (p.n_splits == 0) callers keep their existing fast paths; the
// helpers below are only used when split labels are present.

template <typename T, typename TG, typename TC>
JZ_HD inline void accumulate_pair_forward_dispatch(
    double r, const double d[3], const double q[3], const double s[3],
    const TC* centers, const TC* edges2, const int32_t* ells,
    const Params& p, double pair_weight, TG* hist, bool symmetrise) {
  if (p.mode == kModeHard) {
    if (p.rp_pi) {
      accumulate_pair_forward_rp_pi<T, TC, TG>(
          r, d, q, s, centers, p.n_bins, edges2, p.n_bins2, p.los,
          pair_weight, p.pair_scale, hist, symmetrise);
    } else if (p.s_mu) {
      if (p.ell_max > 0 || p.n_ells > 1) {
        accumulate_pair_forward_s_mu_multi<T, TC, TG>(
            r, d, q, s, centers, p.n_bins, edges2, p.n_bins2, p.los, ells,
            p.n_ells, p.ell_max, pair_weight, p.pair_scale, hist, symmetrise);
      } else {
        accumulate_pair_forward_s_mu<T, TC, TG>(
            r, d, q, s, centers, p.n_bins, edges2, p.n_bins2, p.los,
            pair_weight, p.pair_scale, hist, symmetrise);
      }
    } else if (p.k_axis) {
      accumulate_pair_forward_k_multi<T, TC, TG>(
          r, d, q, s, centers, p.n_bins, edges2, p.n_bins2, p.los, ells,
          p.n_ells, p.ell_max, pair_weight, p.pair_scale, hist, symmetrise);
    } else if (p.ell_max > 0 || p.n_ells > 1) {
      accumulate_pair_forward_multi<T, TG, TC>(
          r, d, q, s, centers, p.n_bins, p.los, ells, p.n_ells, p.ell_max,
          pair_weight, p.pair_scale, hist, symmetrise);
    } else {
      const int k = hard_bin(r, centers, p.n_bins);
      if (k >= 0) {
        atomic_add<TG>(hist + k,
                       static_cast<TG>(pair_weight * p.pair_scale));
      }
    }
    return;
  }
  if (p.rp_pi) {
    accumulate_pair_forward_soft_rp_pi<T, TG, TC>(
        r, d, q, s, centers, p.n_bins, edges2, p.n_bins2, p.los,
        p.temperature, p.soft_alpha, p.mode, p.soft_axes, pair_weight,
        p.pair_scale, hist, symmetrise);
    return;
  }
  if (p.soft_theta) {
    accumulate_pair_forward_soft_theta<T, TG, TC>(
        r, edges2, p.n_bins, p.temperature, p.soft_alpha, p.mode,
        pair_weight, p.pair_scale, hist);
    return;
  }
  if (p.ell_max > 0 || p.n_ells > 1) {
    accumulate_pair_forward_soft_multi<T, TG, TC>(
        r, d, q, s, centers, p.n_bins, p.temperature, p.soft_alpha, p.mode,
        p.los, ells, p.n_ells, p.ell_max, pair_weight, p.pair_scale, hist,
        symmetrise);
    return;
  }
  accumulate_pair_forward<T, TC>(
      r, centers, p.n_bins, p.temperature, p.soft_alpha, p.mode, pair_weight,
      p.pair_scale, hist);
}

template <typename T, typename TG, typename TC>
JZ_HD inline void accumulate_pair_backward_dispatch(
    double r, const double d[3], const double q[3], const double s[3],
    const TC* centers, const TC* edges2, const int32_t* ells,
    const Params& p, double wq, double ws, const TG* g, T* gpos_q,
    T* gpos_s, T* gwq, T* gws, bool symmetrise) {
  if (p.mode == kModeHard) {
    if (p.rp_pi) {
      accumulate_pair_backward_rp_pi<T, TC, TG>(
          r, d, q, s, centers, p.n_bins, edges2, p.n_bins2, p.los, wq, ws,
          p.pair_scale, g, gwq, gws, symmetrise);
    } else if (p.s_mu) {
      if (p.ell_max > 0 || p.n_ells > 1) {
        accumulate_pair_backward_s_mu_multi<T, TC, TG>(
            r, d, q, s, centers, p.n_bins, edges2, p.n_bins2, p.los, ells,
            p.n_ells, p.ell_max, wq, ws, p.pair_scale, g, gwq, gws,
            symmetrise);
      } else {
        accumulate_pair_backward_s_mu<T, TC, TG>(
            r, d, q, s, centers, p.n_bins, edges2, p.n_bins2, p.los, wq, ws,
            p.pair_scale, g, gwq, gws, symmetrise);
      }
    } else if (p.k_axis) {
      accumulate_pair_backward_k_multi<T, TC, TG>(
          r, d, q, s, centers, p.n_bins, edges2, p.n_bins2, p.los, ells,
          p.n_ells, p.ell_max, wq, ws, p.pair_scale, g, gwq, gws, gpos_q,
          gpos_s, symmetrise);
    } else if (p.ell_max > 0 || p.n_ells > 1) {
      accumulate_pair_backward_multi<T, TG, TC>(
          r, d, q, s, centers, p.n_bins, p.los, ells, p.n_ells, p.ell_max,
          wq, ws, p.pair_scale, g, gpos_q, gpos_s, gwq, gws, symmetrise);
    } else {
      accumulate_pair_backward<T, TC>(
          r, d, centers, p.n_bins, p.temperature, p.soft_alpha, p.mode, wq,
          ws, p.pair_scale, g, gpos_q, gpos_s, gwq, gws);
    }
    return;
  }
  if (p.rp_pi) {
    accumulate_pair_backward_soft_rp_pi<T, TG, TC>(
        r, d, q, s, centers, p.n_bins, edges2, p.n_bins2, p.los,
        p.temperature, p.soft_alpha, p.mode, p.soft_axes, wq, ws,
        p.pair_scale, g, gpos_q, gpos_s, gwq, gws, symmetrise);
    return;
  }
  if (p.soft_theta) {
    accumulate_pair_backward_soft_theta<T, TG, TC>(
        r, d, edges2, p.n_bins, p.temperature, p.soft_alpha, p.mode, wq, ws,
        p.pair_scale, g, gpos_q, gpos_s, gwq, gws);
    return;
  }
  if (p.ell_max > 0 || p.n_ells > 1) {
    accumulate_pair_backward_soft_multi<T, TG, TC>(
        r, d, q, s, centers, p.n_bins, p.temperature, p.soft_alpha, p.mode,
        p.los, ells, p.n_ells, p.ell_max, wq, ws, p.pair_scale, g, gpos_q,
        gpos_s, gwq, gws, symmetrise);
    return;
  }
  accumulate_pair_backward<T, TC>(
      r, d, centers, p.n_bins, p.temperature, p.soft_alpha, p.mode, wq, ws,
      p.pair_scale, g, gpos_q, gpos_s, gwq, gws);
}

template <typename T, typename TG, typename TC>
JZ_HD inline void forward_pair_split_dispatch(
    double r, const double d[3], const double q[3], const double s[3],
    int64_t split_q, int64_t split_s, const TC* centers, const TC* edges2,
    const int32_t* ells, const Params& p, double pair_weight, TG* hist) {
  int blocks[2];
  const int n = split_target_blocks(p, split_q, split_s, blocks);
  const int cells = hist_cells(p);
  for (int t = 0; t < n; ++t) {
    accumulate_pair_forward_dispatch<T, TG, TC>(
        r, d, q, s, centers, edges2, ells, p, pair_weight,
        hist + static_cast<int64_t>(blocks[t]) * cells, false);
  }
}

template <typename T, typename TG, typename TC>
JZ_HD inline void backward_pair_split_dispatch(
    double r, const double d[3], const double q[3], const double s[3],
    int64_t split_q, int64_t split_s, const TC* centers, const TC* edges2,
    const int32_t* ells, const Params& p, double wq, double ws, const TG* g,
    T* gpos_q, T* gpos_s, T* gwq, T* gws) {
  int blocks[2];
  const int n = split_target_blocks(p, split_q, split_s, blocks);
  const int cells = hist_cells(p);
  for (int t = 0; t < n; ++t) {
    accumulate_pair_backward_dispatch<T, TG, TC>(
        r, d, q, s, centers, edges2, ells, p, wq, ws,
        g + static_cast<int64_t>(blocks[t]) * cells, gpos_q, gpos_s, gwq,
        gws, false);
  }
}

}  // namespace jzradius

#endif  // JZRADIUS_KERNELS_CUH_
