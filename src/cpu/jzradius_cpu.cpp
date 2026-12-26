// CPU mirror of the jzradius CUDA kernels.
//
// This is a *bit-for-bit faithful* port of `src/cuda/jzradius_cuda.cu` built on
// the same math header (`src/cuda/jzradius_kernels.cuh`).  It exists so the
// forward/backward FFI path can be exercised on a machine without a GPU
// (this cluster's compute nodes are currently unusable); once GPUs are
// available the identical Python code path runs the CUDA target.  It is not a
// different algorithm and it is not a fallback to the pure-JAX reference.
#include <cstdint>
#include <cfloat>
#include <cmath>
#include <cstring>

#include "xla/ffi/api/ffi.h"
#include "../cuda/jzradius_kernels.cuh"

namespace ffi = xla::ffi;

namespace {

struct PackedWorkItem {
  int32_t q, s;
};

struct RangeItem {
  int32_t q0, q1, s0, s1;
};

inline bool decode_work_item(const PackedWorkItem& raw, int32_t start_bits,
                             RangeItem* out) {
  int32_t q0 = 0, qc = 0, s0 = 0, sc = 0;
  if (!jzradius::decode_work_range(raw.q, start_bits, &q0, &qc)) return false;
  if (!jzradius::decode_work_range(raw.s, start_bits, &s0, &sc)) return false;
  out->q0 = q0;
  out->q1 = q0 + qc;
  out->s0 = s0;
  out->s1 = s0 + sc;
  return true;
}

inline jzradius::Params decode_params(
    int64_t n_q, int64_t n_s, int32_t n_bins, int32_t n_work, int32_t self_query,
    int32_t unique_pairs, int32_t n_splits, int32_t mode, double r_max,
    double boxsize_x, double boxsize_y, double boxsize_z, double temperature,
    double soft_alpha, double eps, double r_safe, double pair_scale,
    int32_t n_ells = 1, int32_t ell_max = 0,
    int32_t los = jzradius::kLosZ, int32_t n_bins2 = 0,
    int32_t rp_pi = 0, int32_t soft_axes = 1, int32_t soft_theta = 0,
    int32_t s_mu = 0, int32_t k_axis = 0, int32_t sattrs = 0,
    double sel_s_min = 0.0, double sel_s_max = 0.0,
    double sel_cos_lo = -1.0, double sel_cos_hi = 1.0) {
  jzradius::Params p;
  p.n_q = n_q;
  p.n_s = n_s;
  p.n_bins = n_bins;
  p.n_work = n_work;
  p.work_bits = jzradius::work_start_bits(n_q, n_s);
  p.self_query = self_query;
  p.unique_pairs = unique_pairs;
  p.n_splits = n_splits;
  p.mode = mode;
  p.r_max = r_max;
  p.boxsize[0] = boxsize_x;
  p.boxsize[1] = boxsize_y;
  p.boxsize[2] = boxsize_z;
  p.temperature = temperature;
  p.soft_alpha = soft_alpha;
  p.eps = eps;
  p.r_safe = r_safe;
  p.pair_scale = pair_scale;
  p.max_leaf_size = 0;  // CPU mirror uses global memory only
  p.n_ells = n_ells;
  p.ell_max = ell_max;
  p.los = los;
  p.n_bins2 = n_bins2;
  p.rp_pi = rp_pi;
  p.soft_axes = soft_axes;
  p.soft_theta = soft_theta;
  p.s_mu = s_mu;
  p.k_axis = k_axis;
  p.sattrs = sattrs;
  p.sel_s_min = sel_s_min;
  p.sel_s_max = sel_s_max;
  p.sel_cos_lo = sel_cos_lo;
  p.sel_cos_hi = sel_cos_hi;
  return p;
}

template <typename T>
inline bool pair_selected_cpu(const jzradius::Params& p, double r2,
                              const T* q, const T* s) {
  if (p.sattrs == 0) return true;
  const double qraw[3] = {static_cast<double>(q[0]),
                          static_cast<double>(q[1]),
                          static_cast<double>(q[2])};
  const double sraw[3] = {static_cast<double>(s[0]),
                          static_cast<double>(s[1]),
                          static_cast<double>(s[2])};
  return jzradius::pair_selected(p, std::sqrt(r2), qraw, sraw);
}

template <typename T>
inline bool pair_distance(const T* q, const T* s, const jzradius::Params& p,
                          double d[3], double* r) {
  // Same division-free minimum image as the CUDA kernels (bit-identical to
  // `mic_component`), so the CPU mirror exercises the arithmetic the GPU runs.
  double r2 = 0.0;
  for (int k = 0; k < 3; ++k) {
    const double L = p.boxsize[k];
    const double inv_box = L > 0.0 ? 1.0 / L : 0.0;
    d[k] = jzradius::mic_component_fast(static_cast<double>(q[k]) -
                                            static_cast<double>(s[k]),
                                        L, inv_box);
    r2 += d[k] * d[k];
  }
  if (r2 > p.r_max * p.r_max) return false;
  const double dist = std::sqrt(r2 + p.eps);
  if (dist < p.r_safe) return false;
  if (!pair_selected_cpu(p, r2, q, s)) return false;
  *r = dist;
  return true;
}

// Single-image fast path, the CPU mirror of `leaf_image` in
// `src/cuda/jzradius_cuda.cu`.  When one periodic image serves every pair of a
// leaf rectangle the inner loop drops the per-pair round-and-FMA and computes
// `q - (s + shift)` instead.  Both forms are bit-identical (`m * L` is rounded
// once), so the mirror and the CUDA kernel agree pair for pair whichever path
// each takes.
template <typename T>
inline bool leaf_image(double* shift, const T* qpos, const T* spos,
                       const RangeItem& item, const jzradius::Params& p) {
  shift[0] = shift[1] = shift[2] = 0.0;
  double lo[6], hi[6];
  for (int k = 0; k < 3; ++k) {
    lo[k] = DBL_MAX;
    hi[k] = -DBL_MAX;
    lo[3 + k] = DBL_MAX;
    hi[3 + k] = -DBL_MAX;
  }
  for (int64_t i = item.q0; i < item.q1; ++i) {
    const T* qi = qpos + 3 * i;
    for (int k = 0; k < 3; ++k) {
      const double v = static_cast<double>(qi[k]);
      lo[k] = std::min(lo[k], v);
      hi[k] = std::max(hi[k], v);
    }
  }
  for (int64_t j = item.s0; j < item.s1; ++j) {
    const T* sj = spos + 3 * j;
    for (int k = 0; k < 3; ++k) {
      const double v = static_cast<double>(sj[k]);
      lo[3 + k] = std::min(lo[3 + k], v);
      hi[3 + k] = std::max(hi[3 + k], v);
    }
  }
  for (int k = 0; k < 3; ++k) {
    const double L = p.boxsize[k];
    if (L <= 0.0) {
      shift[k] = 0.0;
      continue;
    }
    const double dlo = lo[k] - hi[3 + k];
    const double dhi = hi[k] - lo[3 + k];
    const double m = std::rint(0.5 * (dlo + dhi) / L);
    if (dlo < (m - 0.5) * L || dhi >= (m + 0.5) * L)
      return false;
    shift[k] = m * L;
  }
  return true;
}

// Same rejection test as `pair_distance`, with the rectangle's image folded
// into the source coordinate.
template <typename T>
inline bool pair_distance_shifted(const T* q, const T* s, const double* shift,
                                  const jzradius::Params& p, double d[3],
                                  double* r) {
  double r2 = 0.0;
  for (int k = 0; k < 3; ++k) {
    const double sj = static_cast<double>(s[k]) + shift[k];
    d[k] = static_cast<double>(q[k]) - sj;
    r2 += d[k] * d[k];
  }
  if (r2 > p.r_max * p.r_max) return false;
  const double dist = std::sqrt(r2 + p.eps);
  if (dist < p.r_safe) return false;
  if (!pair_selected_cpu(p, r2, q, s)) return false;
  *r = dist;
  return true;
}

template <typename T, typename C>
void forward_cpu(const T* qpos, const T* spos, const C* centers,
                 const PackedWorkItem* work, const T* wq, const T* ws,
                 const int32_t* orig, const int32_t* orig_s,
                 const int32_t* splits_q, const int32_t* splits_s,
                 const int32_t* ells, const C* edges2,
                 const jzradius::Params& p, T* hist,
                 int64_t n_pairs_expected) {
  (void)n_pairs_expected;
  const int32_t start_bits = p.work_bits;
  for (int32_t w = 0; w < p.n_work; ++w) {
    RangeItem item;
    if (!decode_work_item(work[w], start_bits, &item)) continue;
    if (item.q1 <= item.q0 || item.s1 <= item.s0) continue;
    double shift[3];
    const bool uniform = leaf_image(shift, qpos, spos, item, p);
    for (int64_t i = item.q0; i < item.q1; ++i) {
      const T* qi = qpos + 3 * i;
      const double wq_i = static_cast<double>(wq[i]);
      const int64_t j_start =
          (p.self_query && p.unique_pairs) ? (i > item.s0 ? i : item.s0) : item.s0;
      for (int64_t j = j_start; j < item.s1; ++j) {
        if (p.self_query && (j == i || (p.unique_pairs && j <= i))) continue;
        // Sharded self-correlation: a cross walk that applies the unordered
        // rule with global input indices (Phase 2, see the CUDA kernels).
        if (!p.self_query && p.unique_pairs && orig != nullptr &&
            orig_s != nullptr && orig[i] >= orig_s[j]) continue;
        double d[3], r;
        const bool ok =
            uniform ? pair_distance_shifted(qi, spos + 3 * j, shift, p, d, &r)
                    : pair_distance(qi, spos + 3 * j, p, d, &r);
        if (!ok) continue;
        // Orientation: `unique` counts each unordered pair once.  For a
        // self-query the reference convention is i < j in *input* order, so
        // pick the roles from `orig` (sorted -> original index) rather than
        // from the tree order.  Without this, asymmetric weights
        // (wq != ws) would depend on the tree permutation (D010).
        const double ws_i = static_cast<double>(ws[i]);
        double wq_sel = wq_i, ws_sel = static_cast<double>(ws[j]);
        double dd[3] = {d[0], d[1], d[2]};
        double qv[3] = {static_cast<double>(qi[0]),
                        static_cast<double>(qi[1]),
                        static_cast<double>(qi[2])};
        double sv[3] = {static_cast<double>(spos[3 * j + 0]),
                        static_cast<double>(spos[3 * j + 1]),
                        static_cast<double>(spos[3 * j + 2])};
        int32_t sq_lab = splits_q != nullptr ? splits_q[i] : 0;
        int32_t ss_lab = splits_s != nullptr ? splits_s[j] : 0;
        if (p.self_query && p.unique_pairs && orig != nullptr &&
            orig[i] > orig[j]) {
          wq_sel = static_cast<double>(wq[j]);
          ws_sel = ws_i;
          const int32_t stmp = sq_lab;
          sq_lab = ss_lab;
          ss_lab = stmp;
          for (int c = 0; c < 3; ++c) {
            dd[c] = -dd[c];
            const double tmp = qv[c];
            qv[c] = sv[c];
            sv[c] = tmp;
          }
        }
        const double a = wq_sel * ws_sel;
        if (p.n_splits > 0) {
          jzradius::forward_pair_split_dispatch<T, T, C>(
              r, dd, qv, sv, sq_lab, ss_lab, centers, edges2, ells, p, a,
              hist);
          if (p.self_query && p.unique_pairs) {
            const double dd1[3] = {-dd[0], -dd[1], -dd[2]};
            jzradius::forward_pair_split_dispatch<T, T, C>(
                r, dd1, sv, qv, ss_lab, sq_lab, centers, edges2, ells, p, a,
                hist);
          }
          continue;
        }
        if (p.mode == jzradius::kModeHard) {
          if (p.rp_pi) {
            jzradius::accumulate_pair_forward_rp_pi<T, C>(
                r, dd, qv, sv, centers, p.n_bins, edges2, p.n_bins2,
                p.los, a, p.pair_scale, hist,
                p.unique_pairs);
          } else if (p.s_mu) {
            if (p.ell_max > 0 || p.n_ells > 1) {
              jzradius::accumulate_pair_forward_s_mu_multi<T, C>(
                  r, dd, qv, sv, centers, p.n_bins, edges2, p.n_bins2,
                  p.los, ells, p.n_ells, p.ell_max, a, p.pair_scale, hist,
                  p.unique_pairs);
            } else {
              jzradius::accumulate_pair_forward_s_mu<T, C>(
                  r, dd, qv, sv, centers, p.n_bins, edges2, p.n_bins2,
                  p.los, a, p.pair_scale, hist, p.unique_pairs);
            }
          } else if (p.k_axis) {
            jzradius::accumulate_pair_forward_k_multi<T, C>(
                r, dd, qv, sv, centers, p.n_bins, edges2, p.n_bins2, p.los,
                ells, p.n_ells, p.ell_max, a, p.pair_scale, hist,
                p.unique_pairs);
          } else if (p.ell_max == 0 && p.n_ells <= 1) {
            const int b = jzradius::hard_bin(r, centers, p.n_bins);
            if (b >= 0) hist[b] += static_cast<T>(a * p.pair_scale);
          } else {
            jzradius::accumulate_pair_forward_multi<T>(
                r, dd, qv, sv, centers, p.n_bins, p.los, ells, p.n_ells,
                p.ell_max, a, p.pair_scale, hist,
                p.unique_pairs);
          }
          continue;
        }
        if (p.rp_pi && p.mode != jzradius::kModeHard) {
          jzradius::accumulate_pair_forward_soft_rp_pi<T>(
              r, dd, qv, sv, centers, p.n_bins, edges2, p.n_bins2, p.los,
              p.temperature, p.soft_alpha, p.mode, p.soft_axes, a,
              p.pair_scale, hist, p.unique_pairs);
          continue;
        }
        if (p.soft_theta) {
          jzradius::accumulate_pair_forward_soft_theta<T>(
              r, edges2, p.n_bins, p.temperature, p.soft_alpha, p.mode, a,
              p.pair_scale, hist);
          continue;
        }
        if (p.ell_max > 0 || p.n_ells > 1) {
          jzradius::accumulate_pair_forward_soft_multi<T>(
              r, dd, qv, sv, centers, p.n_bins, p.temperature, p.soft_alpha,
              p.mode, p.los, ells, p.n_ells, p.ell_max, a, p.pair_scale, hist,
              p.unique_pairs);
          continue;
        }
        jzradius::accumulate_pair_forward(r, centers, p.n_bins, p.temperature,
                                          p.soft_alpha, p.mode, a,
                                          p.pair_scale, hist);
      }
    }
  }
}

template <typename T, typename C>
void backward_cpu(const T* qpos, const T* spos, const C* centers,
                  const PackedWorkItem* work, const T* wq, const T* ws,
                  const int32_t* orig, const int32_t* orig_s,
                  const int32_t* splits_q, const int32_t* splits_s,
                  const int32_t* ells, const C* edges2, const T* g,
                  const jzradius::Params& p,
                  T* gpos_q, T* gpos_s, T* gwq, T* gws) {
  const int32_t start_bits = p.work_bits;
  for (int32_t w = 0; w < p.n_work; ++w) {
    RangeItem item;
    if (!decode_work_item(work[w], start_bits, &item)) continue;
    if (item.q1 <= item.q0 || item.s1 <= item.s0) continue;
    double shift[3];
    const bool uniform = leaf_image(shift, qpos, spos, item, p);
    for (int64_t i = item.q0; i < item.q1; ++i) {
      const T* qi = qpos + 3 * i;
      const double wq_i = static_cast<double>(wq[i]);
      const int64_t j_start =
          (p.self_query && p.unique_pairs) ? (i > item.s0 ? i : item.s0) : item.s0;
      for (int64_t j = j_start; j < item.s1; ++j) {
        if (p.self_query && (j == i || (p.unique_pairs && j <= i))) continue;
        if (!p.self_query && p.unique_pairs && orig != nullptr &&
            orig_s != nullptr && orig[i] >= orig_s[j]) continue;
        double d[3], r;
        const bool ok =
            uniform ? pair_distance_shifted(qi, spos + 3 * j, shift, p, d, &r)
                    : pair_distance(qi, spos + 3 * j, p, d, &r);
        if (!ok) continue;
        double wq_sel = wq_i, ws_sel = static_cast<double>(ws[j]);
        int64_t wi = i, wj = j;
        int32_t sq_lab = splits_q != nullptr ? splits_q[i] : 0;
        int32_t ss_lab = splits_s != nullptr ? splits_s[j] : 0;
        if (p.self_query && p.unique_pairs && orig != nullptr &&
            orig[i] > orig[j]) {
          wq_sel = static_cast<double>(wq[j]);
          ws_sel = static_cast<double>(ws[i]);
          wi = j;
          wj = i;
          const int32_t stmp = sq_lab;
          sq_lab = ss_lab;
          ss_lab = stmp;
          // The roles are now (query = j, source = i), so the separation
          // d = q_i - s_j must be flipped to stay q_wi - s_wj.
          for (int k = 0; k < 3; ++k) d[k] = -d[k];
        }
        if (p.n_splits > 0) {
          double qv[3], sv[3];
          for (int c = 0; c < 3; ++c) {
            qv[c] = static_cast<double>(qpos[3 * wi + c]);
            sv[c] = static_cast<double>(spos[3 * wj + c]);
          }
          jzradius::backward_pair_split_dispatch<T, T, C>(
              r, d, qv, sv, sq_lab, ss_lab, centers, edges2, ells, p, wq_sel,
              ws_sel, g, gpos_q + 3 * wi, gpos_s + 3 * wj, gwq + wi,
              gws + wj);
          if (p.self_query && p.unique_pairs) {
            const double d1[3] = {-d[0], -d[1], -d[2]};
            jzradius::backward_pair_split_dispatch<T, T, C>(
                r, d1, sv, qv, ss_lab, sq_lab, centers, edges2, ells, p,
                ws_sel, wq_sel, g, gpos_s + 3 * wj, gpos_q + 3 * wi,
                gws + wj, gwq + wi);
          }
          continue;
        }
        if (p.mode == jzradius::kModeHard && p.rp_pi) {
          const double qv[3] = {static_cast<double>(qpos[3 * wi + 0]),
                                static_cast<double>(qpos[3 * wi + 1]),
                                static_cast<double>(qpos[3 * wi + 2])};
          const double sv[3] = {static_cast<double>(spos[3 * wj + 0]),
                                static_cast<double>(spos[3 * wj + 1]),
                                static_cast<double>(spos[3 * wj + 2])};
          jzradius::accumulate_pair_backward_rp_pi<T, C>(
              r, d, qv, sv, centers, p.n_bins, edges2,
              p.n_bins2, p.los, wq_sel, ws_sel, p.pair_scale, g, gwq + wi,
              gws + wj, p.unique_pairs);
        } else if (p.mode == jzradius::kModeHard && p.s_mu) {
          double qv[3], sv[3];
          for (int c = 0; c < 3; ++c) {
            qv[c] = static_cast<double>(qpos[3 * wi + c]);
            sv[c] = static_cast<double>(spos[3 * wj + c]);
          }
          if (p.ell_max > 0 || p.n_ells > 1) {
            jzradius::accumulate_pair_backward_s_mu_multi<T, C>(
                r, d, qv, sv, centers, p.n_bins, edges2, p.n_bins2, p.los,
                ells, p.n_ells, p.ell_max, wq_sel, ws_sel, p.pair_scale, g,
                gwq + wi, gws + wj, p.unique_pairs);
          } else {
            jzradius::accumulate_pair_backward_s_mu<T, C>(
                r, d, qv, sv, centers, p.n_bins, edges2, p.n_bins2, p.los,
                wq_sel, ws_sel, p.pair_scale, g, gwq + wi, gws + wj,
                p.unique_pairs);
          }
        } else if (p.mode == jzradius::kModeHard && p.k_axis) {
          double qv[3], sv[3];
          for (int c = 0; c < 3; ++c) {
            qv[c] = static_cast<double>(qpos[3 * wi + c]);
            sv[c] = static_cast<double>(spos[3 * wj + c]);
          }
          jzradius::accumulate_pair_backward_k_multi<T, C>(
              r, d, qv, sv, centers, p.n_bins, edges2, p.n_bins2, p.los,
              ells, p.n_ells, p.ell_max, wq_sel, ws_sel, p.pair_scale, g,
              gwq + wi, gws + wj, gpos_q + 3 * wi, gpos_s + 3 * wj,
              p.unique_pairs);
        } else if (p.mode != jzradius::kModeHard && p.rp_pi) {
          double qv[3], sv[3];
          for (int c = 0; c < 3; ++c) {
            qv[c] = static_cast<double>(qpos[3 * wi + c]);
            sv[c] = static_cast<double>(spos[3 * wj + c]);
          }
          jzradius::accumulate_pair_backward_soft_rp_pi<T>(
              r, d, qv, sv, centers, p.n_bins, edges2, p.n_bins2, p.los,
              p.temperature, p.soft_alpha, p.mode, p.soft_axes, wq_sel, ws_sel,
              p.pair_scale, g, gpos_q + 3 * wi, gpos_s + 3 * wj, gwq + wi,
              gws + wj, p.unique_pairs);
        } else if (p.soft_theta) {
          jzradius::accumulate_pair_backward_soft_theta<T>(
              r, d, edges2, p.n_bins, p.temperature, p.soft_alpha, p.mode,
              wq_sel, ws_sel, p.pair_scale, g, gpos_q + 3 * wi,
              gpos_s + 3 * wj, gwq + wi, gws + wj);
        } else if (p.mode == jzradius::kModeHard &&
            (p.ell_max > 0 || p.n_ells > 1)) {
          double qv[3], sv[3];
          for (int c = 0; c < 3; ++c) {
            qv[c] = static_cast<double>(qpos[3 * wi + c]);
            sv[c] = static_cast<double>(spos[3 * wj + c]);
          }
          jzradius::accumulate_pair_backward_multi<T>(
              r, d, qv, sv, centers, p.n_bins, p.los,
              ells, p.n_ells, p.ell_max, wq_sel, ws_sel, p.pair_scale, g,
              gpos_q + 3 * wi, gpos_s + 3 * wj, gwq + wi, gws + wj,
              p.unique_pairs);
        } else if (p.ell_max > 0 || p.n_ells > 1) {
          double qv[3], sv[3];
          for (int c = 0; c < 3; ++c) {
            qv[c] = static_cast<double>(qpos[3 * wi + c]);
            sv[c] = static_cast<double>(spos[3 * wj + c]);
          }
          jzradius::accumulate_pair_backward_soft_multi<T>(
              r, d, qv, sv, centers, p.n_bins, p.temperature, p.soft_alpha,
              p.mode, p.los, ells, p.n_ells, p.ell_max, wq_sel, ws_sel,
              p.pair_scale, g, gpos_q + 3 * wi, gpos_s + 3 * wj, gwq + wi,
              gws + wj, p.unique_pairs);
        } else {
          jzradius::accumulate_pair_backward(
              r, d, centers, p.n_bins, p.temperature, p.soft_alpha, p.mode,
              wq_sel, ws_sel, p.pair_scale, g, gpos_q + 3 * wi,
              gpos_s + 3 * wj, gwq + wi, gws + wj);
        }
      }
    }
  }
}

inline bool check_common(const ffi::AnyBuffer& qpos, const ffi::AnyBuffer& spos,
                         const ffi::AnyBuffer& centers,
                         const ffi::AnyBuffer& work, const ffi::AnyBuffer& wq,
                         const ffi::AnyBuffer& ws,
                         const jzradius::Params& p) {
  if (qpos.element_count() != 3 * p.n_q || spos.element_count() != 3 * p.n_s) {
    return false;
  }
  // Hard and width-scaled gaussian both carry n_bins + 1 edges; only softmax
  // carries one centre per bin.
  const int64_t n_center_values =
      (p.mode == jzradius::kModeHard || p.mode == jzradius::kModeGaussian)
          ? p.n_bins + 1
          : p.n_bins;
  if (centers.element_count() != n_center_values) return false;
  if (work.element_count() != 2 * static_cast<int64_t>(p.n_work)) return false;
  if (wq.element_count() != p.n_q || ws.element_count() != p.n_s) return false;
  return qpos.element_type() == spos.element_type() &&
         qpos.element_type() == centers.element_type() &&
         qpos.element_type() == wq.element_type() &&
         qpos.element_type() == ws.element_type() &&
         (qpos.element_type() == ffi::DataType::F32 ||
          qpos.element_type() == ffi::DataType::F64);
}

}  // namespace

static ffi::Error ForwardCpu(ffi::AnyBuffer qpos, ffi::AnyBuffer spos,
                             ffi::AnyBuffer centers, ffi::AnyBuffer work,
                             ffi::AnyBuffer wq, ffi::AnyBuffer ws,
                             ffi::AnyBuffer orig, ffi::AnyBuffer orig_s,
                             ffi::AnyBuffer splits_q, ffi::AnyBuffer splits_s,
                             ffi::AnyBuffer ells, ffi::AnyBuffer edges2,
                             int32_t self_query,
                             int32_t unique_pairs,
                             int32_t n_splits,
                             int32_t mode, double r_max, double boxsize_x,
                             double boxsize_y, double boxsize_z,
                             double temperature, double soft_alpha, double eps,
                             double r_safe, double pair_scale,
                             int32_t max_leaf_size, int32_t n_ells,
                             int32_t ell_max, int32_t los, int32_t n_bins2,
                             int32_t rp_pi, int32_t soft_axes,
                             int32_t soft_theta, int32_t s_mu,
                             int32_t k_axis, int32_t sattrs,
                             double sel_s_min, double sel_s_max,
                             double sel_cos_lo, double sel_cos_hi,
                             ffi::Result<ffi::AnyBuffer> hist) {
  (void)max_leaf_size;  // the CPU mirror uses global memory only
  const int32_t n_bins =
      (mode == jzradius::kModeHard || mode == jzradius::kModeGaussian)
          ? static_cast<int32_t>(centers.element_count() - 1)
          : static_cast<int32_t>(centers.element_count());
  const jzradius::Params p = decode_params(
      qpos.dimensions()[0], spos.dimensions()[0], n_bins,
      static_cast<int32_t>(work.element_count() / 2), self_query, unique_pairs,
      n_splits, mode, r_max, boxsize_x, boxsize_y, boxsize_z, temperature,
      soft_alpha, eps, r_safe, pair_scale, n_ells, ell_max, los, n_bins2,
      rp_pi, soft_axes, soft_theta, s_mu, k_axis, sattrs, sel_s_min,
      sel_s_max, sel_cos_lo, sel_cos_hi);
  const bool splits_ok =
      p.n_splits > 0
          ? (splits_q.element_count() == p.n_q &&
             splits_s.element_count() == p.n_s &&
             splits_q.element_type() == ffi::DataType::S32 &&
             splits_s.element_type() == ffi::DataType::S32)
          : (splits_q.element_count() == 0 && splits_s.element_count() == 0);
  if (!check_common(qpos, spos, centers, work, wq, ws, p) ||
      !splits_ok ||
      orig.element_count() != p.n_q ||
      orig.element_type() != ffi::DataType::S32 ||
      orig_s.element_count() != p.n_s ||
      orig_s.element_type() != ffi::DataType::S32 ||
      ells.element_count() != p.n_ells ||
      ells.element_type() != ffi::DataType::S32 ||
      (p.rp_pi && edges2.element_count() !=
                      static_cast<int64_t>(p.n_bins2) +
                          (p.mode == jzradius::kModeSoftmax ? 0 : 1)) ||
      (p.s_mu && edges2.element_count() !=
                     static_cast<int64_t>(p.n_bins2) + 1) ||
      (p.k_axis && edges2.element_count() !=
                       static_cast<int64_t>(p.n_bins2)) ||
      (p.soft_theta && edges2.element_count() !=
                      static_cast<int64_t>(p.n_bins) +
                          (p.mode == jzradius::kModeSoftmax ? 0 : 1)) ||
      (p.soft_theta && edges2.element_count() !=
                           static_cast<int64_t>(p.n_bins) +
                               (p.mode == jzradius::kModeSoftmax ? 0 : 1)) ||
      hist->element_count() !=
          static_cast<int64_t>(jzradius::hist_total_cells(p))) {
    return ffi::Error::InvalidArgument("jzradius: forward buffer mismatch");
  }
  const PackedWorkItem* items =
      static_cast<const PackedWorkItem*>(work.untyped_data());
  // Output buffers are not guaranteed to be zero-initialised by XLA.
  std::memset(hist->untyped_data(), 0,
              static_cast<size_t>(jzradius::hist_total_cells(p)) *
                  (qpos.element_type() == ffi::DataType::F64
                       ? sizeof(double)
                       : sizeof(float)));
  const int32_t* sq_ptr = p.n_splits > 0
      ? static_cast<const int32_t*>(splits_q.untyped_data()) : nullptr;
  const int32_t* ss_ptr = p.n_splits > 0
      ? static_cast<const int32_t*>(splits_s.untyped_data()) : nullptr;
  if (qpos.element_type() == ffi::DataType::F64) {
    forward_cpu<double, double>(
        static_cast<const double*>(qpos.untyped_data()),
        static_cast<const double*>(spos.untyped_data()),
        static_cast<const double*>(centers.untyped_data()), items,
        static_cast<const double*>(wq.untyped_data()),
        static_cast<const double*>(ws.untyped_data()),
        static_cast<const int32_t*>(orig.untyped_data()),
        static_cast<const int32_t*>(orig_s.untyped_data()),
        sq_ptr, ss_ptr,
        static_cast<const int32_t*>(ells.untyped_data()),
        static_cast<const double*>(edges2.untyped_data()), p,
        static_cast<double*>(hist->untyped_data()), 0);
  } else {
    forward_cpu<float, float>(
        static_cast<const float*>(qpos.untyped_data()),
        static_cast<const float*>(spos.untyped_data()),
        static_cast<const float*>(centers.untyped_data()), items,
        static_cast<const float*>(wq.untyped_data()),
        static_cast<const float*>(ws.untyped_data()),
        static_cast<const int32_t*>(orig.untyped_data()),
        static_cast<const int32_t*>(orig_s.untyped_data()),
        sq_ptr, ss_ptr,
        static_cast<const int32_t*>(ells.untyped_data()),
        static_cast<const float*>(edges2.untyped_data()), p,
        static_cast<float*>(hist->untyped_data()), 0);
  }
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    JzRadiusForwardCpu, ForwardCpu,
    ffi::Ffi::Bind()
        .Arg<ffi::AnyBuffer>()  // qpos
        .Arg<ffi::AnyBuffer>()  // spos
        .Arg<ffi::AnyBuffer>()  // centers
        .Arg<ffi::AnyBuffer>()  // work
        .Arg<ffi::AnyBuffer>()  // wq
        .Arg<ffi::AnyBuffer>()  // ws
        .Arg<ffi::AnyBuffer>()  // orig (query sorted -> original index)
        .Arg<ffi::AnyBuffer>()  // orig_s (source sorted -> original index)
        .Arg<ffi::AnyBuffer>()  // splits_q (int32[n_q] when n_splits > 0)
        .Arg<ffi::AnyBuffer>()  // splits_s (int32[n_s] when n_splits > 0)
        .Arg<ffi::AnyBuffer>()  // ells (int32[n_ells])
        .Arg<ffi::AnyBuffer>()  // edges2 (pi edges when rp_pi)
        .Attr<int32_t>("self_query")
        .Attr<int32_t>("unique_pairs")
        .Attr<int32_t>("n_splits")
        .Attr<int32_t>("mode")
        .Attr<double>("r_max")
        .Attr<double>("boxsize_x")
        .Attr<double>("boxsize_y")
        .Attr<double>("boxsize_z")
        .Attr<double>("temperature")
        .Attr<double>("soft_alpha")
        .Attr<double>("eps")
        .Attr<double>("r_safe")
        .Attr<double>("pair_scale")
        .Attr<int32_t>("max_leaf_size")
        .Attr<int32_t>("n_ells")
        .Attr<int32_t>("ell_max")
        .Attr<int32_t>("los")
        .Attr<int32_t>("n_bins2")
        .Attr<int32_t>("rp_pi")
        .Attr<int32_t>("soft_axes")
        .Attr<int32_t>("soft_theta")
        .Attr<int32_t>("s_mu")
        .Attr<int32_t>("k_axis")
        .Attr<int32_t>("sattrs")
        .Attr<double>("sel_s_min")
        .Attr<double>("sel_s_max")
        .Attr<double>("sel_cos_lo")
        .Attr<double>("sel_cos_hi")
        .Ret<ffi::AnyBuffer>());

static ffi::Error BackwardCpu(ffi::AnyBuffer qpos, ffi::AnyBuffer spos,
                              ffi::AnyBuffer centers, ffi::AnyBuffer work,
                              ffi::AnyBuffer wq, ffi::AnyBuffer ws,
                              ffi::AnyBuffer orig, ffi::AnyBuffer orig_s,
                              ffi::AnyBuffer splits_q, ffi::AnyBuffer splits_s,
                              ffi::AnyBuffer ells, ffi::AnyBuffer edges2,
                              ffi::AnyBuffer g,
                              int32_t self_query,
                              int32_t unique_pairs,
                              int32_t n_splits,
                              int32_t mode, double r_max,
                              double boxsize_x, double boxsize_y,
                              double boxsize_z, double temperature,
                              double soft_alpha, double eps, double r_safe,
                              double pair_scale,
                              int32_t max_leaf_size, int32_t n_ells,
                              int32_t ell_max, int32_t los, int32_t n_bins2,
                              int32_t rp_pi, int32_t soft_axes,
                              int32_t soft_theta, int32_t s_mu,
                              int32_t k_axis, int32_t sattrs,
                              double sel_s_min, double sel_s_max,
                              double sel_cos_lo, double sel_cos_hi,
                              ffi::Result<ffi::AnyBuffer> gpos_q,
                              ffi::Result<ffi::AnyBuffer> gpos_s,
                              ffi::Result<ffi::AnyBuffer> gwq,
                              ffi::Result<ffi::AnyBuffer> gws) {
  (void)max_leaf_size;  // the CPU mirror uses global memory only
  // Same bin-count derivation as the forward handler: in hard mode `centers`
  // holds n_bins + 1 edges.  (Using the raw length here made every hard-mode
  // backward call fail `check_common`, see D017.)
  const int32_t n_bins =
      (mode == jzradius::kModeHard || mode == jzradius::kModeGaussian)
          ? static_cast<int32_t>(centers.element_count() - 1)
          : static_cast<int32_t>(centers.element_count());
  const jzradius::Params p = decode_params(
      qpos.dimensions()[0], spos.dimensions()[0], n_bins,
      static_cast<int32_t>(work.element_count() / 2), self_query, unique_pairs,
      n_splits, mode, r_max, boxsize_x, boxsize_y, boxsize_z, temperature,
      soft_alpha, eps, r_safe, pair_scale, n_ells, ell_max, los, n_bins2,
      rp_pi, soft_axes, soft_theta, s_mu, k_axis, sattrs, sel_s_min,
      sel_s_max, sel_cos_lo, sel_cos_hi);
  const bool splits_ok =
      p.n_splits > 0
          ? (splits_q.element_count() == p.n_q &&
             splits_s.element_count() == p.n_s &&
             splits_q.element_type() == ffi::DataType::S32 &&
             splits_s.element_type() == ffi::DataType::S32)
          : (splits_q.element_count() == 0 && splits_s.element_count() == 0);
  if (!check_common(qpos, spos, centers, work, wq, ws, p) ||
      !splits_ok ||
      orig.element_count() != p.n_q ||
      orig.element_type() != ffi::DataType::S32 ||
      orig_s.element_count() != p.n_s ||
      orig_s.element_type() != ffi::DataType::S32 ||
      ells.element_count() != p.n_ells ||
      ells.element_type() != ffi::DataType::S32 ||
      (p.rp_pi && edges2.element_count() !=
                      static_cast<int64_t>(p.n_bins2) +
                          (p.mode == jzradius::kModeSoftmax ? 0 : 1)) ||
      (p.s_mu && edges2.element_count() !=
                     static_cast<int64_t>(p.n_bins2) + 1) ||
      (p.k_axis && edges2.element_count() !=
                       static_cast<int64_t>(p.n_bins2)) ||
      (p.soft_theta && edges2.element_count() !=
                      static_cast<int64_t>(p.n_bins) +
                          (p.mode == jzradius::kModeSoftmax ? 0 : 1)) ||
      (p.soft_theta && edges2.element_count() !=
                           static_cast<int64_t>(p.n_bins) +
                               (p.mode == jzradius::kModeSoftmax ? 0 : 1)) ||
      g.element_count() !=
          static_cast<int64_t>(jzradius::hist_total_cells(p))) {
    return ffi::Error::InvalidArgument("jzradius: backward buffer mismatch");
  }
  const PackedWorkItem* items =
      static_cast<const PackedWorkItem*>(work.untyped_data());
  const size_t scalar = (qpos.element_type() == ffi::DataType::F64)
                            ? sizeof(double)
                            : sizeof(float);
  std::memset(gpos_q->untyped_data(), 0, 3 * p.n_q * scalar);
  std::memset(gpos_s->untyped_data(), 0, 3 * p.n_s * scalar);
  std::memset(gwq->untyped_data(), 0, p.n_q * scalar);
  std::memset(gws->untyped_data(), 0, p.n_s * scalar);
  const int32_t* sq_ptr = p.n_splits > 0
      ? static_cast<const int32_t*>(splits_q.untyped_data()) : nullptr;
  const int32_t* ss_ptr = p.n_splits > 0
      ? static_cast<const int32_t*>(splits_s.untyped_data()) : nullptr;
  if (qpos.element_type() == ffi::DataType::F64) {
    backward_cpu<double, double>(
        static_cast<const double*>(qpos.untyped_data()),
        static_cast<const double*>(spos.untyped_data()),
        static_cast<const double*>(centers.untyped_data()), items,
        static_cast<const double*>(wq.untyped_data()),
        static_cast<const double*>(ws.untyped_data()),
        static_cast<const int32_t*>(orig.untyped_data()),
        static_cast<const int32_t*>(orig_s.untyped_data()),
        sq_ptr, ss_ptr,
        static_cast<const int32_t*>(ells.untyped_data()),
        static_cast<const double*>(edges2.untyped_data()),
        static_cast<const double*>(g.untyped_data()), p,
        static_cast<double*>(gpos_q->untyped_data()),
        static_cast<double*>(gpos_s->untyped_data()),
        static_cast<double*>(gwq->untyped_data()),
        static_cast<double*>(gws->untyped_data()));
  } else {
    backward_cpu<float, float>(
        static_cast<const float*>(qpos.untyped_data()),
        static_cast<const float*>(spos.untyped_data()),
        static_cast<const float*>(centers.untyped_data()), items,
        static_cast<const float*>(wq.untyped_data()),
        static_cast<const float*>(ws.untyped_data()),
        static_cast<const int32_t*>(orig.untyped_data()),
        static_cast<const int32_t*>(orig_s.untyped_data()),
        sq_ptr, ss_ptr,
        static_cast<const int32_t*>(ells.untyped_data()),
        static_cast<const float*>(edges2.untyped_data()),
        static_cast<const float*>(g.untyped_data()), p,
        static_cast<float*>(gpos_q->untyped_data()),
        static_cast<float*>(gpos_s->untyped_data()),
        static_cast<float*>(gwq->untyped_data()),
        static_cast<float*>(gws->untyped_data()));
  }
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    JzRadiusBackwardCpu, BackwardCpu,
    ffi::Ffi::Bind()
        .Arg<ffi::AnyBuffer>()  // qpos
        .Arg<ffi::AnyBuffer>()  // spos
        .Arg<ffi::AnyBuffer>()  // centers
        .Arg<ffi::AnyBuffer>()  // work
        .Arg<ffi::AnyBuffer>()  // wq
        .Arg<ffi::AnyBuffer>()  // ws
        .Arg<ffi::AnyBuffer>()  // orig (query sorted -> original index)
        .Arg<ffi::AnyBuffer>()  // orig_s (source sorted -> original index)
        .Arg<ffi::AnyBuffer>()  // splits_q (int32[n_q] when n_splits > 0)
        .Arg<ffi::AnyBuffer>()  // splits_s (int32[n_s] when n_splits > 0)
        .Arg<ffi::AnyBuffer>()  // ells (int32[n_ells])
        .Arg<ffi::AnyBuffer>()  // edges2 (pi edges when rp_pi)
        .Arg<ffi::AnyBuffer>()  // g
        .Attr<int32_t>("self_query")
        .Attr<int32_t>("unique_pairs")
        .Attr<int32_t>("n_splits")
        .Attr<int32_t>("mode")
        .Attr<double>("r_max")
        .Attr<double>("boxsize_x")
        .Attr<double>("boxsize_y")
        .Attr<double>("boxsize_z")
        .Attr<double>("temperature")
        .Attr<double>("soft_alpha")
        .Attr<double>("eps")
        .Attr<double>("r_safe")
        .Attr<double>("pair_scale")
        .Attr<int32_t>("max_leaf_size")
        .Attr<int32_t>("n_ells")
        .Attr<int32_t>("ell_max")
        .Attr<int32_t>("los")
        .Attr<int32_t>("n_bins2")
        .Attr<int32_t>("rp_pi")
        .Attr<int32_t>("soft_axes")
        .Attr<int32_t>("soft_theta")
        .Attr<int32_t>("s_mu")
        .Attr<int32_t>("k_axis")
        .Attr<int32_t>("sattrs")
        .Attr<double>("sel_s_min")
        .Attr<double>("sel_s_max")
        .Attr<double>("sel_cos_lo")
        .Attr<double>("sel_cos_hi")
        .Ret<ffi::AnyBuffer>()  // gpos_q
        .Ret<ffi::AnyBuffer>()  // gpos_s
        .Ret<ffi::AnyBuffer>()  // gwq
        .Ret<ffi::AnyBuffer>());

static ffi::Error NodeBoundsCpu(ffi::AnyBuffer qlo, ffi::AnyBuffer qhi,
                                ffi::AnyBuffer slo, ffi::AnyBuffer shi,
                                double boxsize_x, double boxsize_y,
                                double boxsize_z,
                                ffi::Result<ffi::AnyBuffer> out) {
  const int64_t n_pairs = qlo.element_count() / 3;
  if (qlo.element_count() != 3 * n_pairs || out->element_count() != n_pairs ||
      out->element_type() != ffi::DataType::F64) {
    return ffi::Error::InvalidArgument("jzradius: node bounds shape mismatch");
  }
  const int is_f64 = qlo.element_type() == ffi::DataType::F64;
  for (int64_t idx = 0; idx < n_pairs; ++idx) {
    double q0[3], q1[3], s0[3], s1[3];
    for (int k = 0; k < 3; ++k) {
      if (is_f64) {
        q0[k] = static_cast<const double*>(qlo.untyped_data())[3 * idx + k];
        q1[k] = static_cast<const double*>(qhi.untyped_data())[3 * idx + k];
        s0[k] = static_cast<const double*>(slo.untyped_data())[3 * idx + k];
        s1[k] = static_cast<const double*>(shi.untyped_data())[3 * idx + k];
      } else {
        q0[k] = static_cast<const float*>(qlo.untyped_data())[3 * idx + k];
        q1[k] = static_cast<const float*>(qhi.untyped_data())[3 * idx + k];
        s0[k] = static_cast<const float*>(slo.untyped_data())[3 * idx + k];
        s1[k] = static_cast<const float*>(shi.untyped_data())[3 * idx + k];
      }
    }
    const double box[3] = {boxsize_x, boxsize_y, boxsize_z};
    static_cast<double*>(out->untyped_data())[idx] =
        jzradius::box_lower_bound_axes(q0, q1, s0, s1, box);
  }
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    JzRadiusNodeBoundsCpu, NodeBoundsCpu,
    ffi::Ffi::Bind()
        .Arg<ffi::AnyBuffer>()  // qlo
        .Arg<ffi::AnyBuffer>()  // qhi
        .Arg<ffi::AnyBuffer>()  // slo
        .Arg<ffi::AnyBuffer>()  // shi
        .Attr<double>("boxsize_x")
        .Attr<double>("boxsize_y")
        .Attr<double>("boxsize_z")
        .Ret<ffi::AnyBuffer>());

// ---------------------------------------------------------------------------
// One level of the dual-tree descent (CPU mirror of the CUDA kernel).
//
// Reads the current frontier of node pairs and writes the next frontier plus
// the leaf pairs discovered on this level.  `counts` returns
// ``[n_next, n_work, overflow]``; `overflow` is set when either output buffer
// was too small, in which case the caller re-runs the level with larger
// buffers.
// ---------------------------------------------------------------------------

static ffi::Error WorkItemsCpu(
    ffi::AnyBuffer qstart, ffi::AnyBuffer qcount, ffi::AnyBuffer qleft,
    ffi::AnyBuffer qright, ffi::AnyBuffer qlo, ffi::AnyBuffer qhi,
    ffi::AnyBuffer sstart, ffi::AnyBuffer scount, ffi::AnyBuffer sleft,
    ffi::AnyBuffer sright, ffi::AnyBuffer slo, ffi::AnyBuffer shi,
    ffi::AnyBuffer frontier, int32_t self_query, int32_t unique_pairs,
    double r_max, double prune_tol, double boxsize_x, double boxsize_y,
    double boxsize_z, int32_t n_q_particles, int32_t n_s_particles,
    ffi::Result<ffi::AnyBuffer> next_out,
    ffi::Result<ffi::AnyBuffer> work_out, ffi::Result<ffi::AnyBuffer> counts) {
  const int64_t n_q = qstart.element_count();
  const int64_t n_s = sstart.element_count();
  const int64_t n_in = frontier.element_count() / 2;
  const int64_t next_cap = next_out->element_count() / 2;
  const int64_t work_cap = work_out->element_count() / 2;
  if (qcount.element_count() != n_q || qleft.element_count() != n_q ||
      qright.element_count() != n_q || qlo.element_count() != 3 * n_q ||
      qhi.element_count() != 3 * n_q || scount.element_count() != n_s ||
      sleft.element_count() != n_s || sright.element_count() != n_s ||
      slo.element_count() != 3 * n_s || shi.element_count() != 3 * n_s ||
      frontier.element_count() != 2 * n_in ||
      next_out->element_count() != 2 * next_cap ||
      work_out->element_count() != 2 * work_cap ||
      counts->element_count() != 3) {
    return ffi::Error::InvalidArgument("jzradius: work-items shape mismatch");
  }
  const bool ints_ok = qstart.element_type() == ffi::DataType::S32 &&
                       qcount.element_type() == ffi::DataType::S32 &&
                       qleft.element_type() == ffi::DataType::S32 &&
                       qright.element_type() == ffi::DataType::S32 &&
                       sstart.element_type() == ffi::DataType::S32 &&
                       scount.element_type() == ffi::DataType::S32 &&
                       sleft.element_type() == ffi::DataType::S32 &&
                       sright.element_type() == ffi::DataType::S32 &&
                       frontier.element_type() == ffi::DataType::S32 &&
                       next_out->element_type() == ffi::DataType::S32 &&
                       work_out->element_type() == ffi::DataType::S32 &&
                       counts->element_type() == ffi::DataType::S32;
  const bool boxes_ok = qlo.element_type() == ffi::DataType::F64 &&
                        qhi.element_type() == ffi::DataType::F64 &&
                        slo.element_type() == ffi::DataType::F64 &&
                        shi.element_type() == ffi::DataType::F64;
  if (!ints_ok || !boxes_ok) {
    return ffi::Error::InvalidArgument("jzradius: work-items dtype mismatch");
  }

  const int32_t* qs = static_cast<const int32_t*>(qstart.untyped_data());
  const int32_t* qc = static_cast<const int32_t*>(qcount.untyped_data());
  const int32_t* ql = static_cast<const int32_t*>(qleft.untyped_data());
  const int32_t* qr = static_cast<const int32_t*>(qright.untyped_data());
  const int32_t* ss = static_cast<const int32_t*>(sstart.untyped_data());
  const int32_t* sc = static_cast<const int32_t*>(scount.untyped_data());
  const int32_t* sl = static_cast<const int32_t*>(sleft.untyped_data());
  const int32_t* sr = static_cast<const int32_t*>(sright.untyped_data());
  const int32_t* fr = static_cast<const int32_t*>(frontier.untyped_data());
  const jzradius::NodeArrays q{qs,  qc,  ql,  qr,
                               static_cast<const double*>(qlo.untyped_data()),
                               static_cast<const double*>(qhi.untyped_data())};
  const jzradius::NodeArrays s{ss,  sc,  sl,  sr,
                               static_cast<const double*>(slo.untyped_data()),
                               static_cast<const double*>(shi.untyped_data())};

  int32_t* nxt = static_cast<int32_t*>(next_out->untyped_data());
  int32_t* wrk = static_cast<int32_t*>(work_out->untyped_data());
  int32_t* cnt = static_cast<int32_t*>(counts->untyped_data());
  int64_t n_next = 0, n_work = 0;
  int32_t overflow = 0;
  const int32_t start_bits =
      jzradius::work_start_bits(n_q_particles, n_s_particles);

  for (int64_t i = 0; i < n_in; ++i) {
    const int32_t nq = fr[2 * i];
    const int32_t ns = fr[2 * i + 1];
    if (nq < 0 || nq >= n_q || ns < 0 || ns >= n_s) {
      return ffi::Error::InvalidArgument(
          "jzradius: frontier node id out of range");
    }
    const double box[3] = {boxsize_x, boxsize_y, boxsize_z};
    const jzradius::PairPlan p =
        jzradius::plan_pair(q, s, nq, ns, r_max, prune_tol, box, self_query);
    if (p.action == jzradius::kPairEmit) {
      if (n_work < work_cap) {
        int32_t* w = wrk + 2 * n_work;
        w[0] = jzradius::pack_work_range(qs[nq], qc[nq], start_bits);
        w[1] = jzradius::pack_work_range(ss[ns], sc[ns], start_bits);
      } else {
        overflow = 1;
      }
      ++n_work;
      continue;
    }
    if (p.action == jzradius::kPairExpandQ ||
        p.action == jzradius::kPairExpandS) {
      const bool on_q = p.action == jzradius::kPairExpandQ;
      for (int32_t c = p.c0; c < p.c1; ++c) {
        if (n_next < next_cap) {
          nxt[2 * n_next] = on_q ? c : nq;
          nxt[2 * n_next + 1] = on_q ? ns : c;
        } else {
          overflow = 1;
        }
        ++n_next;
      }
      continue;
    }
    if (p.action == jzradius::kPairExpandDiag) {
      for (int32_t ia = p.c0; ia < p.c1; ++ia) {
        for (int32_t ib = ia; ib < p.c1; ++ib) {
          if (n_next < next_cap) {
            nxt[2 * n_next] = ia;
            nxt[2 * n_next + 1] = ib;
          } else {
            overflow = 1;
          }
          ++n_next;
          if (!unique_pairs && ia != ib) {
            if (n_next < next_cap) {
              nxt[2 * n_next] = ib;
              nxt[2 * n_next + 1] = ia;
            } else {
              overflow = 1;
            }
            ++n_next;
          }
        }
      }
    }
  }
  cnt[0] = static_cast<int32_t>(n_next);
  cnt[1] = static_cast<int32_t>(n_work);
  cnt[2] = overflow;
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    JzRadiusWorkCpu, WorkItemsCpu,
    ffi::Ffi::Bind()
        .Arg<ffi::AnyBuffer>()  // qstart
        .Arg<ffi::AnyBuffer>()  // qcount
        .Arg<ffi::AnyBuffer>()  // qleft
        .Arg<ffi::AnyBuffer>()  // qright
        .Arg<ffi::AnyBuffer>()  // qlo
        .Arg<ffi::AnyBuffer>()  // qhi
        .Arg<ffi::AnyBuffer>()  // sstart
        .Arg<ffi::AnyBuffer>()  // scount
        .Arg<ffi::AnyBuffer>()  // sleft
        .Arg<ffi::AnyBuffer>()  // sright
        .Arg<ffi::AnyBuffer>()  // slo
        .Arg<ffi::AnyBuffer>()  // shi
        .Arg<ffi::AnyBuffer>()  // frontier (n_in, 2)
        .Attr<int32_t>("self_query")
        .Attr<int32_t>("unique_pairs")
        .Attr<double>("r_max")
        .Attr<double>("prune_tol")
        .Attr<double>("boxsize_x")
        .Attr<double>("boxsize_y")
        .Attr<double>("boxsize_z")
        .Attr<int32_t>("n_q_particles")
        .Attr<int32_t>("n_s_particles")
        .Ret<ffi::AnyBuffer>()  // next frontier (cap, 2)
        .Ret<ffi::AnyBuffer>()  // work items (cap, 2)
        .Ret<ffi::AnyBuffer>()  // counts (3,)
);
