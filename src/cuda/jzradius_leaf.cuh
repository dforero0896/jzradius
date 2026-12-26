// Leaf-pair kernels and persistent fused-traversal helpers.
//
// Extracted from `jzradius_cuda.cu` so `jzradius_traverse.cu` can process leaf
// rectangles directly from the plane walk (M11.2) without materialising the
// full interaction list.  The arithmetic and shared-leaf staging are identical
// to the standalone forward/backward kernels.
#pragma once

#include <cuda_runtime.h>
#include <float.h>

#include "jzradius_kernels.cuh"

namespace jzradius_leaf {

using jzradius::Params;

struct PackedWorkItem {
  int32_t q, s;
};

struct RangeItem {
  int64_t q0, q1, s0, s1;
};

__device__ __forceinline__ bool decode_work_item(const PackedWorkItem& raw,
                                                 int32_t start_bits,
                                                 RangeItem* item) {
  int32_t q0 = 0, qc = 0, s0 = 0, sc = 0;
  if (!jzradius::decode_work_range(raw.q, start_bits, &q0, &qc) ||
      !jzradius::decode_work_range(raw.s, start_bits, &s0, &sc)) {
    return false;
  }
  item->q0 = q0;
  item->q1 = q0 + qc;
  item->s0 = s0;
  item->s1 = s0 + sc;
  return true;
}

inline Params decode_params(int64_t n_q, int64_t n_s, int32_t n_bins,
                            int32_t n_work, int32_t self_query,
                            int32_t unique_pairs, int32_t n_splits,
                            int32_t mode, double r_max,
                            double boxsize_x, double boxsize_y,
                            double boxsize_z, double temperature,
                            double soft_alpha, double eps,
                            double r_safe, double pair_scale,
                            int32_t max_leaf_size, int32_t n_ells,
                            int32_t ell_max, int32_t los, int32_t n_bins2,
                            int32_t rp_pi, int32_t soft_axes = 1,
                            int32_t soft_theta = 0, int32_t s_mu = 0,
                            int32_t k_axis = 0, int32_t sattrs = 0,
                            double sel_s_min = 0.0, double sel_s_max = 0.0,
                            double sel_cos_lo = -1.0,
                            double sel_cos_hi = 1.0) {
  Params p;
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
  p.max_leaf_size = max_leaf_size;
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

// Distance for one pair.  Returns false when the pair must be skipped.
template <typename T>
__device__ inline bool pair_distance(const T* q, const T* s, const Params& p,
                                     double d[3], double* r) {
  double r2 = 0.0;
  for (int k = 0; k < 3; ++k) {
    d[k] = jzradius::mic_component(static_cast<double>(q[k] - s[k]),
                                  p.boxsize[k]);
    r2 += d[k] * d[k];
  }
  if (r2 > p.r_max * p.r_max) return false;
  const double dist = sqrt(r2 + p.eps);
  if (dist < p.r_safe) return false;
  *r = dist;
  return true;
}

// Shared-memory layout for one leaf rectangle.  The source leaf is loaded
// once and reused by every query particle in the block; the per-block histogram
// (forward) keeps global atomics to one per bin.
struct SharedLeaf {
  double* spos;
  double* wq;
  double* ws;
  int32_t* orig;
  double* g;
};

__device__ inline SharedLeaf shared_leaf(char* base, int max_leaf_size,
                                         int n_bins, bool with_g) {
  const int L = max_leaf_size;
  SharedLeaf s;
  s.spos = reinterpret_cast<double*>(base);
  s.wq = s.spos + 3 * L;
  s.ws = s.wq + L;
  s.orig = reinterpret_cast<int32_t*>(s.ws + L);
  char* after = reinterpret_cast<char*>(s.orig + L);
  const uintptr_t misalign = reinterpret_cast<uintptr_t>(after) & 7u;
  if (misalign != 0) after += 8 - misalign;
  s.g = with_g ? reinterpret_cast<double*>(after) : nullptr;
  return s;
}

// ---------------------------------------------------------------------------
// Single-image fast path (one periodic shift per leaf rectangle).
//
// `mic_component_fast` costs a multiply, a round-to-integer and an FMA *per
// axis per pair*.  A leaf rectangle spans a small box, so for most rectangles
// one periodic image serves every pair in it: the interval of raw differences
// [qlo - shi, qhi - slo] fits inside a single image cell on all three axes.
// When that holds the staged source leaf is shifted once and the inner loop
// collapses to plain subtractions.  Measured on the AbacusSummit LRG linear
// grid (leaf 128, 140G candidate pairs): the per-pair wrap is ~39% of the
// forward kernel (7.77 s with it, 4.76 s with the wrap removed entirely).
//
// The test is conservative: it uses the *exact* coordinate ranges of the two
// leaves, not the tree node bounds, so a rectangle that passes cannot contain
// a pair whose minimum image differs from the chosen one.  Rectangles that
// fail fall back to the per-pair form, which is bit-identical to the shifted
// arithmetic (both compute `d - m * L` with `m * L` rounded once).
// ---------------------------------------------------------------------------

// Block-wide min/max of six values (lo[k], hi[k]); `scratch` must hold
// 12 * nwarps + 12 doubles.  blockDim.x is a multiple of 32 at every call.
__device__ inline void block_minmax6(double* lo, double* hi, double* scratch) {
  const unsigned mask = 0xffffffffu;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int nwarps = (blockDim.x + 31) >> 5;
  for (int off = 16; off > 0; off >>= 1) {
    for (int k = 0; k < 6; ++k) {
      lo[k] = fmin(lo[k], __shfl_xor_sync(mask, lo[k], off));
      hi[k] = fmax(hi[k], __shfl_xor_sync(mask, hi[k], off));
    }
  }
  if (lane == 0) {
    for (int k = 0; k < 6; ++k) {
      scratch[wid * 6 + k] = lo[k];
      scratch[(nwarps + wid) * 6 + k] = hi[k];
    }
  }
  __syncthreads();
  if (wid == 0) {
    for (int k = 0; k < 6; ++k) {
      lo[k] = (lane < nwarps) ? scratch[lane * 6 + k] : DBL_MAX;
      hi[k] = (lane < nwarps) ? scratch[(nwarps + lane) * 6 + k] : -DBL_MAX;
    }
    for (int off = 16; off > 0; off >>= 1) {
      for (int k = 0; k < 6; ++k) {
        lo[k] = fmin(lo[k], __shfl_xor_sync(mask, lo[k], off));
        hi[k] = fmax(hi[k], __shfl_xor_sync(mask, hi[k], off));
      }
    }
    if (lane == 0) {
      for (int k = 0; k < 6; ++k) {
        scratch[12 * nwarps + k] = lo[k];
        scratch[12 * nwarps + 6 + k] = hi[k];
      }
    }
  }
  __syncthreads();
  for (int k = 0; k < 6; ++k) {
    lo[k] = scratch[12 * nwarps + k];
    hi[k] = scratch[12 * nwarps + 6 + k];
  }
}

// Fill `shift[3]` with the one image vector that serves the whole rectangle,
// or return false when no single image does.  `lo`/`hi` hold the query ranges
// in [0,3) and the source ranges in [3,6), as produced by `block_minmax6`.
__device__ inline bool leaf_image(double* shift, const double* lo,
                                  const double* hi, const double* boxsize) {
  for (int k = 0; k < 3; ++k) {
    const double L = boxsize[k];
    if (L <= 0.0) {
      shift[k] = 0.0;
      continue;
    }
    const double dlo = lo[k] - hi[3 + k];
    const double dhi = hi[k] - lo[3 + k];
    const double m = rint(0.5 * (dlo + dhi) / L);
    if (dlo < (m - 0.5) * L || dhi >= (m + 0.5) * L) return false;
    shift[k] = m * L;
  }
  return true;
}

// Smallest leaf rectangle (in pairs) for which the single-image machinery pays
// for itself.  `block_minmax6` is ~120 shuffle instructions plus two barriers
// per block, i.e. roughly the cost of a dozen FP64 pair evaluations spread over
// the block; below about one image test per 32 pairs per thread the plain loop
// wins even though it re-rounds every pair.  Measured: ungated, leaf 32 (1024
// pairs/block) lost ~20% on the uniform-box N=1e5/3e5 benchmarks, while leaf 64
// (4096) and leaf 128 (16384) gained 1.13x and 1.40x on the real catalogue.
constexpr int kImageGatePairs = 2048;

// Forward bin loop: one block owns one leaf rectangle.  The source leaf is
// staged in shared memory; each thread owns a query particle and accumulates
// into a shared histogram before a single global atomic flush per bin.
// `Uniform` selects the single-image arithmetic (the source leaf has already
// been shifted by the caller) versus the per-pair minimum image.
template <typename T, typename C, bool Uniform>
__device__ __forceinline__ void forward_pairs(
    const RangeItem& item, const T* __restrict__ qpos,
    const T* __restrict__ spos, const C* __restrict__ centers,
    const T* __restrict__ wq, const T* __restrict__ ws,
    const int32_t* __restrict__ orig, const int32_t* __restrict__ orig_s,
    const int32_t* __restrict__ splits_q,
    const int32_t* __restrict__ splits_s,
    const int32_t* __restrict__ ells, const C* __restrict__ edges2,
    const SharedLeaf& sh, double* sh_hist, T* __restrict__ g_hist,
    int s_count, bool use_shared, const Params& p, const double inv_box[3],
    double r_max2) {
  for (int64_t i = item.q0 + threadIdx.x; i < item.q1; i += blockDim.x) {
    const T* qi = qpos + 3 * i;
    const double a_i = static_cast<double>(wq[i]);
    const int orig_i = orig[i];
    // Unordered self-pairs are counted with i < j, so the source index can
    // start past the diagonal instead of walking it (the CPU mirror already
    // does this): for a leaf pair that overlaps itself this halves the number
    // of loop iterations.
    int t_begin = 0;
    if (p.self_query && p.unique_pairs && i >= item.s0)
      t_begin = static_cast<int>(i - item.s0 + 1);
    for (int t = t_begin; t < s_count; ++t) {
      const int64_t j = item.s0 + t;
      if (p.self_query && !p.unique_pairs && j == i) continue;
      const int32_t orig_j = use_shared ? sh.orig[t] : orig_s[j];
      // Sharded self-correlation (Phase 2): query and source are two *different*
      // trees over the same catalogue, so `unique` is a cross walk whose
      // unordered rule must use the global input indices rather than local
      // sorted positions.  The sharded caller lays out the source as the
      // suffix starting at the query shard, so both `orig` arrays share the
      // same origin and their local values compare correctly.
      if (!p.self_query && p.unique_pairs && orig_i >= orig_j) continue;
      const T* sj = spos + 3 * j;
      const double sx = use_shared ? sh.spos[3 * t + 0]
                                   : static_cast<double>(sj[0]);
      const double sy = use_shared ? sh.spos[3 * t + 1]
                                   : static_cast<double>(sj[1]);
      const double sz = use_shared ? sh.spos[3 * t + 2]
                                   : static_cast<double>(sj[2]);
      double d[3];
      if (Uniform) {
        d[0] = static_cast<double>(qi[0]) - sx;
        d[1] = static_cast<double>(qi[1]) - sy;
        d[2] = static_cast<double>(qi[2]) - sz;
      } else {
        d[0] = jzradius::mic_component_fast(static_cast<double>(qi[0]) - sx,
                                            p.boxsize[0], inv_box[0]);
        d[1] = jzradius::mic_component_fast(static_cast<double>(qi[1]) - sy,
                                           p.boxsize[1], inv_box[1]);
        d[2] = jzradius::mic_component_fast(static_cast<double>(qi[2]) - sz,
                                           p.boxsize[2], inv_box[2]);
      }
      const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
      if (r2 > r_max2) continue;
      const double dist = sqrt(r2 + p.eps);
      if (dist < p.r_safe) continue;
      if (p.sattrs != 0) {
        const double qraw[3] = {static_cast<double>(qi[0]),
                                static_cast<double>(qi[1]),
                                static_cast<double>(qi[2])};
        const double sraw[3] = {sx, sy, sz};
        if (!jzradius::pair_selected(p, sqrt(r2), qraw, sraw)) continue;
      }

      // The width-scaled gaussian is truncated to the requested binning range
      // (cucount soft_pad=0 / pyfcfc semantics): a pair below the first edge is
      // outside every bin.
      if (p.mode == jzradius::kModeGaussian &&
          dist < static_cast<double>(centers[0])) {
        continue;
      }

      // Role order.  `unique` counts each unordered pair once, and the roles
      // follow the *input* index order (D010), not the tree order.  The
      // backward pass already assigns its cotangents with that rule, so the
      // forward has to use the same orientation or the value depends on the
      // tree permutation whenever wq != ws.  Flipping `d` and swapping the two
      // positions keeps the pair geometry canonical (query = smaller input
      // index); the distance is unchanged.
      double wq_sel = a_i;
      double ws_sel = use_shared ? sh.ws[t] : static_cast<double>(ws[j]);
      double qv[3] = {static_cast<double>(qi[0]),
                      static_cast<double>(qi[1]),
                      static_cast<double>(qi[2])};
      double sv[3] = {sx, sy, sz};
      int64_t sq_lab = p.n_splits > 0 ? splits_q[i] : 0;
      int64_t ss_lab = p.n_splits > 0 ? splits_s[j] : 0;
      if (p.self_query && p.unique_pairs && orig_i > orig_j) {
        wq_sel = use_shared ? sh.wq[t] : static_cast<double>(wq[j]);
        ws_sel = static_cast<double>(ws[i]);
        const int64_t stmp = sq_lab;
        sq_lab = ss_lab;
        ss_lab = stmp;
        for (int k = 0; k < 3; ++k) {
          d[k] = -d[k];
          const double tmp = qv[k];
          qv[k] = sv[k];
          sv[k] = tmp;
        }
      }
      const double a = wq_sel * ws_sel;
      if (p.n_splits > 0) {
        jzradius::forward_pair_split_dispatch<T, T, C>(
            dist, d, qv, sv, sq_lab, ss_lab, centers, edges2, ells, p, a,
            g_hist);
        if (p.self_query && p.unique_pairs) {
          const double dd1[3] = {-d[0], -d[1], -d[2]};
          jzradius::forward_pair_split_dispatch<T, T, C>(
              dist, dd1, sv, qv, ss_lab, sq_lab, centers, edges2, ells, p, a,
              g_hist);
        }
        continue;
      }
      if (p.mode == jzradius::kModeHard) {
        const bool sym = p.unique_pairs;
        if (p.rp_pi) {
          jzradius::accumulate_pair_forward_rp_pi<T>(
              dist, d, qv, sv, centers, p.n_bins, edges2, p.n_bins2, p.los,
              a, p.pair_scale, sh_hist, sym);
        } else if (p.s_mu) {
          if (p.ell_max > 0 || p.n_ells > 1) {
            jzradius::accumulate_pair_forward_s_mu_multi<T>(
                dist, d, qv, sv, centers, p.n_bins, edges2, p.n_bins2, p.los,
                ells, p.n_ells, p.ell_max, a, p.pair_scale, sh_hist, sym);
          } else {
            jzradius::accumulate_pair_forward_s_mu<T>(
                dist, d, qv, sv, centers, p.n_bins, edges2, p.n_bins2, p.los,
                a, p.pair_scale, sh_hist, sym);
          }
        } else if (p.k_axis) {
          jzradius::accumulate_pair_forward_k_multi<T>(
              dist, d, qv, sv, centers, p.n_bins, edges2, p.n_bins2, p.los,
              ells, p.n_ells, p.ell_max, a, p.pair_scale, sh_hist, sym);
        } else if (p.ell_max == 0 && p.n_ells <= 1) {
          const int b = jzradius::hard_bin(dist, centers, p.n_bins);
          if (b >= 0) atomicAdd(&sh_hist[b], a * p.pair_scale);
        } else {
          jzradius::accumulate_pair_forward_multi<T>(
              dist, d, qv, sv, centers, p.n_bins, p.los, ells, p.n_ells,
              p.ell_max, a, p.pair_scale, sh_hist, sym);
        }
        continue;
      }
      if (p.rp_pi && p.mode != jzradius::kModeHard) {
        jzradius::accumulate_pair_forward_soft_rp_pi<T>(
            dist, d, qv, sv, centers, p.n_bins, edges2, p.n_bins2, p.los,
            p.temperature, p.soft_alpha, p.mode, p.soft_axes, a, p.pair_scale,
            sh_hist, p.unique_pairs);
        continue;
      }
      if (p.soft_theta) {
        jzradius::accumulate_pair_forward_soft_theta<T>(
            dist, edges2, p.n_bins, p.temperature, p.soft_alpha, p.mode, a,
            p.pair_scale, sh_hist);
        continue;
      }
      if (p.ell_max > 0 || p.n_ells > 1) {
        jzradius::accumulate_pair_forward_soft_multi<T>(
            dist, d, qv, sv, centers, p.n_bins, p.temperature, p.soft_alpha,
            p.mode, p.los, ells, p.n_ells, p.ell_max, a, p.pair_scale, sh_hist,
            p.unique_pairs);
        continue;
      }
      const jzradius::PairNorm norm = jzradius::pair_norm(
          dist, centers, p.n_bins, p.temperature, p.soft_alpha, p.mode);
      if (p.mode == jzradius::kModeGaussian) {
        // Expand from the peak and drop taps below kGaussianCutoff.
        const int k = jzradius::hard_bin(dist, centers, p.n_bins);
        if (k < 0) continue;
        for (int b = k; b >= 0; --b) {
          double center, inv2sig2, log_norm;
          jzradius::bin_geometry(p.mode, centers, b, p.temperature,
                                 p.soft_alpha, &center, &inv2sig2, &log_norm);
          const double w = jzradius::bin_weight(dist, center, inv2sig2,
                                                log_norm, norm);
          if (w < jzradius::kGaussianCutoff) break;
          atomicAdd(&sh_hist[b], a * w * p.pair_scale);
        }
        for (int b = k + 1; b < p.n_bins; ++b) {
          double center, inv2sig2, log_norm;
          jzradius::bin_geometry(p.mode, centers, b, p.temperature,
                                 p.soft_alpha, &center, &inv2sig2, &log_norm);
          const double w = jzradius::bin_weight(dist, center, inv2sig2,
                                                log_norm, norm);
          if (w < jzradius::kGaussianCutoff) break;
          atomicAdd(&sh_hist[b], a * w * p.pair_scale);
        }
        continue;
      }
      for (int b = 0; b < p.n_bins; ++b) {
        double center, inv2sig2, log_norm;
        jzradius::bin_geometry(p.mode, centers, b, p.temperature,
                               p.soft_alpha, &center, &inv2sig2, &log_norm);
        const double w = jzradius::bin_weight(dist, center, inv2sig2,
                                              log_norm, norm) *
                         p.pair_scale;
        atomicAdd(&sh_hist[b], a * w);
      }
    }
  }
}

// Backward VJP loop with the same shared source-leaf staging and the same
// single-image fast path as the forward (see `leaf_image`).  The output
// cotangent is staged once per block; position and weight cotangents keep
// their global atomics (cross-leaf, so a block-local reduction would need a
// separate mapping).
template <typename T, typename C, bool Uniform>
__device__ __forceinline__ void backward_pairs(
    const RangeItem& item, const T* __restrict__ qpos,
    const T* __restrict__ spos, const C* __restrict__ centers,
    const T* __restrict__ wq, const T* __restrict__ ws,
    const int32_t* __restrict__ orig, const int32_t* __restrict__ orig_s,
    const int32_t* __restrict__ splits_q,
    const int32_t* __restrict__ splits_s,
    const int32_t* __restrict__ ells, const C* __restrict__ edges2,
    const SharedLeaf& sh, const T* __restrict__ g_global, int s_count,
    bool use_shared, const Params& p, const double inv_box[3],
    double r_max2, T* __restrict__ gpos_q,
    T* __restrict__ gpos_s, T* __restrict__ gwq, T* __restrict__ gws) {
  for (int64_t i = item.q0 + threadIdx.x; i < item.q1; i += blockDim.x) {
    const T* qi = qpos + 3 * i;
    const double wq_i = static_cast<double>(wq[i]);
    const double ws_i = static_cast<double>(ws[i]);
    const int orig_i = orig[i];
    for (int t = 0; t < s_count; ++t) {
      const int64_t j = item.s0 + t;
      if (p.self_query && (j == i || (p.unique_pairs && j <= i))) continue;
      const int32_t orig_j = use_shared ? sh.orig[t] : orig_s[j];
      // Sharded self-correlation: cross walk with a global-index unordered
      // rule (see forward_kernel_bins).
      if (!p.self_query && p.unique_pairs && orig_i >= orig_j) continue;
      const T* sj = spos + 3 * j;
      const double sx = use_shared ? sh.spos[3 * t + 0]
                                   : static_cast<double>(sj[0]);
      const double sy = use_shared ? sh.spos[3 * t + 1]
                                   : static_cast<double>(sj[1]);
      const double sz = use_shared ? sh.spos[3 * t + 2]
                                   : static_cast<double>(sj[2]);
      double d[3];
      if (Uniform) {
        d[0] = static_cast<double>(qi[0]) - sx;
        d[1] = static_cast<double>(qi[1]) - sy;
        d[2] = static_cast<double>(qi[2]) - sz;
      } else {
        // Per-pair minimum image: division-free and bit-identical to the
        // shifted form above (see `mic_component_fast`).
        d[0] = jzradius::mic_component_fast(static_cast<double>(qi[0]) - sx,
                                            p.boxsize[0], inv_box[0]);
        d[1] = jzradius::mic_component_fast(static_cast<double>(qi[1]) - sy,
                                           p.boxsize[1], inv_box[1]);
        d[2] = jzradius::mic_component_fast(static_cast<double>(qi[2]) - sz,
                                           p.boxsize[2], inv_box[2]);
      }
      const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
      if (r2 > r_max2) continue;
      const double dist = sqrt(r2 + p.eps);
      if (dist < p.r_safe) continue;
      if (p.sattrs != 0) {
        const double qraw[3] = {static_cast<double>(qi[0]),
                                static_cast<double>(qi[1]),
                                static_cast<double>(qi[2])};
        const double sraw[3] = {sx, sy, sz};
        if (!jzradius::pair_selected(p, sqrt(r2), qraw, sraw)) continue;
      }

      double a_val = 0.0, b_val = 0.0, c_val = 0.0;
      double wq_sel = wq_i;
      double ws_sel = use_shared ? sh.ws[t] : static_cast<double>(ws[j]);
      int64_t wi = i, wj = j;
      int64_t sq_lab = p.n_splits > 0 ? splits_q[i] : 0;
      int64_t ss_lab = p.n_splits > 0 ? splits_s[j] : 0;
      if (p.self_query && p.unique_pairs &&
          orig_i > orig_j) {
        wq_sel = use_shared ? sh.wq[t] : static_cast<double>(wq[j]);
        ws_sel = ws_i;
        wi = j;
        wj = i;
        const int64_t stmp = sq_lab;
        sq_lab = ss_lab;
        ss_lab = stmp;
        // Roles are now (query = j, source = i); flip d to stay q_wi - s_wj.
        for (int k = 0; k < 3; ++k) d[k] = -d[k];
      }
      if (p.n_splits > 0) {
        double qv[3], sv[3];
        for (int k = 0; k < 3; ++k) {
          qv[k] = static_cast<double>(qpos[3 * wi + k]);
          sv[k] = static_cast<double>(spos[3 * wj + k]);
        }
        jzradius::backward_pair_split_dispatch<T, T, C>(
            dist, d, qv, sv, sq_lab, ss_lab, centers, edges2, ells, p,
            wq_sel, ws_sel, g_global, gpos_q + 3 * wi, gpos_s + 3 * wj,
            gwq + wi, gws + wj);
        if (p.self_query && p.unique_pairs) {
          const double d1[3] = {-d[0], -d[1], -d[2]};
          jzradius::backward_pair_split_dispatch<T, T, C>(
              dist, d1, sv, qv, ss_lab, sq_lab, centers, edges2, ells, p,
              ws_sel, wq_sel, g_global, gpos_s + 3 * wj, gpos_q + 3 * wi,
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
        // Note: template arguments are deliberately only <T>; nvcc fails to
        // instantiate this call when TC/TG are given explicitly.
        jzradius::accumulate_pair_backward_rp_pi<T>(
            dist, d, qv, sv, centers, p.n_bins, edges2, p.n_bins2, p.los,
            wq_sel, ws_sel, p.pair_scale, sh.g, gwq + wi, gws + wj,
            p.unique_pairs);
        continue;
      }
      if (p.mode == jzradius::kModeHard && p.s_mu) {
        double qv[3], sv[3];
        for (int k = 0; k < 3; ++k) {
          qv[k] = static_cast<double>(qpos[3 * wi + k]);
          sv[k] = static_cast<double>(spos[3 * wj + k]);
        }
        if (p.ell_max > 0 || p.n_ells > 1) {
          jzradius::accumulate_pair_backward_s_mu_multi<T>(
              dist, d, qv, sv, centers, p.n_bins, edges2, p.n_bins2, p.los,
              ells, p.n_ells, p.ell_max, wq_sel, ws_sel, p.pair_scale, sh.g,
              gwq + wi, gws + wj, p.unique_pairs);
        } else {
          jzradius::accumulate_pair_backward_s_mu<T>(
              dist, d, qv, sv, centers, p.n_bins, edges2, p.n_bins2, p.los,
              wq_sel, ws_sel, p.pair_scale, sh.g, gwq + wi, gws + wj,
              p.unique_pairs);
        }
        continue;
      }
      if (p.mode == jzradius::kModeHard && p.k_axis) {
        double qv[3], sv[3];
        for (int k = 0; k < 3; ++k) {
          qv[k] = static_cast<double>(qpos[3 * wi + k]);
          sv[k] = static_cast<double>(spos[3 * wj + k]);
        }
        jzradius::accumulate_pair_backward_k_multi<T>(
            dist, d, qv, sv, centers, p.n_bins, edges2, p.n_bins2, p.los,
            ells, p.n_ells, p.ell_max, wq_sel, ws_sel, p.pair_scale, sh.g,
            gwq + wi, gws + wj, gpos_q + 3 * wi, gpos_s + 3 * wj,
            p.unique_pairs);
        continue;
      }
      if (p.rp_pi && p.mode != jzradius::kModeHard) {
        double qv[3], sv[3];
        for (int k = 0; k < 3; ++k) {
          qv[k] = static_cast<double>(qpos[3 * wi + k]);
          sv[k] = static_cast<double>(spos[3 * wj + k]);
        }
        jzradius::accumulate_pair_backward_soft_rp_pi<T>(
            dist, d, qv, sv, centers, p.n_bins, edges2, p.n_bins2, p.los,
            p.temperature, p.soft_alpha, p.mode, p.soft_axes, wq_sel, ws_sel,
            p.pair_scale, sh.g, gpos_q + 3 * wi, gpos_s + 3 * wj, gwq + wi,
            gws + wj, p.unique_pairs);
        continue;
      }
      if (p.soft_theta) {
        jzradius::accumulate_pair_backward_soft_theta<T>(
            dist, d, edges2, p.n_bins, p.temperature, p.soft_alpha, p.mode,
            wq_sel, ws_sel, p.pair_scale, sh.g, gpos_q + 3 * wi,
            gpos_s + 3 * wj, gwq + wi, gws + wj);
        continue;
      }
      if (p.mode == jzradius::kModeHard &&
          (p.ell_max > 0 || p.n_ells > 1)) {
        double qv[3], sv[3];
        for (int k = 0; k < 3; ++k) {
          qv[k] = static_cast<double>(qpos[3 * wi + k]);
          sv[k] = static_cast<double>(spos[3 * wj + k]);
        }
        jzradius::accumulate_pair_backward_multi<T>(
            dist, d, qv, sv, centers, p.n_bins, p.los,
            ells, p.n_ells, p.ell_max, wq_sel, ws_sel, p.pair_scale, sh.g,
            gpos_q + 3 * wi, gpos_s + 3 * wj, gwq + wi, gws + wj,
            p.unique_pairs);
        continue;
      }
      if (p.ell_max > 0 || p.n_ells > 1) {
        double qv[3], sv[3];
        for (int k = 0; k < 3; ++k) {
          qv[k] = static_cast<double>(qpos[3 * wi + k]);
          sv[k] = static_cast<double>(spos[3 * wj + k]);
        }
        jzradius::accumulate_pair_backward_soft_multi<T>(
            dist, d, qv, sv, centers, p.n_bins, p.temperature, p.soft_alpha,
            p.mode, p.los, ells, p.n_ells, p.ell_max, wq_sel, ws_sel,
            p.pair_scale, sh.g, gpos_q + 3 * wi, gpos_s + 3 * wj, gwq + wi,
            gws + wj, p.unique_pairs);
        continue;
      }
      jzradius::pair_statistics<double>(dist, centers, p.n_bins, p.temperature,
                                        p.soft_alpha, p.mode, sh.g, &a_val, &b_val, &c_val,
                                        nullptr, nullptr);
      const double dL_dr =
          (p.mode == jzradius::kModeSoftmax) ? (c_val - a_val * b_val) : c_val;
      const double s = p.pair_scale * wq_sel * ws_sel * dL_dr / dist;
      for (int k = 0; k < 3; ++k) {
        const T inc = static_cast<T>(s * d[k]);
        atomicAdd(&gpos_q[3 * wi + k], inc);
        atomicAdd(&gpos_s[3 * wj + k], -inc);
      }
      atomicAdd(&gwq[wi], static_cast<T>(p.pair_scale * ws_sel * a_val));
      atomicAdd(&gws[wj], static_cast<T>(p.pair_scale * wq_sel * a_val));
    }
  }
}



template <typename T, typename C>
struct ForwardLeafArgs {
  const T* qpos;
  const T* spos;
  const C* centers;
  const T* wq;
  const T* ws;
  const int32_t* orig;
  const int32_t* orig_s;
  const int32_t* splits_q;
  const int32_t* splits_s;
  const int32_t* ells;
  const C* edges2;
  Params p;
  T* hist;
};

template <typename T, typename C>
__device__ __forceinline__ void forward_leaf_item(
    const PackedWorkItem& raw, const ForwardLeafArgs<T, C>& a,
    char* smem_raw, double* img_scratch) {
  const Params& p = a.p;
  const T* qpos = a.qpos;
  const T* spos = a.spos;
  const C* centers = a.centers;
  const T* wq = a.wq;
  const T* ws = a.ws;
  const int32_t* orig = a.orig;
  const int32_t* orig_s = a.orig_s;
  const int32_t* splits_q = a.splits_q;
  const int32_t* splits_s = a.splits_s;
  const int32_t* ells = a.ells;
  const C* edges2 = a.edges2;
  T* hist = a.hist;
  RangeItem item;
  if (!decode_work_item(raw,
                        p.work_bits, &item)) {
    return;
  }
  // An empty rectangle has no pairs and no coordinate ranges to reduce, so
  // leave before any block collective (every thread of the block sees the
  // same item, so this return is block-uniform).
  if (item.q1 <= item.q0 || item.s1 <= item.s0) return;
  const int L = p.max_leaf_size;
  const int s_count = static_cast<int>(item.s1 - item.s0);
  const bool use_shared = (L > 0) && (s_count <= L);
  const SharedLeaf sh = shared_leaf(smem_raw, L, p.n_bins, false);
  // shared_leaf did not reserve the histogram; place it after the aligned
  // integer block.  For with_g=false, sh.g points at the same address.
  char* hist_raw = reinterpret_cast<char*>(sh.orig + L);
  const uintptr_t hist_misalign =
      reinterpret_cast<uintptr_t>(hist_raw) & 7u;
  if (hist_misalign != 0) hist_raw += 8 - hist_misalign;
  double* sh_hist = reinterpret_cast<double*>(hist_raw);

  // Leaf coordinate ranges, gathered while staging: [0,3) query, [3,6) source.
  const int q_count = static_cast<int>(item.q1 - item.q0);
  const bool try_image = use_shared && q_count * s_count >= kImageGatePairs;
  bool uniform = false;
  double shift[3] = {0.0, 0.0, 0.0};
  double lo[6], hi[6];
  for (int k = 0; k < 3; ++k) {
    lo[k] = DBL_MAX;
    hi[k] = -DBL_MAX;
    lo[3 + k] = DBL_MAX;
    hi[3 + k] = -DBL_MAX;
  }
  if (use_shared) {
    for (int t = threadIdx.x; t < s_count; t += blockDim.x) {
      const int64_t j = item.s0 + t;
      const double sx = static_cast<double>(spos[3 * j + 0]);
      const double sy = static_cast<double>(spos[3 * j + 1]);
      const double sz = static_cast<double>(spos[3 * j + 2]);
      sh.spos[3 * t + 0] = sx;
      sh.spos[3 * t + 1] = sy;
      sh.spos[3 * t + 2] = sz;
      sh.wq[t] = static_cast<double>(wq[j]);
      sh.ws[t] = static_cast<double>(ws[j]);
      sh.orig[t] = orig_s[j];
      if (try_image) {
        lo[3] = fmin(lo[3], sx);
        hi[3] = fmax(hi[3], sx);
        lo[4] = fmin(lo[4], sy);
        hi[4] = fmax(hi[4], sy);
        lo[5] = fmin(lo[5], sz);
        hi[5] = fmax(hi[5], sz);
      }
    }
  }
  if (try_image) {
    for (int64_t i = item.q0 + threadIdx.x; i < item.q1; i += blockDim.x) {
      const T* qi = qpos + 3 * i;
      const double qx = static_cast<double>(qi[0]);
      const double qy = static_cast<double>(qi[1]);
      const double qz = static_cast<double>(qi[2]);
      lo[0] = fmin(lo[0], qx);
      hi[0] = fmax(hi[0], qx);
      lo[1] = fmin(lo[1], qy);
      hi[1] = fmax(hi[1], qy);
      lo[2] = fmin(lo[2], qz);
      hi[2] = fmax(hi[2], qz);
    }
    block_minmax6(lo, hi, img_scratch);
    uniform = leaf_image(shift, lo, hi, p.boxsize);
  }
  if (uniform) {
    // Fold the image into the staged leaf: one shared write per source
    // coordinate instead of a round-and-FMA per pair coordinate.
    for (int t = threadIdx.x; t < s_count; t += blockDim.x) {
      sh.spos[3 * t + 0] += shift[0];
      sh.spos[3 * t + 1] += shift[1];
      sh.spos[3 * t + 2] += shift[2];
    }
  }
  // A local line of sight (firstpoint/endpoint/midpoint) is measured from the
  // *stored* positions, so the folded leaf above cannot be used: the image
  // shift would rotate the source away from cucount's convention.
  if (p.rp_pi || p.n_ells > 1 || p.ell_max > 0) {
    if (p.los == jzradius::kLosFirstPoint ||
        p.los == jzradius::kLosEndpoint ||
        p.los == jzradius::kLosMidpoint) {
      uniform = false;
    }
  }
  const int n_cells = jzradius::hist_cells(p);
  for (int b = threadIdx.x; b < n_cells; b += blockDim.x) {
    sh_hist[b] = 0.0;
  }
  __syncthreads();

  const double inv_box[3] = {
      p.boxsize[0] > 0.0 ? 1.0 / p.boxsize[0] : 0.0,
      p.boxsize[1] > 0.0 ? 1.0 / p.boxsize[1] : 0.0,
      p.boxsize[2] > 0.0 ? 1.0 / p.boxsize[2] : 0.0};
  const double r_max2 = p.r_max * p.r_max;
  if (uniform) {
    forward_pairs<T, C, true>(item, qpos, spos, centers, wq, ws, orig, orig_s,
                              splits_q, splits_s, ells, edges2, sh, sh_hist,
                              hist, s_count, use_shared, p, inv_box, r_max2);
  } else {
    forward_pairs<T, C, false>(item, qpos, spos, centers, wq, ws, orig, orig_s,
                               splits_q, splits_s, ells, edges2, sh, sh_hist,
                               hist, s_count, use_shared, p, inv_box, r_max2);
  }
  __syncthreads();
  for (int b = threadIdx.x; b < n_cells; b += blockDim.x) {
    if (sh_hist[b] != 0.0) atomicAdd(&hist[b], static_cast<T>(sh_hist[b]));
  }
  __syncthreads();
}

template <typename T, typename C>
struct BackwardLeafArgs {
  const T* qpos;
  const T* spos;
  const C* centers;
  const T* wq;
  const T* ws;
  const int32_t* orig;
  const int32_t* orig_s;
  const int32_t* splits_q;
  const int32_t* splits_s;
  const int32_t* ells;
  const C* edges2;
  const T* g;
  Params p;
  T* gpos_q;
  T* gpos_s;
  T* gwq;
  T* gws;
};

template <typename T, typename C>
__device__ __forceinline__ void backward_leaf_item(
    const PackedWorkItem& raw, const BackwardLeafArgs<T, C>& a,
    char* smem_raw, double* img_scratch) {
  const Params& p = a.p;
  const T* qpos = a.qpos;
  const T* spos = a.spos;
  const C* centers = a.centers;
  const T* wq = a.wq;
  const T* ws = a.ws;
  const int32_t* orig = a.orig;
  const int32_t* orig_s = a.orig_s;
  const int32_t* splits_q = a.splits_q;
  const int32_t* splits_s = a.splits_s;
  const int32_t* ells = a.ells;
  const C* edges2 = a.edges2;
  const T* g = a.g;
  T* gpos_q = a.gpos_q;
  T* gpos_s = a.gpos_s;
  T* gwq = a.gwq;
  T* gws = a.gws;
  RangeItem item;
  if (!decode_work_item(raw,
                        p.work_bits, &item)) {
    return;
  }
  if (item.q1 <= item.q0 || item.s1 <= item.s0) return;
  const int L = p.max_leaf_size;
  const int s_count = static_cast<int>(item.s1 - item.s0);
  const bool use_shared = (L > 0) && (s_count <= L);
  const SharedLeaf sh = shared_leaf(smem_raw, L, p.n_bins, true);

  const int q_count = static_cast<int>(item.q1 - item.q0);
  const bool try_image = use_shared && q_count * s_count >= kImageGatePairs;
  bool uniform = false;
  double shift[3] = {0.0, 0.0, 0.0};
  double lo[6], hi[6];
  for (int k = 0; k < 3; ++k) {
    lo[k] = DBL_MAX;
    hi[k] = -DBL_MAX;
    lo[3 + k] = DBL_MAX;
    hi[3 + k] = -DBL_MAX;
  }
  if (use_shared) {
    for (int t = threadIdx.x; t < s_count; t += blockDim.x) {
      const int64_t j = item.s0 + t;
      const double sx = static_cast<double>(spos[3 * j + 0]);
      const double sy = static_cast<double>(spos[3 * j + 1]);
      const double sz = static_cast<double>(spos[3 * j + 2]);
      sh.spos[3 * t + 0] = sx;
      sh.spos[3 * t + 1] = sy;
      sh.spos[3 * t + 2] = sz;
      sh.wq[t] = static_cast<double>(wq[j]);
      sh.ws[t] = static_cast<double>(ws[j]);
      sh.orig[t] = orig_s[j];
      if (try_image) {
        lo[3] = fmin(lo[3], sx);
        hi[3] = fmax(hi[3], sx);
        lo[4] = fmin(lo[4], sy);
        hi[4] = fmax(hi[4], sy);
        lo[5] = fmin(lo[5], sz);
        hi[5] = fmax(hi[5], sz);
      }
    }
  }
  if (try_image) {
    for (int64_t i = item.q0 + threadIdx.x; i < item.q1; i += blockDim.x) {
      const T* qi = qpos + 3 * i;
      const double qx = static_cast<double>(qi[0]);
      const double qy = static_cast<double>(qi[1]);
      const double qz = static_cast<double>(qi[2]);
      lo[0] = fmin(lo[0], qx);
      hi[0] = fmax(hi[0], qx);
      lo[1] = fmin(lo[1], qy);
      hi[1] = fmax(hi[1], qy);
      lo[2] = fmin(lo[2], qz);
      hi[2] = fmax(hi[2], qz);
    }
    block_minmax6(lo, hi, img_scratch);
    uniform = leaf_image(shift, lo, hi, p.boxsize);
  }
  if (uniform) {
    for (int t = threadIdx.x; t < s_count; t += blockDim.x) {
      sh.spos[3 * t + 0] += shift[0];
      sh.spos[3 * t + 1] += shift[1];
      sh.spos[3 * t + 2] += shift[2];
    }
  }
  if (p.rp_pi || p.n_ells > 1 || p.ell_max > 0) {
    if (p.los == jzradius::kLosFirstPoint ||
        p.los == jzradius::kLosEndpoint ||
        p.los == jzradius::kLosMidpoint) {
      uniform = false;
    }
  }
  const int n_cells = jzradius::hist_cells(p);
  for (int b = threadIdx.x; b < n_cells; b += blockDim.x) {
    sh.g[b] = static_cast<double>(g[b]);
  }
  __syncthreads();

  const double inv_box[3] = {
      p.boxsize[0] > 0.0 ? 1.0 / p.boxsize[0] : 0.0,
      p.boxsize[1] > 0.0 ? 1.0 / p.boxsize[1] : 0.0,
      p.boxsize[2] > 0.0 ? 1.0 / p.boxsize[2] : 0.0};
  const double r_max2 = p.r_max * p.r_max;
  if (uniform) {
    backward_pairs<T, C, true>(item, qpos, spos, centers, wq, ws, orig, orig_s,
                               splits_q, splits_s, ells, edges2, sh, g,
                               s_count, use_shared, p, inv_box, r_max2,
                               gpos_q, gpos_s, gwq, gws);
  } else {
    backward_pairs<T, C, false>(item, qpos, spos, centers, wq, ws, orig, orig_s,
                                splits_q, splits_s, ells, edges2, sh, g,
                                s_count, use_shared, p, inv_box, r_max2,
                                gpos_q, gpos_s, gwq, gws);
  }
  __syncthreads();
}

}  // namespace jzradius_leaf
