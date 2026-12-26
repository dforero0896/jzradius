// Single-op plane-native dual-tree traversal (`jzradius_traverse`).
//
// One typed-XLA-FFI call performs the complete walk:
//   1. materialise canonical node arrays (start/count/left/right/lo/hi) from
//      jztree's packed planes, on the device;
//   2. bottom-up conservative AABB pass (leaves from particles, parents from
//      children);
//   3. BFS over planes with prefix-sum compaction of the frontier and of the
//      interaction list (deterministic order, no atomic appends);
//   4. report `n_work` on the device so the histogram kernels can skip the
//      unused tail of the padded interaction list.
//
// The plane iteration lives here in C++, not in Python (PLAN_ADDENDUM Rev 3,
// G1).  Frontier size, emit count, work base, overflow and the step count are
// device scalars: the level loop issues kernels back-to-back and never reads a
// counter on the host.  The final `counts` vector is written by a kernel.
#include <cuda_runtime.h>

#include <vector>

#include "xla/ffi/api/ffi.h"
#include "jzradius_traverse.cuh"
#include "jzradius_leaf.cuh"

namespace ffi = xla::ffi;

using jzradius::NodeArrays;
using jzradius::Params;
using jzradius::kPairEmit;
namespace trav = jzradius::trav;

namespace {

constexpr int kThreads = 128;
constexpr int kFusedMaxBlocks = 4096;
constexpr int kMaxLevels = 32;  // packed planes we accept (jztree builds < 10)

// Device-resident level-loop state; no host read between levels.
enum : int32_t {
  kMetaNFront = 0,
  kMetaNChild = 1,
  kMetaNEmit = 2,
  kMetaWorkBase = 3,
  kMetaOverflow = 4,
  kMetaSteps = 5,
  kMetaEmitOk = 6,
  kMetaNNodes = 7,
  kMetaNLeaves = 8,
  kMetaRoot = 9,
  kMetaNTop = 10,
  kMetaNInit = 11,
  kMetaError = 12,
  kMetaFusedCursor = 13,
  kMetaBudget = 14,
  kMetaRows = 15,
  kMetaBudgetHit = 16,
  kMetaWords = 20,
};

// ---------------------------------------------------------------------------
// 1. canonical node arrays from the packed planes
// ---------------------------------------------------------------------------

__global__ void plane_meta_kernel(const int32_t* n2n_ispl,
                                  const int32_t* n2l_ispl, int32_t nlevels,
                                  int64_t n2n_len, int64_t n2l_len,
                                  int32_t self_query, int32_t* id_base,
                                  int32_t* meta) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  int32_t err = 0;
  int32_t base = 0;
  int32_t root = 0;
  int32_t n_top = 0;
  int32_t n_leaves = 0;
  if (n2n_ispl[0] != 0 || n2l_ispl[0] != 0) err = 1;
  int32_t nodes_per_plane[kMaxLevels];
  id_base[0] = 0;
  for (int32_t p = 0; p < nlevels; ++p) {
    const int32_t n0 = n2n_ispl[p];
    const int32_t n1 = n2n_ispl[p + 1];
    const int32_t l0 = n2l_ispl[p];
    const int32_t l1 = n2l_ispl[p + 1];
    if (n1 < n0 || l1 < l0 || n1 < 0 || l1 < 0 || int64_t(n1) > n2n_len ||
        int64_t(l1) > n2l_len) {
      err = 1;
      break;
    }
    const int32_t nodes = (n1 > n0) ? (n1 - n0 - 1) : 0;
    const int32_t leaf_nodes = (l1 > l0) ? (l1 - l0 - 1) : 0;
    if (nodes < 0 || leaf_nodes != nodes) {
      err = 1;
      break;
    }
    nodes_per_plane[p] = nodes;
    if (p == 0) n_leaves = nodes;
    if (nodes > 0) {
      root = p;
      n_top = nodes;
    }
    base += nodes;
    id_base[p + 1] = base;
  }
  // Parity with the CPU mirror (`roots_cover_particles` caller in
  // `jzradius_traverse_cpu.cpp`): only *trailing* planes may be empty, because
  // traversal starts at the highest non-empty one.  An empty plane below the
  // root means the packed layout is not a dense bottom-up hierarchy, and the
  // child indices in the planes above it would then address the wrong nodes.
  for (int32_t p = 0; !err && p <= root; ++p) {
    if (p < nlevels && nodes_per_plane[p] <= 0) err = 1;
  }
  meta[kMetaNNodes] = base;
  meta[kMetaNLeaves] = n_leaves;
  meta[kMetaRoot] = root;
  meta[kMetaNTop] = n_top;
  meta[kMetaNInit] =
      self_query ? (n_top * (n_top + 1)) / 2 : n_top * n_top;
  meta[kMetaError] = err;
  // 2 is distinct from the capacity overflow (1): the eager wrapper reports a
  // malformed-plane error instead of a work-queue overflow.
  if (err) meta[kMetaOverflow] = 2;
}

__global__ void structure_kernel(trav::PlaneView pv, int32_t n_nodes,
                                 const int32_t* meta, int32_t n_particles,
                                 int32_t* start, int32_t* count,
                                 int32_t* left, int32_t* right) {
  if (meta[kMetaError]) return;
  const int32_t actual = meta[kMetaNNodes];
  const int32_t stride = blockDim.x * gridDim.x;
  for (int32_t k = blockIdx.x * blockDim.x + threadIdx.x; k < n_nodes;
       k += stride) {
    if (k >= actual) return;
    bool leaf = false;
    int32_t c0 = -1, c1 = -1, st = 0, ct = 0;
    trav::node_children(pv, k, &c0, &c1, &leaf);
    trav::node_particle_range(pv, k, &st, &ct);
    if (st < 0) st = 0;
    if (ct < 0) ct = 0;
    if (st + ct > n_particles) ct = n_particles - st;
    // A plane > 0 node is "internal" by layout, but jztree can hand it an empty
    // child range (s[i] == s[i+1]).  Expanding such a pair produces zero
    // children, so the pair -- and every particle pair below it -- silently
    // vanishes; measured as a 0.81/0.64/0.53 coverage of the brute-force hard
    // counts, worst in the widest bins because coarse nodes own the far pairs.
    // Treat a childless internal node as a leaf instead: it still covers a
    // particle range, and enumerating that range is exact (the per-pair distance
    // test in the histogram kernels does the filtering).  A range larger than
    // max_leaf_size simply takes the kernels' global-memory path (D025).
    const bool as_leaf = leaf || (c1 <= c0);
    start[k] = st;
    count[k] = ct;
    left[k] = as_leaf ? -1 : c0;
    right[k] = as_leaf ? -1 : c1;
  }
}

// Particle-derived boxes for every node that the walk treats as a leaf.
// This is *not* the same as plane 0: a plane > 0 node with an empty child range
// is normalized to a leaf in structure_kernel (D025), so it has no children to
// union over and must be boxed from its own particle range here.
template <typename T>
__global__ void leaf_boxes_kernel(const T* pos, const int32_t* start,
                                  const int32_t* count, const int32_t* left,
                                  int32_t n_nodes_bound, const int32_t* meta,
                                  double* lo, double* hi) {
  if (meta[kMetaError]) return;
  const int32_t actual = meta[kMetaNNodes];
  const int32_t stride = blockDim.x * gridDim.x;
  for (int32_t k = blockIdx.x * blockDim.x + threadIdx.x; k < n_nodes_bound;
       k += stride) {
    if (k >= actual) return;
    if (left[k] >= 0) continue;  // internal: filled by the union passes below
    if (count[k] <= 0) {
      for (int c = 0; c < 3; ++c) {
        lo[3 * k + c] = 1e300;
        hi[3 * k + c] = -1e300;
      }
      continue;
    }
    trav::box_from_particles(pos, start[k], count[k], lo + 3 * k, hi + 3 * k);
  }
}

// One launch per plane, driven by the C++ loop: the children (plane p-1) are
// already boxed, so the union is exact.
__global__ void internal_boxes_kernel(const int32_t* left, const int32_t* right,
                                      const int32_t* id_base, int32_t plane,
                                      int32_t n_plane,
                                      const int32_t* n2n_ispl,
                                      const int32_t* meta,
                                      const double* clo, const double* chi,
                                      double* lo, double* hi) {
  if (meta[kMetaError]) return;
  // `n_plane` is a static upper bound; the actual count comes from the device
  // plane offsets so no host read is needed.
  const int32_t entries = n2n_ispl[plane + 1] - n2n_ispl[plane];
  const int32_t actual = entries > 0 ? entries - 1 : 0;
  const int32_t limit = n_plane < actual ? n_plane : actual;
  const int32_t base = id_base[plane];
  const int32_t stride = blockDim.x * gridDim.x;
  for (int32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < limit;
       i += stride) {
    const int32_t k = base + i;
    // Left-kids-only nodes were normalized to leaves (D025) and already carry a
    // particle box; unioning over left[k] == -1 would read out of bounds.
    if (left[k] < 0) continue;
    trav::box_union_children(clo, chi, left[k], right[k], lo + 3 * k,
                             hi + 3 * k);
  }
}

// ---------------------------------------------------------------------------
// 2. frontier initialisation (top plane: diagonals for self, product for cross)
// ---------------------------------------------------------------------------

__global__ void init_frontier_kernel(const int32_t* id_base, int32_t fcap,
                                     int32_t* frontier, int32_t* meta) {
  if (meta[kMetaError]) return;
  const int32_t t = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t top = meta[kMetaRoot];
  const int32_t n_top = meta[kMetaNTop];
  const int32_t total = meta[kMetaNInit];
  const int32_t n = total > fcap ? fcap : total;
  if (t == 0) {
    meta[kMetaNFront] = n;
    if (total > fcap) meta[kMetaOverflow] = 1;
  }
  if (t >= n) return;
  // jztree may stop coarsening with a forest of top nodes.  Self-pairs must
  // start from the upper triangle of that forest, not just its diagonal.
  int32_t i = 0, j = 0;
  int32_t rem = t;
  while (i < n_top && rem >= n_top - i) {
    rem -= n_top - i;
    ++i;
  }
  j = i + rem;
  // Node ids are packed across planes: plane `top` starts at id_base[top].
  frontier[2 * t] = id_base[top] + i;
  frontier[2 * t + 1] = id_base[top] + j;
}

__global__ void init_frontier_cross_kernel(
    const int32_t* q_id_base, const int32_t* s_id_base, int32_t fcap,
    int32_t* frontier, int32_t* qmeta, const int32_t* smeta) {
  if (qmeta[kMetaError] || smeta[kMetaError]) return;
  const int32_t t = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t n_top_q = qmeta[kMetaNTop];
  const int32_t n_top_s = smeta[kMetaNTop];
  const int32_t total = n_top_q * n_top_s;
  const int32_t n = total > fcap ? fcap : total;
  if (t == 0) {
    qmeta[kMetaNFront] = n;
    if (total > fcap) qmeta[kMetaOverflow] = 1;
  }
  if (t >= n) return;
  const int32_t i = t / n_top_s;
  const int32_t j = t % n_top_s;
  frontier[2 * t] = q_id_base[qmeta[kMetaRoot]] + i;
  frontier[2 * t + 1] = s_id_base[smeta[kMetaRoot]] + j;
}

// ---------------------------------------------------------------------------
// 3. refine / scan / scatter
// ---------------------------------------------------------------------------

__global__ void refine_kernel(const NodeArrays qa, const NodeArrays sa,
                              trav::TravParams tp, const int32_t* frontier,
                              const int32_t* meta, int32_t* child_cnt,
                              int32_t* work_cnt) {
  const int32_t n_front = meta[kMetaNFront];
  const int32_t stride = blockDim.x * gridDim.x;
  for (int32_t t = blockIdx.x * blockDim.x + threadIdx.x; t < n_front;
       t += stride) {
    const trav::PairCounts pc =
        trav::refine_counts(qa, sa, tp, frontier[2 * t], frontier[2 * t + 1]);
    child_cnt[t] = pc.n_child;
    work_cnt[t] = pc.n_work;
  }
}

// Block scan of two count streams at once: writes inclusive scans and the
// per-block sums.  kThreads must be a power of two.
__global__ void scan_local_kernel(const int32_t* ca, const int32_t* cb,
                                  const int32_t* meta, int32_t* ia,
                                  int32_t* ib, int32_t* blk_a,
                                  int32_t* blk_b) {
  __shared__ int32_t sa[kThreads];
  __shared__ int32_t sb[kThreads];
  const int32_t n = meta[kMetaNFront];
  const int32_t b = blockIdx.x;
  const int32_t t = threadIdx.x;
  const int32_t i = b * kThreads + t;
  sa[t] = (i < n) ? ca[i] : 0;
  sb[t] = (i < n) ? cb[i] : 0;
  __syncthreads();
  for (int32_t off = 1; off < kThreads; off <<= 1) {
    const int32_t pa = (t >= off) ? sa[t - off] : 0;
    const int32_t pb = (t >= off) ? sb[t - off] : 0;
    __syncthreads();
    sa[t] += pa;
    sb[t] += pb;
    __syncthreads();
  }
  if (i < n) {
    ia[i] = sa[t];
    ib[i] = sb[t];
  }
  if (t == kThreads - 1) {
    blk_a[b] = sa[t];
    blk_b[b] = sb[t];
  }
}

// Single thread: exclusive scan over the per-block sums.
__global__ void scan_blocks_kernel(const int32_t* blk_a, const int32_t* blk_b,
                                   int32_t nblk, int32_t* base_a,
                                   int32_t* base_b) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  int32_t ra = 0, rb = 0;
  for (int32_t b = 0; b < nblk; ++b) {
    base_a[b] = ra;
    base_b[b] = rb;
    ra += blk_a[b];
    rb += blk_b[b];
  }
}

// off[i] = block_base + inclusive[i] - count[i]; totals[0] = grand total.
__global__ void scan_finalize_kernel(const int32_t* cnt, const int32_t* incl,
                                     const int32_t* base, const int32_t* meta,
                                     int32_t* off, int32_t* total) {
  const int32_t n = meta[kMetaNFront];
  const int32_t stride = blockDim.x * gridDim.x;
  for (int32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    off[i] = base[i / kThreads] + incl[i] - cnt[i];
  }
  if (blockIdx.x == 0 && threadIdx.x == 0 && n > 0) {
    *total = base[(n - 1) / kThreads] + incl[n - 1];
  }
}

// Publish the scan totals and decide whether this level can be emitted.
__global__ void update_meta_kernel(int32_t* meta, const int32_t* totals,
                                   int32_t fcap, int32_t work_cap) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  if (meta[kMetaNFront] == 0) {
    meta[kMetaNChild] = 0;
    meta[kMetaNEmit] = 0;
    meta[kMetaEmitOk] = 0;
    return;
  }
  const int32_t n_child = totals[0];
  const int32_t n_emit = totals[1];
  meta[kMetaNChild] = n_child;
  meta[kMetaNEmit] = n_emit;
  const bool ok = n_child <= fcap && meta[kMetaWorkBase] + n_emit <= work_cap;
  meta[kMetaEmitOk] = ok ? 1 : 0;
  if (!ok) meta[kMetaOverflow] = 1;
}

// Advance the frontier/work cursor after a successful scatter.
__global__ void advance_meta_kernel(int32_t* meta) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  if (meta[kMetaNFront] == 0) return;
  if (meta[kMetaEmitOk]) {
    meta[kMetaWorkBase] += meta[kMetaNEmit];
    meta[kMetaNFront] = meta[kMetaNChild];
  } else {
    meta[kMetaNFront] = 0;
  }
  ++meta[kMetaSteps];
}

// ---------------------------------------------------------------------------
// 3b. M11.2 fused expansion + leaf processing (no interaction-list materialise)
// ---------------------------------------------------------------------------

__global__ void fused_update_meta_kernel(int32_t* meta, const int32_t* totals,
                                         int32_t fcap, int32_t row_budget) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  meta[kMetaFusedCursor] = 0;
  meta[kMetaBudget] = row_budget;
  if (meta[kMetaBudgetHit]) {
    meta[kMetaNChild] = 0;
    meta[kMetaNEmit] = 0;
    meta[kMetaEmitOk] = 0;
    return;
  }
  if (meta[kMetaError]) {
    meta[kMetaNChild] = 0;
    meta[kMetaNEmit] = 0;
    meta[kMetaEmitOk] = 0;
    return;
  }
  if (meta[kMetaNFront] == 0) {
    meta[kMetaNChild] = 0;
    meta[kMetaNEmit] = 0;
    meta[kMetaEmitOk] = 0;
    return;
  }
  const int32_t n_child = totals[0];
  meta[kMetaNChild] = n_child;
  meta[kMetaNEmit] = 0;
  const bool ok = n_child <= fcap;
  meta[kMetaEmitOk] = ok ? 1 : 0;
  if (!ok) meta[kMetaOverflow] = 1;
}

__global__ void advance_fused_meta_kernel(int32_t* meta) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  if (meta[kMetaNFront] == 0) return;
  if (meta[kMetaEmitOk]) {
    meta[kMetaNFront] = meta[kMetaNChild];
  } else {
    meta[kMetaNFront] = 0;
  }
  ++meta[kMetaSteps];
}

// Persistent block-level fusion: blocks grab batches of `kThreads` frontier
// pairs with one shared cursor, expand children into the next frontier, and
// queue leaf rectangles in shared memory; the whole block then processes each
// queued rectangle with the same leaf kernels the standalone path uses.  No
// device work array is allocated or emitted (M11.2).
template <typename T, typename C, bool Backward>
__global__ void fused_process_kernel(
    const NodeArrays qa, const NodeArrays sa, trav::TravParams tp,
    const int32_t* __restrict__ frontier,
    const int32_t* __restrict__ child_off,
    int32_t* __restrict__ next_frontier,
    const jzradius_leaf::ForwardLeafArgs<T, C> fargs,
    const jzradius_leaf::BackwardLeafArgs<T, C> bargs,
    int32_t* __restrict__ meta) {
  if (!meta[kMetaEmitOk] || meta[kMetaError]) return;
  extern __shared__ char smem_raw[];
  __shared__ double img_scratch[12 * 8 + 12];
  __shared__ int32_t s_qpack[2 * kThreads];
  __shared__ int32_t s_spack[2 * kThreads];
  __shared__ int32_t s_qn;
  __shared__ int32_t s_batch;

  const int32_t n_front = meta[kMetaNFront];
  while (true) {
    if (threadIdx.x == 0) {
      s_batch = atomicAdd(&meta[kMetaFusedCursor], kThreads);
      s_qn = 0;
    }
    __syncthreads();
    const int32_t base = s_batch;
    if (base >= n_front) break;
    const int32_t t = base + static_cast<int32_t>(threadIdx.x);
    if (t < n_front) {
      const int32_t nq = frontier[2 * t];
      const int32_t ns = frontier[2 * t + 1];
      const trav::PairCounts pc =
          trav::refine_counts(qa, sa, tp, nq, ns);
      const int32_t cbase = child_off[t];
      for (int32_t k = 0; k < pc.n_child; ++k) {
        int32_t cq, cs;
        if (!trav::child_pair_at(pc, tp, k, nq, ns, &cq, &cs)) break;
        next_frontier[2 * (cbase + k)] = cq;
        next_frontier[2 * (cbase + k) + 1] = cs;
      }
      if (pc.n_work > 0) {
        const int32_t qpack = jzradius::pack_work_range(
            qa.start[nq], qa.count[nq], tp.start_bits);
        const int32_t spack = jzradius::pack_work_range(
            sa.start[ns], sa.count[ns], tp.start_bits);
        int32_t idx = atomicAdd(&s_qn, 1);
        s_qpack[idx] = qpack;
        s_spack[idx] = spack;
        if (pc.n_work == 2) {
          idx = atomicAdd(&s_qn, 1);
          s_qpack[idx] = spack;
          s_spack[idx] = qpack;
        }
      }
    }
    __syncthreads();
    const int32_t n_items = s_qn;
    if constexpr (!Backward) {
      // Honor max_work_items without materialising the list: count emitted
      // leaf rectangles and mark a dedicated overflow status.
      if (threadIdx.x == 0 && n_items > 0) {
        const int32_t prev = atomicAdd(&meta[kMetaRows], n_items);
        if (prev + n_items > meta[kMetaBudget]) {
          atomicExch(&meta[kMetaBudgetHit], 1);
        }
      }
      __syncthreads();
      if (meta[kMetaBudgetHit]) return;
    }
    for (int32_t i = 0; i < n_items; ++i) {
      const jzradius_leaf::PackedWorkItem raw{s_qpack[i], s_spack[i]};
      if constexpr (Backward) {
        jzradius_leaf::backward_leaf_item<T, C>(raw, bargs, smem_raw,
                                                img_scratch);
      } else {
        jzradius_leaf::forward_leaf_item<T, C>(raw, fargs, smem_raw,
                                               img_scratch);
      }
    }
    __syncthreads();
  }
}

__global__ void finalize_meta_kernel(int32_t* counts, const int32_t* meta) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  counts[0] = meta[kMetaWorkBase];
  counts[2] = meta[kMetaSteps];
  // If the fixed launch budget ran out while pairs were still on the frontier,
  // the list is truncated.  Report it (status 4) instead of returning a
  // plausible under-count: the whole point of the status word is that a
  // truncated pair set can never look like a result (Rev 4 overflow gate, D025).
  const int32_t stuck = (meta[kMetaNFront] != 0 && meta[kMetaOverflow] == 0) ? 4 : 0;
  counts[1] = meta[kMetaBudgetHit] ? 5
             : (meta[kMetaOverflow] != 0 ? meta[kMetaOverflow] : stuck);
}

__global__ void scatter_kernel(const NodeArrays qa, const NodeArrays sa,
                               trav::TravParams tp, const int32_t* frontier,
                               const int32_t* meta, const int32_t* child_off,
                               const int32_t* work_off, int32_t* next_frontier,
                               int32_t* work) {
  if (!meta[kMetaEmitOk]) return;
  const int32_t n_front = meta[kMetaNFront];
  const int32_t work_base = meta[kMetaWorkBase];
  const int32_t stride = blockDim.x * gridDim.x;
  for (int32_t t = blockIdx.x * blockDim.x + threadIdx.x; t < n_front;
       t += stride) {
    const int32_t nq = frontier[2 * t];
    const int32_t ns = frontier[2 * t + 1];
    const trav::PairCounts pc = trav::refine_counts(qa, sa, tp, nq, ns);
    int32_t base = child_off[t];
    for (int32_t k = 0; k < pc.n_child; ++k) {
      int32_t cq, cs;
      if (!trav::child_pair_at(pc, tp, k, nq, ns, &cq, &cs)) break;
      next_frontier[2 * (base + k)] = cq;
      next_frontier[2 * (base + k) + 1] = cs;
    }
    if (pc.n_work > 0) {
      const int32_t w = work_base + work_off[t];
      const int32_t qpack = jzradius::pack_work_range(
          qa.start[nq], qa.count[nq], tp.start_bits);
      const int32_t spack = jzradius::pack_work_range(
          sa.start[ns], sa.count[ns], tp.start_bits);
      work[2 * w + 0] = qpack;
      work[2 * w + 1] = spack;
      if (pc.n_work == 2) {  // mirrored orientation for ordered walks
        work[2 * (w + 1) + 0] = spack;
        work[2 * (w + 1) + 1] = qpack;
      }
    }
  }
}

// Sentinel-fill the unused tail of the interaction list: the histogram kernels
// launch one block per row of the static capacity and skip negative rows.
__global__ void pad_kernel(int32_t* work, const int32_t* meta, int32_t cap) {
  const int32_t from = meta[kMetaWorkBase];
  const int32_t stride = blockDim.x * gridDim.x;
  for (int32_t w = from + blockIdx.x * blockDim.x + threadIdx.x; w < cap;
       w += stride) {
    work[2 * w + 0] = -1;
    work[2 * w + 1] = -1;
  }
}

// ---------------------------------------------------------------------------
// 4. host driver
// ---------------------------------------------------------------------------

// One level's frontier ceiling (see the clamp in `traverse_typed`).
constexpr int32_t kFrontierMax = 1 << 26;

struct Scratch {
  int32_t* start = nullptr;
  int32_t* count = nullptr;
  int32_t* left = nullptr;
  int32_t* right = nullptr;
  double* lo = nullptr;
  double* hi = nullptr;
  int32_t* fa = nullptr;
  int32_t* fb = nullptr;
  int32_t* child_cnt = nullptr;
  int32_t* work_cnt = nullptr;
  int32_t* child_off = nullptr;
  int32_t* work_off = nullptr;
  int32_t* incl_a = nullptr;
  int32_t* incl_b = nullptr;
  int32_t* blk_a = nullptr;
  int32_t* blk_b = nullptr;
  int32_t* base_a = nullptr;
  int32_t* base_b = nullptr;
  int32_t* totals = nullptr;
  int32_t* meta = nullptr;
};

ffi::Error alloc_scratch(Scratch* s, int32_t n_nodes, int32_t fcap,
                         int32_t nblk, cudaStream_t stream) {
  cudaError_t e = cudaSuccess;
  auto A = [&](auto** p, size_t n) {
    const cudaError_t r =
        cudaMallocAsync(reinterpret_cast<void**>(p), n * sizeof(**p), stream);
    if (r != cudaSuccess && e == cudaSuccess) e = r;
  };
  A(&s->start, n_nodes);
  A(&s->count, n_nodes);
  A(&s->left, n_nodes);
  A(&s->right, n_nodes);
  A(&s->lo, size_t(3) * n_nodes);
  A(&s->hi, size_t(3) * n_nodes);
  A(&s->fa, size_t(2) * fcap);
  A(&s->fb, size_t(2) * fcap);
  A(&s->child_cnt, fcap);
  A(&s->work_cnt, fcap);
  A(&s->child_off, fcap);
  A(&s->work_off, fcap);
  A(&s->incl_a, fcap);
  A(&s->incl_b, fcap);
  A(&s->blk_a, nblk);
  A(&s->blk_b, nblk);
  A(&s->base_a, nblk);
  A(&s->base_b, nblk);
  A(&s->totals, 4);
  A(&s->meta, kMetaWords);
  if (e != cudaSuccess) {
    return ffi::Error::Internal("jzradius: traverse scratch allocation failed");
  }
  return ffi::Error::Success();
}

void free_scratch(Scratch* s, cudaStream_t stream) {
  void* ptrs[] = {s->start,    s->count,    s->left,    s->right,
                  s->lo,       s->hi,       s->fa,      s->fb,
                  s->child_cnt, s->work_cnt, s->child_off, s->work_off,
                  s->incl_a,   s->incl_b,   s->blk_a,   s->blk_b,
                  s->base_a,   s->base_b,   s->totals,  s->meta};
  for (void* p : ptrs) {
    if (p != nullptr) cudaFreeAsync(p, stream);
  }
  *s = Scratch{};
}

// Pinned staging (8 bytes per level read).
int32_t* pinned_counters(size_t n) {
  static int32_t* buf = nullptr;
  static size_t cap = 0;
  if (buf == nullptr || cap < n) {
    if (buf != nullptr) cudaFreeHost(buf);
    cap = n < 64 ? 64 : n;
    if (cudaHostAlloc(reinterpret_cast<void**>(&buf), cap * sizeof(int32_t),
                      cudaHostAllocDefault) != cudaSuccess) {
      buf = nullptr;
      cap = 0;
      return nullptr;
    }
  }
  return buf;
}

// The input plane offsets already live in device memory.  The only extra
// metadata is the dense node-id base, which a one-thread kernel derives from
// the offsets; nothing is copied to or from the host.
struct DevPlane {
  int32_t* id_base = nullptr;

  ffi::Error alloc(cudaStream_t stream, int32_t nlevels) {
    const size_t n = size_t(nlevels) + 1;
    if (cudaMallocAsync(&id_base, n * sizeof(int32_t), stream) != cudaSuccess) {
      return ffi::Error::Internal(
          "jzradius: traverse plane-offset allocation failed");
    }
    return ffi::Error::Success();
  }

  void free(cudaStream_t stream) {
    if (id_base != nullptr) cudaFreeAsync(id_base, stream);
    id_base = nullptr;
  }
};

template <typename T>
ffi::Error traverse_typed(cudaStream_t stream, trav::PlaneView pv,
                          int32_t n_nodes_bound, int64_t n2n_len,
                          int64_t n2l_len,
                          const T* pos, int32_t n_particles, int32_t self_query,
                          int32_t unique_pairs, double r_max, double prune_tol,
                          double boxsize_x, double boxsize_y, double boxsize_z,
                          int32_t work_cap, int32_t frontier_cap,
                          int32_t pad_tail, int32_t* work, int32_t* counts) {
  const int32_t nlevels = pv.nlevels;
  const int32_t bound = n_nodes_bound > 0 ? n_nodes_bound : 1;

  DevPlane dev;
  ffi::Error dev_err = dev.alloc(stream, nlevels);
  if (dev_err.failure()) {
    dev.free(stream);
    return dev_err;
  }
  const trav::PlaneView dpv{pv.n2n, pv.n2n_ispl, pv.n2l, pv.n2l_ispl,
                            dev.id_base, nlevels};
  auto finish = [&](ffi::Error e) {
    dev.free(stream);
    return e;
  };

  trav::TravParams tp{};
  tp.n_particles = n_particles;
  tp.self_query = self_query;
  tp.unique_pairs = unique_pairs;
  tp.r_max = r_max;
  tp.prune_tol = prune_tol;
  tp.boxsize[0] = boxsize_x;
  tp.boxsize[1] = boxsize_y;
  tp.boxsize[2] = boxsize_z;
  tp.work_cap = work_cap;
  tp.start_bits = jzradius::work_start_bits(n_particles, n_particles);

  // Sizes are derived from the static packed-buffer lengths.  The actual
  // counts are device metadata; over-allocation only costs memory, never
  // correctness.
  // The frontier capacity is a *separate* resource from the interaction list:
  // a dense dual-tree walk can need more simultaneous node pairs than it ever
  // emits leaf rows, so sizing it from the node count alone overflows the walk
  // before it reaches the leaves (measured: cross at N=1e4, r_max = 0.3 L,
  // n_work = 0 even with a 16.7 M interaction list).  The caller passes an
  // explicit cap derived from static plane lengths (0 = internal heuristic).
  int32_t fcap = frontier_cap > 0
                     ? frontier_cap
                     : (bound < 64 ? 4096 : 64 * bound);
  if (fcap < kThreads) fcap = kThreads;
  // Ceiling on one level's frontier.  Each slot costs 8 B in each of the two
  // double-buffer rows plus the per-item counters, i.e. ~24 B, so 1 << 26 is
  // ~1.6 GB: affordable only when the caller explicitly asks for a dense walk,
  // which is what the Python `_caps` dense branch does.  A finer tree needs a
  // wider frontier (measured: leaf 128 at s_max = 149 Mpc/h wants ~14 M pairs,
  // leaf 64 overflows 1 << 24 and truncates the walk).
  if (fcap > kFrontierMax) fcap = kFrontierMax;

  const int32_t nblk = (fcap + kThreads - 1) / kThreads;
  Scratch s;
  ffi::Error err = alloc_scratch(&s, bound, fcap, nblk, stream);
  if (err.failure()) {
    free_scratch(&s, stream);
    return finish(err);
  }
  tp.frontier_cap = fcap;
  const NodeArrays qa{s.start, s.count, s.left, s.right, s.lo, s.hi};
  const NodeArrays sa = qa;

  cudaMemsetAsync(s.meta, 0, kMetaWords * sizeof(int32_t), stream);
  plane_meta_kernel<<<1, 1, 0, stream>>>(
      dpv.n2n_ispl, dpv.n2l_ispl, nlevels, n2n_len, n2l_len, self_query,
      dev.id_base, s.meta);
  int grid = (bound + kThreads - 1) / kThreads;
  structure_kernel<<<grid, kThreads, 0, stream>>>(dpv, bound, s.meta,
                                                  n_particles, s.start,
                                                  s.count, s.left, s.right);
  grid = (bound + kThreads - 1) / kThreads;
  leaf_boxes_kernel<T><<<grid, kThreads, 0, stream>>>(
      pos, s.start, s.count, s.left, bound, s.meta, s.lo, s.hi);
  for (int32_t p = 1; p < nlevels; ++p) {
    grid = (bound + kThreads - 1) / kThreads;
    internal_boxes_kernel<<<grid, kThreads, 0, stream>>>(
        s.left, s.right, dpv.id_base, p, bound, dpv.n2n_ispl, s.meta, s.lo,
        s.hi, s.lo, s.hi);
  }

  grid = (fcap + kThreads - 1) / kThreads;
  init_frontier_kernel<<<grid, kThreads, 0, stream>>>(dpv.id_base, fcap, s.fa,
                                                      s.meta);

  // Each expansion advances only one side of a pair (ExpandQ/ExpandS), so a
  // dual-tree walk can take up to 2*nlevels refinements before the final
  // leaf-emit step.  Every kernel reads the frontier size from device memory;
  // launch the fixed upper bound and let inactive blocks return early.
  for (int32_t step = 0; step <= 2 * nlevels + 1; ++step) {
    const int32_t* cur = (step & 1) ? s.fb : s.fa;
    int32_t* nxt = (step & 1) ? s.fa : s.fb;
    refine_kernel<<<nblk, kThreads, 0, stream>>>(
        qa, sa, tp, cur, s.meta, s.child_cnt, s.work_cnt);
    scan_local_kernel<<<nblk, kThreads, 0, stream>>>(
        s.child_cnt, s.work_cnt, s.meta, s.incl_a, s.incl_b, s.blk_a,
        s.blk_b);
    scan_blocks_kernel<<<1, 1, 0, stream>>>(s.blk_a, s.blk_b, nblk, s.base_a,
                                            s.base_b);
    scan_finalize_kernel<<<nblk, kThreads, 0, stream>>>(
        s.child_cnt, s.incl_a, s.base_a, s.meta, s.child_off, s.totals);
    scan_finalize_kernel<<<nblk, kThreads, 0, stream>>>(
        s.work_cnt, s.incl_b, s.base_b, s.meta, s.work_off, s.totals + 1);
    update_meta_kernel<<<1, 1, 0, stream>>>(s.meta, s.totals, fcap, work_cap);
    scatter_kernel<<<nblk, kThreads, 0, stream>>>(
        qa, sa, tp, cur, s.meta, s.child_off, s.work_off, nxt, work);
    advance_meta_kernel<<<1, 1, 0, stream>>>(s.meta);
  }

  finalize_meta_kernel<<<1, 1, 0, stream>>>(counts, s.meta);
  if (pad_tail) {
    const int32_t padblk = (work_cap + kThreads - 1) / kThreads;
    pad_kernel<<<padblk, kThreads, 0, stream>>>(work, s.meta, work_cap);
  }
  free_scratch(&s, stream);
  // Overflow is reported through `counts[1]` (the Python side raises
  // WorkQueueOverflow); the op itself succeeds so the flag is observable.
  return finish(ffi::Error::Success());
}

// Cross-correlation variant: independent q/s plane sets and particle arrays.
// The frontier and scan buffers are shared; each tree gets its own canonical
// node arrays.  Refinement is the same `plan_pair` code with self_query = 0.
template <typename T>
ffi::Error traverse_cross_typed(cudaStream_t stream, trav::PlaneView qpv,
                                int32_t q_bound, int64_t q_n2n_len,
                                int64_t q_n2l_len, trav::PlaneView spv,
                                int32_t s_bound, int64_t s_n2n_len,
                                int64_t s_n2l_len, const T* qpos,
                                const T* spos, int32_t n_q, int32_t n_s,
                                int32_t unique_pairs, double r_max,
                                double prune_tol, double boxsize_x,
                                double boxsize_y, double boxsize_z,
                                int32_t work_cap, int32_t frontier_cap,
                                int32_t pad_tail, int32_t* work,
                                int32_t* counts) {
  const int32_t nlevels_q = qpv.nlevels;
  const int32_t nlevels_s = spv.nlevels;
  const int32_t qb = q_bound > 0 ? q_bound : 1;
  const int32_t sb = s_bound > 0 ? s_bound : 1;

  DevPlane dev_q, dev_s;
  ffi::Error err = dev_q.alloc(stream, nlevels_q);
  if (err.failure()) {
    dev_q.free(stream);
    return err;
  }
  err = dev_s.alloc(stream, nlevels_s);
  if (err.failure()) {
    dev_q.free(stream);
    dev_s.free(stream);
    return err;
  }
  const trav::PlaneView dqpv{qpv.n2n, qpv.n2n_ispl, qpv.n2l, qpv.n2l_ispl,
                             dev_q.id_base, nlevels_q};
  const trav::PlaneView dspv{spv.n2n, spv.n2n_ispl, spv.n2l, spv.n2l_ispl,
                             dev_s.id_base, nlevels_s};
  auto finish = [&](ffi::Error e) {
    dev_q.free(stream);
    dev_s.free(stream);
    return e;
  };

  trav::TravParams tp{};
  tp.n_particles = n_q;
  tp.self_query = 0;
  tp.unique_pairs = unique_pairs;
  tp.r_max = r_max;
  tp.prune_tol = prune_tol;
  tp.boxsize[0] = boxsize_x;
  tp.boxsize[1] = boxsize_y;
  tp.boxsize[2] = boxsize_z;
  tp.work_cap = work_cap;
  tp.start_bits = jzradius::work_start_bits(n_q, n_s);

  const int32_t max_nodes = qb > sb ? qb : sb;
  // See the self driver: the cross frontier holds node *pairs*, so its upper
  // bound is the product of the two node counts, which no multiple of
  // max(q, s) can represent.  The caller supplies it.
  int32_t fcap = frontier_cap > 0
                     ? frontier_cap
                     : (max_nodes < 64 ? 4096 : 64 * max_nodes);
  if (fcap < kThreads) fcap = kThreads;
  if (fcap > (1 << 24)) fcap = 1 << 24;
  const int32_t nblk = (fcap + kThreads - 1) / kThreads;

  Scratch qs, ss;
  err = alloc_scratch(&qs, qb, fcap, nblk, stream);
  if (err.failure()) {
    free_scratch(&qs, stream);
    return finish(err);
  }
  err = alloc_scratch(&ss, sb, fcap, nblk, stream);
  if (err.failure()) {
    free_scratch(&qs, stream);
    free_scratch(&ss, stream);
    return finish(err);
  }
  tp.frontier_cap = fcap;
  const NodeArrays qa{qs.start, qs.count, qs.left, qs.right, qs.lo, qs.hi};
  const NodeArrays sa{ss.start, ss.count, ss.left, ss.right, ss.lo, ss.hi};

  cudaMemsetAsync(qs.meta, 0, kMetaWords * sizeof(int32_t), stream);
  cudaMemsetAsync(ss.meta, 0, kMetaWords * sizeof(int32_t), stream);
  plane_meta_kernel<<<1, 1, 0, stream>>>(
      dqpv.n2n_ispl, dqpv.n2l_ispl, nlevels_q, q_n2n_len, q_n2l_len, 0,
      dev_q.id_base, qs.meta);
  plane_meta_kernel<<<1, 1, 0, stream>>>(
      dspv.n2n_ispl, dspv.n2l_ispl, nlevels_s, s_n2n_len, s_n2l_len, 0,
      dev_s.id_base, ss.meta);
  int grid = (qb + kThreads - 1) / kThreads;
  structure_kernel<<<grid, kThreads, 0, stream>>>(dqpv, qb, qs.meta, n_q,
                                                  qs.start, qs.count, qs.left,
                                                  qs.right);
  grid = (sb + kThreads - 1) / kThreads;
  structure_kernel<<<grid, kThreads, 0, stream>>>(dspv, sb, ss.meta, n_s,
                                                  ss.start, ss.count, ss.left,
                                                  ss.right);
  grid = (qb + kThreads - 1) / kThreads;
  leaf_boxes_kernel<T><<<grid, kThreads, 0, stream>>>(
      qpos, qs.start, qs.count, qs.left, qb, qs.meta, qs.lo, qs.hi);
  grid = (sb + kThreads - 1) / kThreads;
  leaf_boxes_kernel<T><<<grid, kThreads, 0, stream>>>(
      spos, ss.start, ss.count, ss.left, sb, ss.meta, ss.lo, ss.hi);
  for (int32_t p = 1; p < nlevels_q; ++p) {
    grid = (qb + kThreads - 1) / kThreads;
    internal_boxes_kernel<<<grid, kThreads, 0, stream>>>(
        qs.left, qs.right, dqpv.id_base, p, qb, dqpv.n2n_ispl, qs.meta, qs.lo,
        qs.hi, qs.lo, qs.hi);
  }
  for (int32_t p = 1; p < nlevels_s; ++p) {
    grid = (sb + kThreads - 1) / kThreads;
    internal_boxes_kernel<<<grid, kThreads, 0, stream>>>(
        ss.left, ss.right, dspv.id_base, p, sb, dspv.n2n_ispl, ss.meta, ss.lo,
        ss.hi, ss.lo, ss.hi);
  }

  grid = (fcap + kThreads - 1) / kThreads;
  init_frontier_cross_kernel<<<grid, kThreads, 0, stream>>>(
      dqpv.id_base, dspv.id_base, fcap, qs.fa, qs.meta, ss.meta);

  const int32_t max_steps = nlevels_q + nlevels_s + 2;
  for (int32_t step = 0; step <= max_steps; ++step) {
    const int32_t* cur = (step & 1) ? qs.fb : qs.fa;
    int32_t* nxt = (step & 1) ? qs.fa : qs.fb;
    refine_kernel<<<nblk, kThreads, 0, stream>>>(
        qa, sa, tp, cur, qs.meta, qs.child_cnt, qs.work_cnt);
    scan_local_kernel<<<nblk, kThreads, 0, stream>>>(
        qs.child_cnt, qs.work_cnt, qs.meta, qs.incl_a, qs.incl_b, qs.blk_a,
        qs.blk_b);
    scan_blocks_kernel<<<1, 1, 0, stream>>>(qs.blk_a, qs.blk_b, nblk,
                                            qs.base_a, qs.base_b);
    scan_finalize_kernel<<<nblk, kThreads, 0, stream>>>(
        qs.child_cnt, qs.incl_a, qs.base_a, qs.meta, qs.child_off, qs.totals);
    scan_finalize_kernel<<<nblk, kThreads, 0, stream>>>(
        qs.work_cnt, qs.incl_b, qs.base_b, qs.meta, qs.work_off,
        qs.totals + 1);
    update_meta_kernel<<<1, 1, 0, stream>>>(qs.meta, qs.totals, fcap, work_cap);
    scatter_kernel<<<nblk, kThreads, 0, stream>>>(
        qa, sa, tp, cur, qs.meta, qs.child_off, qs.work_off, nxt, work);
    advance_meta_kernel<<<1, 1, 0, stream>>>(qs.meta);
  }

  finalize_meta_kernel<<<1, 1, 0, stream>>>(counts, qs.meta);
  if (pad_tail) {
    const int32_t padblk = (work_cap + kThreads - 1) / kThreads;
    pad_kernel<<<padblk, kThreads, 0, stream>>>(work, qs.meta, work_cap);
  }
  free_scratch(&qs, stream);
  free_scratch(&ss, stream);
  return finish(ffi::Error::Success());
}

// ---------------------------------------------------------------------------
// 5. FFI handlers
// ---------------------------------------------------------------------------

struct PlaneDesc {
  trav::PlaneView pv{};
  int32_t n_nodes_bound = 0;
  int64_t n2n_len = 0;
  int64_t n2l_len = 0;
};

// Shape-only validation.  Counts, id bases, roots and coverage are derived on
// the device by plane_meta_kernel, so no device data is read here.
ffi::Error describe_plane(ffi::AnyBuffer n2n, ffi::AnyBuffer n2n_ispl,
                          ffi::AnyBuffer n2l, ffi::AnyBuffer n2l_ispl,
                          PlaneDesc* pd) {
  if (n2n.element_type() != ffi::DataType::S32 ||
      n2n_ispl.element_type() != ffi::DataType::S32 ||
      n2l.element_type() != ffi::DataType::S32 ||
      n2l_ispl.element_type() != ffi::DataType::S32) {
    return ffi::Error::InvalidArgument(
        "jzradius: tree planes must be int32 buffers");
  }
  const int64_t ispl_len = n2n_ispl.element_count();
  if (ispl_len < 2 || ispl_len > kMaxLevels) {
    return ffi::Error::InvalidArgument(
        "jzradius: n2n_ispl must have 2..32 entries (levels + 1)");
  }
  if (n2l_ispl.element_count() != ispl_len) {
    return ffi::Error::InvalidArgument(
        "jzradius: n2n_ispl and n2l_ispl must have the same length");
  }
  if (n2n.element_count() != n2l.element_count()) {
    return ffi::Error::InvalidArgument(
        "jzradius: n2n and n2l must be packed over the same planes");
  }
  const int64_t bound = n2n.element_count();
  if (bound <= 0 || bound > (1LL << 30)) {
    return ffi::Error::InvalidArgument(
        "jzradius: packed plane buffers have an unsupported size");
  }
  const int32_t nlevels = int32_t(ispl_len - 1);
  pd->pv = trav::PlaneView{
      static_cast<const int32_t*>(n2n.untyped_data()),
      static_cast<const int32_t*>(n2n_ispl.untyped_data()),
      static_cast<const int32_t*>(n2l.untyped_data()),
      static_cast<const int32_t*>(n2l_ispl.untyped_data()), nullptr, nlevels};
  pd->n_nodes_bound = int32_t(bound);
  pd->n2n_len = n2n.element_count();
  pd->n2l_len = n2l.element_count();
  return ffi::Error::Success();
}
ffi::Error TraverseImpl(cudaStream_t stream, ffi::AnyBuffer n2n,
                        ffi::AnyBuffer n2n_ispl, ffi::AnyBuffer n2l,
                        ffi::AnyBuffer n2l_ispl, ffi::AnyBuffer pos,
                        ffi::Result<ffi::AnyBuffer> work,
                        ffi::Result<ffi::AnyBuffer> counts, int32_t self_query,
                        int32_t unique_pairs, double r_max, double prune_tol,
                        double boxsize_x, double boxsize_y, double boxsize_z,
                        int32_t frontier_cap, int32_t pad_tail) {
  if (n2n.element_type() != ffi::DataType::S32 ||
      n2n_ispl.element_type() != ffi::DataType::S32 ||
      n2l.element_type() != ffi::DataType::S32 ||
      n2l_ispl.element_type() != ffi::DataType::S32) {
    return ffi::Error::InvalidArgument(
        "jzradius: tree planes must be int32 buffers");
  }
  if (counts->element_type() != ffi::DataType::S32 ||
      counts->dimensions().size() != 1 || counts->dimensions()[0] != 3) {
    return ffi::Error::InvalidArgument(
        "jzradius: counts must be an int32 buffer of length 3");
  }
  if (work->element_type() != ffi::DataType::S32 ||
      work->dimensions().size() != 2 || work->dimensions()[1] != 2) {
    return ffi::Error::InvalidArgument(
        "jzradius: work must be an int32 (cap, 2) buffer");
  }
  const auto ptype = pos.element_type();
  if (ptype != ffi::DataType::F32 && ptype != ffi::DataType::F64) {
    return ffi::Error::InvalidArgument(
        "jzradius: positions must be float32 or float64");
  }
  PlaneDesc pd;
  ffi::Error perr = describe_plane(n2n, n2n_ispl, n2l, n2l_ispl, &pd);
  if (perr.failure()) return perr;
  const int32_t work_cap = int32_t(work->dimensions()[0]);
  int32_t* work_ptr = static_cast<int32_t*>(work->untyped_data());
  int32_t* counts_ptr = static_cast<int32_t*>(counts->untyped_data());
  const int64_t n_part = pos.dimensions()[0];

  if (ptype == ffi::DataType::F64) {
    return traverse_typed<double>(
        stream, pd.pv, pd.n_nodes_bound, pd.n2n_len, pd.n2l_len,
        static_cast<const double*>(pos.untyped_data()), int32_t(n_part),
        self_query, unique_pairs, r_max, prune_tol, boxsize_x, boxsize_y,
        boxsize_z, work_cap, frontier_cap, pad_tail, work_ptr, counts_ptr);
  }
  return traverse_typed<float>(
      stream, pd.pv, pd.n_nodes_bound, pd.n2n_len, pd.n2l_len,
      static_cast<const float*>(pos.untyped_data()), int32_t(n_part),
      self_query, unique_pairs, r_max, prune_tol, boxsize_x, boxsize_y,
      boxsize_z, work_cap, frontier_cap, pad_tail, work_ptr, counts_ptr);
}


// ---------------------------------------------------------------------------
// M11.2 fused driver: build the same canonical node arrays and frontier walk
// as `traverse_typed`, but every step's scatter is fused with leaf processing.
// ---------------------------------------------------------------------------

inline jzradius::Params make_fused_params(
    int64_t n_q, int64_t n_s, int32_t n_bins, int32_t self_query,
    int32_t unique_pairs, int32_t n_splits, int32_t mode, double r_max,
    double boxsize_x, double boxsize_y, double boxsize_z, double temperature,
    double soft_alpha, double eps, double r_safe, double pair_scale,
    int32_t max_leaf_size, int32_t n_ells, int32_t ell_max, int32_t los,
    int32_t n_bins2, int32_t rp_pi, int32_t soft_axes, int32_t soft_theta,
    int32_t s_mu, int32_t k_axis, int32_t sattrs, double sel_s_min,
    double sel_s_max, double sel_cos_lo, double sel_cos_hi) {
  jzradius::Params p{};
  p.n_q = n_q;
  p.n_s = n_s;
  p.n_bins = n_bins;
  p.n_work = 0;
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

inline size_t leaf_smem_bytes(int max_leaf_size, int n_cells) {
  size_t bytes = 3 * size_t(max_leaf_size) * sizeof(double) +
                 2 * size_t(max_leaf_size) * sizeof(double) +
                 size_t(max_leaf_size) * sizeof(int32_t);
  bytes = (bytes + 7u) & ~size_t(7u);
  return bytes + size_t(n_cells) * sizeof(double);
}

template <typename T, typename C, bool Backward>
inline ffi::Error configure_fused_smem(size_t bytes) {
  if (bytes <= 48 * 1024) return ffi::Error::Success();
  const cudaError_t e = cudaFuncSetAttribute(
      fused_process_kernel<T, C, Backward>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
  if (e != cudaSuccess) {
    return ffi::Error::Internal(
        "jzradius: fused traversal shared-memory limit");
  }
  return ffi::Error::Success();
}

template <typename T, typename C, bool Backward>
ffi::Error traverse_fused_driver(
    cudaStream_t stream, trav::PlaneView qpv, int32_t q_bound,
    int64_t q_n2n_len, int64_t q_n2l_len, const T* qpos, int32_t n_q,
    trav::PlaneView spv, int32_t s_bound, int64_t s_n2n_len,
    int64_t s_n2l_len, const T* spos_in, int32_t n_s, const Params& p,
    const T* wq, const T* ws, const int32_t* orig, const int32_t* orig_s,
    const int32_t* splits_q, const int32_t* splits_s, const int32_t* ells,
    const C* edges2, const C* centers, const T* g, T* hist, T* gpos_q,
    T* gpos_s, T* gwq, T* gws, int32_t* counts, double prune_tol,
    int32_t frontier_cap, int32_t row_budget) {
  const bool self = p.self_query != 0;
  const trav::PlaneView s_view = self ? qpv : spv;
  const int32_t s_bound_use = self ? q_bound : s_bound;
  const T* spos = self ? qpos : spos_in;
  const int32_t n_s_use = self ? n_q : n_s;
  const int32_t nlevels_q = qpv.nlevels;
  const int32_t nlevels_s = s_view.nlevels;
  const int32_t qb = q_bound > 0 ? q_bound : 1;
  const int32_t sb = s_bound_use > 0 ? s_bound_use : 1;

  DevPlane dev_q, dev_s;
  ffi::Error err = dev_q.alloc(stream, nlevels_q);
  if (err.failure()) {
    dev_q.free(stream);
    return err;
  }
  if (!self) {
    err = dev_s.alloc(stream, nlevels_s);
    if (err.failure()) {
      dev_q.free(stream);
      dev_s.free(stream);
      return err;
    }
  }
  const trav::PlaneView dqpv{qpv.n2n, qpv.n2n_ispl, qpv.n2l, qpv.n2l_ispl,
                             dev_q.id_base, nlevels_q};
  const trav::PlaneView dspv{
      s_view.n2n, s_view.n2n_ispl, s_view.n2l, s_view.n2l_ispl,
      self ? dev_q.id_base : dev_s.id_base, nlevels_s};
  auto finish = [&](ffi::Error e) {
    dev_q.free(stream);
    dev_s.free(stream);
    return e;
  };

  trav::TravParams tp{};
  tp.n_particles = n_q;
  tp.self_query = p.self_query;
  tp.unique_pairs = p.unique_pairs;
  tp.r_max = p.r_max;
  tp.prune_tol = prune_tol;
  tp.boxsize[0] = p.boxsize[0];
  tp.boxsize[1] = p.boxsize[1];
  tp.boxsize[2] = p.boxsize[2];
  tp.work_cap = 0;
  tp.start_bits =
      jzradius::work_start_bits(n_q, self ? n_q : n_s_use);

  const int32_t max_nodes = qb > sb ? qb : sb;
  int32_t fcap = frontier_cap > 0
                     ? frontier_cap
                     : (max_nodes < 64 ? 4096 : 64 * max_nodes);
  if (fcap < kThreads) fcap = kThreads;
  if (fcap > kFrontierMax) fcap = kFrontierMax;
  tp.frontier_cap = fcap;
  const int32_t nblk = (fcap + kThreads - 1) / kThreads;
  const int32_t fblocks = nblk < kFusedMaxBlocks ? nblk : kFusedMaxBlocks;

  Scratch qs, ss;
  err = alloc_scratch(&qs, qb, fcap, nblk, stream);
  if (err.failure()) {
    free_scratch(&qs, stream);
    return finish(err);
  }
  if (!self) {
    err = alloc_scratch(&ss, sb, fcap, nblk, stream);
    if (err.failure()) {
      free_scratch(&qs, stream);
      free_scratch(&ss, stream);
      return finish(err);
    }
  }
  const NodeArrays qa{qs.start, qs.count, qs.left, qs.right, qs.lo, qs.hi};
  const NodeArrays sa =
      self ? qa
           : NodeArrays{ss.start, ss.count, ss.left, ss.right, ss.lo, ss.hi};

  cudaMemsetAsync(qs.meta, 0, kMetaWords * sizeof(int32_t), stream);
  if (!self) cudaMemsetAsync(ss.meta, 0, kMetaWords * sizeof(int32_t), stream);
  plane_meta_kernel<<<1, 1, 0, stream>>>(
      dqpv.n2n_ispl, dqpv.n2l_ispl, nlevels_q, q_n2n_len, q_n2l_len,
      p.self_query, dev_q.id_base, qs.meta);
  if (!self) {
    plane_meta_kernel<<<1, 1, 0, stream>>>(
        dspv.n2n_ispl, dspv.n2l_ispl, nlevels_s, s_n2n_len, s_n2l_len, 0,
        dev_s.id_base, ss.meta);
  }
  int grid = (qb + kThreads - 1) / kThreads;
  structure_kernel<<<grid, kThreads, 0, stream>>>(
      dqpv, qb, qs.meta, n_q, qs.start, qs.count, qs.left, qs.right);
  if (!self) {
    grid = (sb + kThreads - 1) / kThreads;
    structure_kernel<<<grid, kThreads, 0, stream>>>(
        dspv, sb, ss.meta, n_s_use, ss.start, ss.count, ss.left, ss.right);
  }
  grid = (qb + kThreads - 1) / kThreads;
  leaf_boxes_kernel<T><<<grid, kThreads, 0, stream>>>(
      qpos, qs.start, qs.count, qs.left, qb, qs.meta, qs.lo, qs.hi);
  if (!self) {
    grid = (sb + kThreads - 1) / kThreads;
    leaf_boxes_kernel<T><<<grid, kThreads, 0, stream>>>(
        spos, ss.start, ss.count, ss.left, sb, ss.meta, ss.lo, ss.hi);
  }
  for (int32_t plane = 1; plane < nlevels_q; ++plane) {
    grid = (qb + kThreads - 1) / kThreads;
    internal_boxes_kernel<<<grid, kThreads, 0, stream>>>(
        qs.left, qs.right, dev_q.id_base, plane, qb, dqpv.n2n_ispl, qs.meta,
        qs.lo, qs.hi, qs.lo, qs.hi);
  }
  if (!self) {
    for (int32_t plane = 1; plane < nlevels_s; ++plane) {
      grid = (sb + kThreads - 1) / kThreads;
      internal_boxes_kernel<<<grid, kThreads, 0, stream>>>(
          ss.left, ss.right, dev_s.id_base, plane, sb, dspv.n2n_ispl, ss.meta,
          ss.lo, ss.hi, ss.lo, ss.hi);
    }
  }
  grid = (fcap + kThreads - 1) / kThreads;
  if (self) {
    init_frontier_kernel<<<grid, kThreads, 0, stream>>>(
        dev_q.id_base, fcap, qs.fa, qs.meta);
  } else {
    init_frontier_cross_kernel<<<grid, kThreads, 0, stream>>>(
        dev_q.id_base, dev_s.id_base, fcap, qs.fa, qs.meta, ss.meta);
  }

  jzradius_leaf::ForwardLeafArgs<T, C> fargs{};
  jzradius_leaf::BackwardLeafArgs<T, C> bargs{};
  fargs.p = p;
  bargs.p = p;
  if constexpr (Backward) {
    bargs.qpos = qpos;
    bargs.spos = spos;
    bargs.centers = centers;
    bargs.wq = wq;
    bargs.ws = ws;
    bargs.orig = orig;
    bargs.orig_s = orig_s;
    bargs.splits_q = splits_q;
    bargs.splits_s = splits_s;
    bargs.ells = ells;
    bargs.edges2 = edges2;
    bargs.g = g;
    bargs.gpos_q = gpos_q;
    bargs.gpos_s = gpos_s;
    bargs.gwq = gwq;
    bargs.gws = gws;
  } else {
    fargs.qpos = qpos;
    fargs.spos = spos;
    fargs.centers = centers;
    fargs.wq = wq;
    fargs.ws = ws;
    fargs.orig = orig;
    fargs.orig_s = orig_s;
    fargs.splits_q = splits_q;
    fargs.splits_s = splits_s;
    fargs.ells = ells;
    fargs.edges2 = edges2;
    fargs.hist = hist;
  }

  const int32_t n_cells = jzradius::hist_cells(p);
  const size_t smem = leaf_smem_bytes(p.max_leaf_size, n_cells);
  err = configure_fused_smem<T, C, Backward>(smem);
  if (err.failure()) {
    free_scratch(&qs, stream);
    if (!self) free_scratch(&ss, stream);
    return finish(err);
  }

  const int32_t max_steps =
      self ? (2 * nlevels_q + 1) : (nlevels_q + nlevels_s + 2);
  for (int32_t step = 0; step <= max_steps; ++step) {
    const int32_t* cur = (step & 1) ? qs.fb : qs.fa;
    int32_t* nxt = (step & 1) ? qs.fa : qs.fb;
    refine_kernel<<<nblk, kThreads, 0, stream>>>(
        qa, sa, tp, cur, qs.meta, qs.child_cnt, qs.work_cnt);
    scan_local_kernel<<<nblk, kThreads, 0, stream>>>(
        qs.child_cnt, qs.work_cnt, qs.meta, qs.incl_a, qs.incl_b, qs.blk_a,
        qs.blk_b);
    scan_blocks_kernel<<<1, 1, 0, stream>>>(qs.blk_a, qs.blk_b, nblk,
                                            qs.base_a, qs.base_b);
    scan_finalize_kernel<<<nblk, kThreads, 0, stream>>>(
        qs.child_cnt, qs.incl_a, qs.base_a, qs.meta, qs.child_off, qs.totals);
    scan_finalize_kernel<<<nblk, kThreads, 0, stream>>>(
        qs.work_cnt, qs.incl_b, qs.base_b, qs.meta, qs.work_off,
        qs.totals + 1);
    fused_update_meta_kernel<<<1, 1, 0, stream>>>(qs.meta, qs.totals, fcap,
                                                     row_budget);
    fused_process_kernel<T, C, Backward><<<fblocks, kThreads, smem, stream>>>(
        qa, sa, tp, cur, qs.child_off, nxt, fargs, bargs, qs.meta);
    advance_fused_meta_kernel<<<1, 1, 0, stream>>>(qs.meta);
  }
  finalize_meta_kernel<<<1, 1, 0, stream>>>(counts, qs.meta);
  free_scratch(&qs, stream);
  if (!self) free_scratch(&ss, stream);
  return finish(ffi::Error::Success());
}


inline ffi::Error validate_fused_buffers(
    const ffi::AnyBuffer& q_n2n, const ffi::AnyBuffer& q_n2n_ispl,
    const ffi::AnyBuffer& q_n2l, const ffi::AnyBuffer& q_n2l_ispl,
    const ffi::AnyBuffer& qpos, const ffi::AnyBuffer& s_n2n,
    const ffi::AnyBuffer& s_n2n_ispl, const ffi::AnyBuffer& s_n2l,
    const ffi::AnyBuffer& s_n2l_ispl, const ffi::AnyBuffer& spos,
    const ffi::AnyBuffer& centers, const ffi::AnyBuffer& wq,
    const ffi::AnyBuffer& ws, const ffi::AnyBuffer& orig,
    const ffi::AnyBuffer& orig_s, const ffi::AnyBuffer& splits_q,
    const ffi::AnyBuffer& splits_s, const ffi::AnyBuffer& ells,
    const ffi::AnyBuffer& edges2, int32_t self_query, int32_t unique_pairs,
    int32_t n_splits, int32_t mode, double r_max, double boxsize_x,
    double boxsize_y, double boxsize_z, double temperature,
    double soft_alpha, double eps, double r_safe, double pair_scale,
    int32_t max_leaf_size, int32_t n_ells, int32_t ell_max, int32_t los,
    int32_t n_bins2, int32_t rp_pi, int32_t soft_axes, int32_t soft_theta,
    int32_t s_mu, int32_t k_axis, int32_t sattrs, double sel_s_min,
    double sel_s_max, double sel_cos_lo, double sel_cos_hi, PlaneDesc* qp,
    PlaneDesc* sp, Params* p_out) {
  const auto qtype = qpos.element_type();
  if ((qtype != ffi::DataType::F32 && qtype != ffi::DataType::F64) ||
      spos.element_type() != qtype || centers.element_type() != qtype ||
      wq.element_type() != qtype || ws.element_type() != qtype ||
      edges2.element_type() != qtype) {
    return ffi::Error::InvalidArgument(
        "jzradius: fused traversal positions/weights/centers must share "
        "float32 or float64 dtype");
  }
  if (qpos.dimensions().size() != 2 || qpos.dimensions()[1] != 3 ||
      spos.dimensions().size() != 2 || spos.dimensions()[1] != 3) {
    return ffi::Error::InvalidArgument(
        "jzradius: positions must be (N, 3) buffers");
  }
  if (centers.dimensions().size() != 1 ||
      centers.element_count() <
          ((mode == jzradius::kModeHard || mode == jzradius::kModeGaussian)
               ? 2
               : 1)) {
    return ffi::Error::InvalidArgument(
        "jzradius: centers/edges must be a non-empty 1-D buffer");
  }
  if (orig.element_type() != ffi::DataType::S32 ||
      orig_s.element_type() != ffi::DataType::S32 ||
      splits_q.element_type() != ffi::DataType::S32 ||
      splits_s.element_type() != ffi::DataType::S32 ||
      ells.element_type() != ffi::DataType::S32) {
    return ffi::Error::InvalidArgument(
        "jzradius: orig/splits/ells must be int32 buffers");
  }
  ffi::Error err =
      describe_plane(q_n2n, q_n2n_ispl, q_n2l, q_n2l_ispl, qp);
  if (err.failure()) return err;
  err = describe_plane(s_n2n, s_n2n_ispl, s_n2l, s_n2l_ispl, sp);
  if (err.failure()) return err;

  const int64_t n_q = qpos.dimensions()[0];
  const int64_t n_s = spos.dimensions()[0];
  if (qpos.element_count() != 3 * n_q ||
      spos.element_count() != 3 * n_s) {
    return ffi::Error::InvalidArgument(
        "jzradius: positions must be dense (N, 3)");
  }
  if (self_query && n_q != n_s) {
    return ffi::Error::InvalidArgument(
        "jzradius: self traversal requires equally sized query/source arrays");
  }
  const int32_t n_bins =
      static_cast<int32_t>(centers.element_count()) -
      ((mode == jzradius::kModeHard || mode == jzradius::kModeGaussian) ? 1
                                                                        : 0);
  if (n_bins <= 0 || max_leaf_size <= 0) {
    return ffi::Error::InvalidArgument(
        "jzradius: invalid bin count or leaf size");
  }
  const Params p = make_fused_params(
      n_q, n_s, n_bins, self_query, unique_pairs, n_splits, mode, r_max,
      boxsize_x, boxsize_y, boxsize_z, temperature, soft_alpha, eps, r_safe,
      pair_scale, max_leaf_size, n_ells, ell_max, los, n_bins2, rp_pi,
      soft_axes, soft_theta, s_mu, k_axis, sattrs, sel_s_min, sel_s_max,
      sel_cos_lo, sel_cos_hi);
  if (wq.element_count() != p.n_q || ws.element_count() != p.n_s ||
      orig.element_count() != p.n_q || orig_s.element_count() != p.n_s ||
      ells.element_count() != p.n_ells) {
    return ffi::Error::InvalidArgument(
        "jzradius: fused traversal weight/orig/ells shape mismatch");
  }
  const bool splits_ok =
      p.n_splits >= 0 &&
      (p.n_splits > 0 ? (splits_q.element_count() == p.n_q &&
                         splits_s.element_count() == p.n_s)
                      : (splits_q.element_count() == 0 &&
                         splits_s.element_count() == 0));
  if (!splits_ok) {
    return ffi::Error::InvalidArgument(
        "jzradius: fused traversal split-label shape mismatch");
  }
  const bool edges_ok =
      !(p.rp_pi &&
        edges2.element_count() !=
            int64_t(p.n_bins2) +
                (p.mode == jzradius::kModeSoftmax ? 0 : 1)) &&
      !(p.s_mu && edges2.element_count() != int64_t(p.n_bins2) + 1) &&
      !(p.k_axis && edges2.element_count() != int64_t(p.n_bins2)) &&
      !(p.soft_theta &&
        edges2.element_count() !=
            int64_t(p.n_bins) +
                (p.mode == jzradius::kModeSoftmax ? 0 : 1));
  if (!edges_ok) {
    return ffi::Error::InvalidArgument(
        "jzradius: fused traversal edges2 shape mismatch");
  }
  *p_out = p;
  return ffi::Error::Success();
}

}  // namespace

ffi::Error TraverseCrossImpl(
    cudaStream_t stream, ffi::AnyBuffer q_n2n, ffi::AnyBuffer q_n2n_ispl,
    ffi::AnyBuffer q_n2l, ffi::AnyBuffer q_n2l_ispl, ffi::AnyBuffer qpos,
    ffi::AnyBuffer s_n2n, ffi::AnyBuffer s_n2n_ispl, ffi::AnyBuffer s_n2l,
    ffi::AnyBuffer s_n2l_ispl, ffi::AnyBuffer spos,
    ffi::Result<ffi::AnyBuffer> work, ffi::Result<ffi::AnyBuffer> counts,
    int32_t unique_pairs, double r_max, double prune_tol, double boxsize_x,
    double boxsize_y, double boxsize_z, int32_t frontier_cap,
    int32_t pad_tail) {
  if (counts->element_type() != ffi::DataType::S32 ||
      counts->dimensions().size() != 1 || counts->dimensions()[0] != 3) {
    return ffi::Error::InvalidArgument(
        "jzradius: counts must be an int32 buffer of length 3");
  }
  if (work->element_type() != ffi::DataType::S32 ||
      work->dimensions().size() != 2 || work->dimensions()[1] != 2) {
    return ffi::Error::InvalidArgument(
        "jzradius: work must be an int32 (cap, 2) buffer");
  }
  const auto qtype = qpos.element_type();
  if ((qtype != ffi::DataType::F32 && qtype != ffi::DataType::F64) ||
      spos.element_type() != qtype) {
    return ffi::Error::InvalidArgument(
        "jzradius: query/source positions must share float32/float64 dtype");
  }
  if (qpos.element_count() != 3 * int64_t(qpos.dimensions()[0]) ||
      spos.element_count() != 3 * int64_t(spos.dimensions()[0])) {
    return ffi::Error::InvalidArgument(
        "jzradius: query/source positions must be (N, 3)");
  }

  PlaneDesc qp, sp;
  ffi::Error err = describe_plane(q_n2n, q_n2n_ispl, q_n2l, q_n2l_ispl, &qp);
  if (err.failure()) return err;
  err = describe_plane(s_n2n, s_n2n_ispl, s_n2l, s_n2l_ispl, &sp);
  if (err.failure()) return err;

  const int32_t work_cap = int32_t(work->dimensions()[0]);
  int32_t* work_ptr = static_cast<int32_t*>(work->untyped_data());
  int32_t* counts_ptr = static_cast<int32_t*>(counts->untyped_data());
  const int32_t n_q = int32_t(qpos.dimensions()[0]);
  const int32_t n_s = int32_t(spos.dimensions()[0]);
  if (qtype == ffi::DataType::F64) {
    return traverse_cross_typed<double>(
        stream, qp.pv, qp.n_nodes_bound, qp.n2n_len, qp.n2l_len, sp.pv,
        sp.n_nodes_bound, sp.n2n_len, sp.n2l_len,
        static_cast<const double*>(qpos.untyped_data()),
        static_cast<const double*>(spos.untyped_data()), n_q, n_s,
        unique_pairs, r_max, prune_tol, boxsize_x, boxsize_y, boxsize_z,
        work_cap, frontier_cap, pad_tail, work_ptr, counts_ptr);
  }
  return traverse_cross_typed<float>(
      stream, qp.pv, qp.n_nodes_bound, qp.n2n_len, qp.n2l_len, sp.pv,
      sp.n_nodes_bound, sp.n2n_len, sp.n2l_len,
      static_cast<const float*>(qpos.untyped_data()),
      static_cast<const float*>(spos.untyped_data()), n_q, n_s, unique_pairs,
      r_max, prune_tol, boxsize_x, boxsize_y, boxsize_z, work_cap,
      frontier_cap, pad_tail, work_ptr, counts_ptr);
}


static ffi::Error TraverseForwardImpl(
    cudaStream_t stream, ffi::AnyBuffer q_n2n, ffi::AnyBuffer q_n2n_ispl,
    ffi::AnyBuffer q_n2l, ffi::AnyBuffer q_n2l_ispl, ffi::AnyBuffer qpos,
    ffi::AnyBuffer s_n2n, ffi::AnyBuffer s_n2n_ispl, ffi::AnyBuffer s_n2l,
    ffi::AnyBuffer s_n2l_ispl, ffi::AnyBuffer spos, ffi::AnyBuffer centers,
    ffi::AnyBuffer wq, ffi::AnyBuffer ws, ffi::AnyBuffer orig,
    ffi::AnyBuffer orig_s, ffi::AnyBuffer splits_q, ffi::AnyBuffer splits_s,
    ffi::AnyBuffer ells, ffi::AnyBuffer edges2,
    ffi::Result<ffi::AnyBuffer> hist, ffi::Result<ffi::AnyBuffer> counts,
    int32_t self_query, int32_t unique_pairs, int32_t n_splits, int32_t mode,
    double r_max, double boxsize_x, double boxsize_y, double boxsize_z,
    double temperature, double soft_alpha, double eps, double r_safe,
    double pair_scale, int32_t max_leaf_size, int32_t n_ells, int32_t ell_max,
    int32_t los, int32_t n_bins2, int32_t rp_pi, int32_t soft_axes,
    int32_t soft_theta, int32_t s_mu, int32_t k_axis, int32_t sattrs,
    double sel_s_min, double sel_s_max, double sel_cos_lo, double sel_cos_hi,
    int32_t frontier_cap, double prune_tol, int32_t max_work_items) {
  PlaneDesc qp, sp;
  Params p;
  ffi::Error err = validate_fused_buffers(
      q_n2n, q_n2n_ispl, q_n2l, q_n2l_ispl, qpos, s_n2n, s_n2n_ispl, s_n2l,
      s_n2l_ispl, spos, centers, wq, ws, orig, orig_s, splits_q, splits_s,
      ells, edges2, self_query, unique_pairs, n_splits, mode, r_max,
      boxsize_x, boxsize_y, boxsize_z, temperature, soft_alpha, eps, r_safe,
      pair_scale, max_leaf_size, n_ells, ell_max, los, n_bins2, rp_pi,
      soft_axes, soft_theta, s_mu, k_axis, sattrs, sel_s_min, sel_s_max,
      sel_cos_lo, sel_cos_hi, &qp, &sp, &p);
  if (err.failure()) return err;
  if (hist->element_type() != qpos.element_type() ||
      hist->element_count() != jzradius::hist_total_cells(p) ||
      counts->element_type() != ffi::DataType::S32 ||
      counts->element_count() != 3) {
    return ffi::Error::InvalidArgument(
        "jzradius: fused forward output shape mismatch");
  }
  const size_t scalar =
      qpos.element_type() == ffi::DataType::F64 ? sizeof(double)
                                                 : sizeof(float);
  cudaMemsetAsync(hist->untyped_data(), 0,
                  jzradius::hist_total_cells(p) * scalar, stream);
  const int32_t* sq = p.n_splits > 0
      ? static_cast<const int32_t*>(splits_q.untyped_data()) : nullptr;
  const int32_t* ss = p.n_splits > 0
      ? static_cast<const int32_t*>(splits_s.untyped_data()) : nullptr;
  int32_t* counts_ptr = static_cast<int32_t*>(counts->untyped_data());
  if (qpos.element_type() == ffi::DataType::F64) {
    return traverse_fused_driver<double, double, false>(
        stream, qp.pv, qp.n_nodes_bound, qp.n2n_len, qp.n2l_len,
        static_cast<const double*>(qpos.untyped_data()),
        int32_t(qpos.dimensions()[0]), sp.pv, sp.n_nodes_bound, sp.n2n_len,
        sp.n2l_len, static_cast<const double*>(spos.untyped_data()),
        int32_t(spos.dimensions()[0]), p,
        static_cast<const double*>(wq.untyped_data()),
        static_cast<const double*>(ws.untyped_data()),
        static_cast<const int32_t*>(orig.untyped_data()),
        static_cast<const int32_t*>(orig_s.untyped_data()), sq, ss,
        static_cast<const int32_t*>(ells.untyped_data()),
        static_cast<const double*>(edges2.untyped_data()),
        static_cast<const double*>(centers.untyped_data()), nullptr,
        static_cast<double*>(hist->untyped_data()), nullptr, nullptr, nullptr,
        nullptr, counts_ptr, prune_tol, frontier_cap, max_work_items);
  }
  return traverse_fused_driver<float, float, false>(
      stream, qp.pv, qp.n_nodes_bound, qp.n2n_len, qp.n2l_len,
      static_cast<const float*>(qpos.untyped_data()),
      int32_t(qpos.dimensions()[0]), sp.pv, sp.n_nodes_bound, sp.n2n_len,
      sp.n2l_len, static_cast<const float*>(spos.untyped_data()),
      int32_t(spos.dimensions()[0]), p,
      static_cast<const float*>(wq.untyped_data()),
      static_cast<const float*>(ws.untyped_data()),
      static_cast<const int32_t*>(orig.untyped_data()),
      static_cast<const int32_t*>(orig_s.untyped_data()), sq, ss,
      static_cast<const int32_t*>(ells.untyped_data()),
      static_cast<const float*>(edges2.untyped_data()),
      static_cast<const float*>(centers.untyped_data()), nullptr,
      static_cast<float*>(hist->untyped_data()), nullptr, nullptr, nullptr,
      nullptr, counts_ptr, prune_tol, frontier_cap, max_work_items);
}

static ffi::Error TraverseBackwardImpl(
    cudaStream_t stream, ffi::AnyBuffer q_n2n, ffi::AnyBuffer q_n2n_ispl,
    ffi::AnyBuffer q_n2l, ffi::AnyBuffer q_n2l_ispl, ffi::AnyBuffer qpos,
    ffi::AnyBuffer s_n2n, ffi::AnyBuffer s_n2n_ispl, ffi::AnyBuffer s_n2l,
    ffi::AnyBuffer s_n2l_ispl, ffi::AnyBuffer spos, ffi::AnyBuffer centers,
    ffi::AnyBuffer wq, ffi::AnyBuffer ws, ffi::AnyBuffer orig,
    ffi::AnyBuffer orig_s, ffi::AnyBuffer splits_q, ffi::AnyBuffer splits_s,
    ffi::AnyBuffer ells, ffi::AnyBuffer edges2, ffi::AnyBuffer g,
    ffi::Result<ffi::AnyBuffer> gpos_q,
    ffi::Result<ffi::AnyBuffer> gpos_s, ffi::Result<ffi::AnyBuffer> gwq,
    ffi::Result<ffi::AnyBuffer> gws, ffi::Result<ffi::AnyBuffer> counts,
    int32_t self_query, int32_t unique_pairs, int32_t n_splits, int32_t mode,
    double r_max, double boxsize_x, double boxsize_y, double boxsize_z,
    double temperature, double soft_alpha, double eps, double r_safe,
    double pair_scale, int32_t max_leaf_size, int32_t n_ells, int32_t ell_max,
    int32_t los, int32_t n_bins2, int32_t rp_pi, int32_t soft_axes,
    int32_t soft_theta, int32_t s_mu, int32_t k_axis, int32_t sattrs,
    double sel_s_min, double sel_s_max, double sel_cos_lo, double sel_cos_hi,
    int32_t frontier_cap, double prune_tol) {
  PlaneDesc qp, sp;
  Params p;
  ffi::Error err = validate_fused_buffers(
      q_n2n, q_n2n_ispl, q_n2l, q_n2l_ispl, qpos, s_n2n, s_n2n_ispl, s_n2l,
      s_n2l_ispl, spos, centers, wq, ws, orig, orig_s, splits_q, splits_s,
      ells, edges2, self_query, unique_pairs, n_splits, mode, r_max,
      boxsize_x, boxsize_y, boxsize_z, temperature, soft_alpha, eps, r_safe,
      pair_scale, max_leaf_size, n_ells, ell_max, los, n_bins2, rp_pi,
      soft_axes, soft_theta, s_mu, k_axis, sattrs, sel_s_min, sel_s_max,
      sel_cos_lo, sel_cos_hi, &qp, &sp, &p);
  if (err.failure()) return err;
  const auto qtype = qpos.element_type();
  if (g.element_type() != qtype ||
      g.element_count() != jzradius::hist_total_cells(p) ||
      gpos_q->element_type() != qtype || gpos_s->element_type() != qtype ||
      gwq->element_type() != qtype || gws->element_type() != qtype ||
      gpos_q->element_count() != 3 * p.n_q ||
      gpos_s->element_count() != 3 * p.n_s ||
      gwq->element_count() != p.n_q || gws->element_count() != p.n_s ||
      counts->element_type() != ffi::DataType::S32 ||
      counts->element_count() != 3) {
    return ffi::Error::InvalidArgument(
        "jzradius: fused backward output shape mismatch");
  }
  const size_t scalar = qtype == ffi::DataType::F64 ? sizeof(double)
                                                     : sizeof(float);
  cudaMemsetAsync(gpos_q->untyped_data(), 0, 3 * p.n_q * scalar, stream);
  cudaMemsetAsync(gpos_s->untyped_data(), 0, 3 * p.n_s * scalar, stream);
  cudaMemsetAsync(gwq->untyped_data(), 0, p.n_q * scalar, stream);
  cudaMemsetAsync(gws->untyped_data(), 0, p.n_s * scalar, stream);
  const int32_t* sq = p.n_splits > 0
      ? static_cast<const int32_t*>(splits_q.untyped_data()) : nullptr;
  const int32_t* ss = p.n_splits > 0
      ? static_cast<const int32_t*>(splits_s.untyped_data()) : nullptr;
  int32_t* counts_ptr = static_cast<int32_t*>(counts->untyped_data());
  if (qtype == ffi::DataType::F64) {
    return traverse_fused_driver<double, double, true>(
        stream, qp.pv, qp.n_nodes_bound, qp.n2n_len, qp.n2l_len,
        static_cast<const double*>(qpos.untyped_data()),
        int32_t(qpos.dimensions()[0]), sp.pv, sp.n_nodes_bound, sp.n2n_len,
        sp.n2l_len, static_cast<const double*>(spos.untyped_data()),
        int32_t(spos.dimensions()[0]), p,
        static_cast<const double*>(wq.untyped_data()),
        static_cast<const double*>(ws.untyped_data()),
        static_cast<const int32_t*>(orig.untyped_data()),
        static_cast<const int32_t*>(orig_s.untyped_data()), sq, ss,
        static_cast<const int32_t*>(ells.untyped_data()),
        static_cast<const double*>(edges2.untyped_data()),
        static_cast<const double*>(centers.untyped_data()),
        static_cast<const double*>(g.untyped_data()), nullptr,
        static_cast<double*>(gpos_q->untyped_data()),
        static_cast<double*>(gpos_s->untyped_data()),
        static_cast<double*>(gwq->untyped_data()),
        static_cast<double*>(gws->untyped_data()), counts_ptr, prune_tol,
        frontier_cap, 0);
  }
  return traverse_fused_driver<float, float, true>(
      stream, qp.pv, qp.n_nodes_bound, qp.n2n_len, qp.n2l_len,
      static_cast<const float*>(qpos.untyped_data()),
      int32_t(qpos.dimensions()[0]), sp.pv, sp.n_nodes_bound, sp.n2n_len,
      sp.n2l_len, static_cast<const float*>(spos.untyped_data()),
      int32_t(spos.dimensions()[0]), p,
      static_cast<const float*>(wq.untyped_data()),
      static_cast<const float*>(ws.untyped_data()),
      static_cast<const int32_t*>(orig.untyped_data()),
      static_cast<const int32_t*>(orig_s.untyped_data()), sq, ss,
      static_cast<const int32_t*>(ells.untyped_data()),
      static_cast<const float*>(edges2.untyped_data()),
      static_cast<const float*>(centers.untyped_data()),
      static_cast<const float*>(g.untyped_data()), nullptr,
      static_cast<float*>(gpos_q->untyped_data()),
      static_cast<float*>(gpos_s->untyped_data()),
      static_cast<float*>(gwq->untyped_data()),
      static_cast<float*>(gws->untyped_data()), counts_ptr, prune_tol,
      frontier_cap, 0);
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    JzRadiusTraverseForward, TraverseForwardImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::AnyBuffer>()  // q n2n
        .Arg<ffi::AnyBuffer>()  // q n2n_ispl
        .Arg<ffi::AnyBuffer>()  // q n2l
        .Arg<ffi::AnyBuffer>()  // q n2l_ispl
        .Arg<ffi::AnyBuffer>()  // q positions (Morton sorted)
        .Arg<ffi::AnyBuffer>()  // s n2n
        .Arg<ffi::AnyBuffer>()  // s n2n_ispl
        .Arg<ffi::AnyBuffer>()  // s n2l
        .Arg<ffi::AnyBuffer>()  // s n2l_ispl
        .Arg<ffi::AnyBuffer>()  // s positions (Morton sorted)
        .Arg<ffi::AnyBuffer>()  // centers / edges
        .Arg<ffi::AnyBuffer>()  // wq
        .Arg<ffi::AnyBuffer>()  // ws
        .Arg<ffi::AnyBuffer>()  // orig
        .Arg<ffi::AnyBuffer>()  // orig_s
        .Arg<ffi::AnyBuffer>()  // splits_q
        .Arg<ffi::AnyBuffer>()  // splits_s
        .Arg<ffi::AnyBuffer>()  // ells
        .Arg<ffi::AnyBuffer>()  // edges2
        .Ret<ffi::AnyBuffer>()  // hist
        .Ret<ffi::AnyBuffer>()  // counts (0, overflow, steps)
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
        .Attr<int32_t>("frontier_cap")
        .Attr<double>("prune_tol")
        .Attr<int32_t>("max_work_items"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    JzRadiusTraverseBackward, TraverseBackwardImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::AnyBuffer>()  // q n2n
        .Arg<ffi::AnyBuffer>()  // q n2n_ispl
        .Arg<ffi::AnyBuffer>()  // q n2l
        .Arg<ffi::AnyBuffer>()  // q n2l_ispl
        .Arg<ffi::AnyBuffer>()  // q positions (Morton sorted)
        .Arg<ffi::AnyBuffer>()  // s n2n
        .Arg<ffi::AnyBuffer>()  // s n2n_ispl
        .Arg<ffi::AnyBuffer>()  // s n2l
        .Arg<ffi::AnyBuffer>()  // s n2l_ispl
        .Arg<ffi::AnyBuffer>()  // s positions (Morton sorted)
        .Arg<ffi::AnyBuffer>()  // centers / edges
        .Arg<ffi::AnyBuffer>()  // wq
        .Arg<ffi::AnyBuffer>()  // ws
        .Arg<ffi::AnyBuffer>()  // orig
        .Arg<ffi::AnyBuffer>()  // orig_s
        .Arg<ffi::AnyBuffer>()  // splits_q
        .Arg<ffi::AnyBuffer>()  // splits_s
        .Arg<ffi::AnyBuffer>()  // ells
        .Arg<ffi::AnyBuffer>()  // edges2
        .Arg<ffi::AnyBuffer>()  // g
        .Ret<ffi::AnyBuffer>()  // gpos_q
        .Ret<ffi::AnyBuffer>()  // gpos_s
        .Ret<ffi::AnyBuffer>()  // gwq
        .Ret<ffi::AnyBuffer>()  // gws
        .Ret<ffi::AnyBuffer>()  // counts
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
        .Attr<int32_t>("frontier_cap")
        .Attr<double>("prune_tol"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    JzRadiusTraverseCross, TraverseCrossImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::AnyBuffer>()  // q n2n
        .Arg<ffi::AnyBuffer>()  // q n2n_ispl
        .Arg<ffi::AnyBuffer>()  // q n2l
        .Arg<ffi::AnyBuffer>()  // q n2l_ispl
        .Arg<ffi::AnyBuffer>()  // q positions (Morton sorted)
        .Arg<ffi::AnyBuffer>()  // s n2n
        .Arg<ffi::AnyBuffer>()  // s n2n_ispl
        .Arg<ffi::AnyBuffer>()  // s n2l
        .Arg<ffi::AnyBuffer>()  // s n2l_ispl
        .Arg<ffi::AnyBuffer>()  // s positions (Morton sorted)
        .Ret<ffi::AnyBuffer>()  // work items (cap, 2)
        .Ret<ffi::AnyBuffer>()  // counts (n_work, overflow, steps)
        .Attr<int32_t>("unique_pairs")
        .Attr<double>("r_max")
        .Attr<double>("prune_tol")
        .Attr<double>("boxsize_x")
        .Attr<double>("boxsize_y")
        .Attr<double>("boxsize_z")
        .Attr<int32_t>("frontier_cap")
        .Attr<int32_t>("pad_tail"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    JzRadiusTraverse, TraverseImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::AnyBuffer>()  // n2n
        .Arg<ffi::AnyBuffer>()  // n2n_ispl
        .Arg<ffi::AnyBuffer>()  // n2l
        .Arg<ffi::AnyBuffer>()  // n2l_ispl
        .Arg<ffi::AnyBuffer>()  // positions (Morton sorted)
        .Ret<ffi::AnyBuffer>()  // work items (cap, 2)
        .Ret<ffi::AnyBuffer>()  // counts (n_work, overflow, steps)
        .Attr<int32_t>("self_query")
        .Attr<int32_t>("unique_pairs")
        .Attr<double>("r_max")
        .Attr<double>("prune_tol")
        .Attr<double>("boxsize_x")
        .Attr<double>("boxsize_y")
        .Attr<double>("boxsize_z")
        .Attr<int32_t>("frontier_cap")
        .Attr<int32_t>("pad_tail"));
