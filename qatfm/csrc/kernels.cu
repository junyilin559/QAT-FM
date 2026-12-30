// Adapted from the QAT-FM CUDA builder. A level contains contiguous segments
// from one or more trees. Keep a permutation back to the original target rows
// and update their CDF bounds directly, without exporting an intermediate tree.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cub/cub.cuh>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

namespace {

inline int div_up(int a, int b) {
  return 1 + (a - 1) / b;
}

// Active children and their rows after terminal leaves have been removed.
struct Work {
  int nodes;
  int points;
  __host__ __device__ Work operator+(const Work& other) const {
    return {nodes + other.nodes, points + other.points};
  }
};

__global__ void init_tags_kernel(const int* offsets, int roots, uint32_t* tags) {
  for (int root = blockIdx.x; root < roots; root += gridDim.x) {
    for (int i = offsets[root] + threadIdx.x; i < offsets[root + 1]; i += blockDim.x) {
      tags[i] = root;
    }
  }
}

struct Split {
  double variance;
  double mean;
  int axis;
};

struct BestSplit {
  __device__ Split operator()(Split a, Split b) const {
    if (a.variance == b.variance) return a.axis < b.axis ? a : b;
    return a.variance > b.variance ? a : b;
  }
};

// One block per node. Adjacent threads read adjacent coordinates of a point.
constexpr int kThreads = 128;

__global__ void choose_splits_kernel(
    const float* points, const int* perm, const int* offsets, int width,
    int data_dim, int n_data, double* variance, double* mean, int* axis) {
  const int seg = blockIdx.x;
  const int begin = offsets[seg], end = offsets[seg + 1];
  const int count = end - begin;
  const int dims = count < n_data ? data_dim : width;
  // For narrow inputs, several groups of threads share the rows of a node.
  const int groups = min(count, max(1, kThreads / dims));
  const int group = threadIdx.x / dims;
  __shared__ double2 partial[kThreads];
  Split best{-1.0, 0.0, 0};
  for (int d = threadIdx.x % dims; d < dims; d += kThreads) {
    double sum = 0.0, square = 0.0;
    if (group < groups) {
      #pragma unroll 4
      for (int row = begin + group; row < end; row += groups) {
        const double x = points[static_cast<int64_t>(perm[row]) * width + d];
        sum += x;
        square += x * x;
      }
    }
    // With multiple groups, all coordinates fit in this one iteration.
    if (groups > 1) {
      partial[threadIdx.x] = make_double2(sum, square);
      __syncthreads();
      if (group == 0) {
        for (int i = d + dims; i < groups * dims; i += dims) {
          sum += partial[i].x;
          square += partial[i].y;
        }
      }
    }
    if (group == 0) {
      const double m = sum / count;
      best = BestSplit{}(best, {square / count - m * m, m, d});
    }
  }
  using Reduce = cub::BlockReduce<Split, kThreads>;
  __shared__ Reduce::TempStorage temp;
  const Split split = Reduce(temp).Reduce(best, BestSplit{});
  if (threadIdx.x == 0) {
    variance[seg] = split.variance;
    mean[seg] = split.mean;
    axis[seg] = split.axis;
  }
}

__global__ void compute_side_flags_kernel(
    const float* points, const int* perm, const uint32_t* tags,
    const double* mean, const int* axis, int n, int width, int* sides) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const int seg = tags[idx];
  const int64_t pos = static_cast<int64_t>(perm[idx]) * width + axis[seg];
  sides[idx] = points[pos] > mean[seg];
}

// A terminal node keeps its current region, including coincident points.
__global__ void decide_splits_kernel(const int* offsets, int* right_counts,
                                      const double* variance, int segments,
                                      int leaf_size, Work* work) {
  const int seg = blockIdx.x * blockDim.x + threadIdx.x;
  if (seg >= segments) return;
  const int count = offsets[seg + 1] - offsets[seg];
  const int right = right_counts[seg];
  const int left = count - right;
  if (count <= leaf_size || !left || !right || variance[seg] <= 1e-12) {
    right_counts[seg] = -1;
    work[seg] = {0, 0};
    return;
  }
  work[seg] = {(left > leaf_size) + (right > leaf_size),
               (left > leaf_size ? left : 0) + (right > leaf_size ? right : 0)};
}

__global__ void build_bucket_metadata_kernel(const int* offsets, const int* right_counts,
                                               const Work* prefix, int segments,
                                               int leaf_size, int* next_offsets) {
  const int seg = blockIdx.x * blockDim.x + threadIdx.x;
  if (seg == segments) {
    next_offsets[prefix[seg].nodes] = prefix[seg].points;
    return;
  }
  if (seg > segments || right_counts[seg] < 0) return;
  const int right = right_counts[seg];
  const int left = offsets[seg + 1] - offsets[seg] - right;
  int node = prefix[seg].nodes;
  int begin = prefix[seg].points;
  if (left > leaf_size) {
    next_offsets[node++] = begin;
    begin += left;
  }
  if (right > leaf_size) next_offsets[node] = begin;
}

__global__ void build_point_bucket_keys_kernel(
    const uint32_t* tags, const int* offsets, const int* perm,
    const int* best_dim, const int* right_counts, const int* side_flags,
    const Work* prefix, int segments, int n, int data_dim, int leaf_size,
    float* lower, float* upper, uint32_t* keys) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const int seg = tags[idx];
  const int right = right_counts[seg];
  const int terminal = prefix[segments].nodes;
  if (right < 0) {
    keys[idx] = terminal;
    return;
  }
  const int count = offsets[seg + 1] - offsets[seg];
  const int left = count - right;
  const int dim = best_dim[seg];
  const bool go_right = side_flags[idx];
  const bool keep = (go_right ? right : left) > leaf_size;
  keys[idx] = keep ? prefix[seg].nodes + (go_right && left > leaf_size) : terminal;
  if (dim < data_dim) {
    const int64_t pos = static_cast<int64_t>(perm[idx]) * data_dim + dim;
    const float q = static_cast<float>(left) / count;
    const double lo = lower[pos], hi = upper[pos];
    const float cut = lo + (hi - lo) * q;
    if (go_right) lower[pos] = cut;
    else upper[pos] = cut;
  }
}

// All CUB calls share temporary storage on the current PyTorch stream.
template <typename Op, typename... Args>
void run_cub(at::Tensor& scratch, cudaStream_t stream, Op op, Args... args) {
  size_t bytes = 0;
  C10_CUDA_CHECK(op(nullptr, bytes, args..., stream));
  if (bytes > static_cast<size_t>(scratch.numel())) {
    scratch = at::empty({static_cast<int64_t>(bytes)}, scratch.options());
  }
  C10_CUDA_CHECK(op(scratch.data_ptr(), bytes, args..., stream));
}

}  // namespace

std::vector<at::Tensor> build_tree_cuda(const at::Tensor& points,
                                        const std::vector<int>& root_sizes,
                                        int data_dim, int n_data,
                                        int max_depth, int leaf_size) {
  c10::cuda::CUDAGuard device_guard(points.device());
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const int rows = points.size(0);
  const int D = points.size(1);
  const auto ints = points.options().dtype(at::kInt);
  const auto doubles = points.options().dtype(at::kDouble);
  auto lower = at::zeros({rows, data_dim}, points.options());
  auto upper = at::ones_like(lower);

  // Sorting row IDs keeps the feature matrix in place.
  auto perm = at::arange(rows, ints);
  auto next_perm = at::empty_like(perm);
  auto tags = at::empty({rows}, ints);
  auto keys = at::empty_like(tags);
  auto offsets = at::empty({rows + 1}, ints);
  auto next_offsets = at::empty_like(offsets);
  auto best_var = at::empty({rows}, doubles);
  auto best_mean = at::empty_like(best_var);
  auto best_dim = at::empty({rows}, ints);
  auto sides = at::empty_like(best_dim);
  auto right = at::empty_like(best_dim);
  auto work = at::zeros({rows + 1, 2}, ints);
  auto prefix = at::empty_like(work);
  static_assert(sizeof(Work) == 2 * sizeof(int), "Unexpected Work layout");
  auto* counts = reinterpret_cast<Work*>(work.data_ptr<int>());
  auto* starts = reinterpret_cast<Work*>(prefix.data_ptr<int>());
  auto* sorted_tags = reinterpret_cast<uint32_t*>(tags.data_ptr<int>());
  auto* bucket_keys = reinterpret_cast<uint32_t*>(keys.data_ptr<int>());
  auto scratch = at::empty({1}, ints.dtype(at::kByte));

  constexpr int threads = 256;
  int n = rows;
  int segments = static_cast<int>(root_sizes.size());
  std::vector<int> roots(segments + 1, 0);
  std::partial_sum(root_sizes.begin(), root_sizes.end(), roots.begin() + 1);
  C10_CUDA_CHECK(cudaMemcpyAsync(offsets.data_ptr<int>(), roots.data(),
                                 roots.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
  init_tags_kernel<<<std::min(segments, 65535), threads, 0, stream>>>(
      offsets.data_ptr<int>(), segments, sorted_tags);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  for (int depth = 0; depth < max_depth; ++depth) {
    const int blocks = div_up(segments, threads);
    const int grid = div_up(n, threads);
    auto* begin = offsets.data_ptr<int>();
    choose_splits_kernel<<<segments, kThreads, 0, stream>>>(
        points.data_ptr<float>(), perm.data_ptr<int>(), begin, D, data_dim, n_data,
        best_var.data_ptr<double>(), best_mean.data_ptr<double>(), best_dim.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    compute_side_flags_kernel<<<grid, threads, 0, stream>>>(
        points.data_ptr<float>(), perm.data_ptr<int>(), sorted_tags,
        best_mean.data_ptr<double>(), best_dim.data_ptr<int>(), n, D, sides.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto reduce = [](void* buf, size_t& bytes, auto... args) {
      return cub::DeviceSegmentedReduce::Sum(buf, bytes, args...);
    };
    run_cub(scratch, stream, reduce, sides.data_ptr<int>(), right.data_ptr<int>(),
            segments, begin, begin + 1);
    decide_splits_kernel<<<blocks, threads, 0, stream>>>(
        begin, right.data_ptr<int>(), best_var.data_ptr<double>(), segments, leaf_size, counts);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // A single prefix scan determines both child IDs and their row offsets.
    auto scan = [](void* buf, size_t& bytes, auto... args) {
      return cub::DeviceScan::ExclusiveSum(buf, bytes, args...);
    };
    run_cub(scratch, stream, scan, counts, starts, segments + 1);
    build_bucket_metadata_kernel<<<div_up(segments + 1, threads), threads, 0, stream>>>(
        begin, right.data_ptr<int>(), starts, segments, leaf_size, next_offsets.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    build_point_bucket_keys_kernel<<<grid, threads, 0, stream>>>(
        sorted_tags, begin, perm.data_ptr<int>(), best_dim.data_ptr<int>(),
        right.data_ptr<int>(), sides.data_ptr<int>(), starts, segments, n, data_dim, leaf_size,
        lower.data_ptr<float>(), upper.data_ptr<float>(), bucket_keys);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    Work remaining;
    C10_CUDA_CHECK(cudaMemcpyAsync(&remaining, starts + segments, sizeof(Work),
                                   cudaMemcpyDeviceToHost, stream));
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (!remaining.nodes || depth + 1 == max_depth) break;

    auto sort = [](void* buf, size_t& bytes, auto... args) {
      return cub::DeviceRadixSort::SortPairs(buf, bytes, args...);
    };
    int bits = 1;
    while ((1u << bits) <= static_cast<unsigned>(remaining.nodes)) ++bits;
    run_cub(scratch, stream, sort, bucket_keys, sorted_tags, perm.data_ptr<int>(),
            next_perm.data_ptr<int>(), n, 0, bits);
    n = remaining.points;
    segments = remaining.nodes;
    std::swap(perm, next_perm);
    std::swap(offsets, next_offsets);
  }
  return {lower, upper};
}
