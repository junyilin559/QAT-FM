// Native entry point for the QAT mean-split builder.
#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>

#include <cstdint>
#include <limits>
#include <vector>

std::vector<at::Tensor> build_tree_cuda(const at::Tensor& points,
                                        const std::vector<int>& root_sizes,
                                        int data_dim, int n_data,
                                        int max_depth, int leaf_size);

namespace {

std::vector<at::Tensor> build_bounds(const at::Tensor& points,
                                      const std::vector<int>& roots,
                                      int data_dim, int n_data,
                                      int max_depth, int leaf_size) {
  TORCH_CHECK(points.is_cuda() && points.scalar_type() == at::kFloat,
              "Expected CUDA float32 points");
  TORCH_CHECK(points.dim() == 2 && points.is_contiguous(),
              "Expected contiguous [N, D] input");
  TORCH_CHECK(points.size(0) > 0 && points.size(0) < std::numeric_limits<int>::max() &&
              points.size(1) <= std::numeric_limits<int>::max(), "Invalid tree shape");
  TORCH_CHECK(data_dim > 0 && data_dim <= points.size(1) && n_data >= 0,
              "Invalid data dimension or condition cutoff");

  TORCH_CHECK(max_depth >= 0 && leaf_size >= 1, "Invalid tree depth or leaf size");
  int64_t total = 0;
  for (int size : roots) {
    TORCH_CHECK(size > 0, "Empty tree root");
    total += size;
  }
  TORCH_CHECK(total == points.size(0), "Root sizes must sum to N");
  return build_tree_cuda(points, roots, data_dim, n_data, max_depth, leaf_size);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("build_bounds", &build_bounds, "Build QAT probability bounds on CUDA",
        pybind11::call_guard<pybind11::gil_scoped_release>());
}
