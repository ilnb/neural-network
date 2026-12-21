export module nn.tensor:impl;

import std;
import std.compat;

export namespace NN {

// Random-access range whose values convert to `T`.
template <typename R, typename T>
concept ConvIntervalOf = std::ranges::random_access_range<R> and std::convertible_to<std::ranges::range_value_t<R>, T>;

// Element type for raw values.
#ifdef NN_DTYPE
using dtype = NN_DTYPE;
#else
using dtype = float;
#endif

// Sized types
using i32 = std::int32_t;
using u32 = std::uint32_t;
using i64 = std::int64_t;
using u64 = std::uint64_t;

// Forward declarations (required before GradFn uses them)
struct Impl;
struct Tensor;

namespace Autograd {
// A node in the autograd graph.
//
// `inputs` holds the tensors consumed by the forward op; the graph is
// discovered through these handles. `backward(dz)` receives the gradient of
// the node's output and must accumulate the adjoint of every input that
// requires grad, normally through `accumulate`.
//
// `backward` is called once per `Tensor::backward()` pass. Rules that need
// the forward output keep a weak reference to it, so they never form a
// reference cycle; the output is still reachable because its consumers hold
// it as an input.
struct GradFn {
  std::vector<std::shared_ptr<Impl>> inputs;
  std::function<void(const Tensor &)> backward;
};
} // namespace Autograd

// Data members of Tensor
struct Impl {
  // Flat row-major storage. `data.size() == num_el`.
  std::vector<dtype> data;
  // Dimensions. `shape.size()` is the rank.
  std::vector<std::size_t> shape;
  // Row-major strides of `shape`.
  std::vector<std::size_t> strides;
  // Number of elements.
  std::size_t num_el = 0;
  // True if this tensor takes part in autograd. Always set when `grad_fn`
  // is non-null; settable on a leaf to make it a differentiable input.
  bool requires_grad = false;
  // Accumulated gradient, or null before the first backward pass. When set,
  // `grad->shape == shape`, and later passes add into it.
  std::shared_ptr<Tensor> grad;
  // Node that produced this tensor, or null for a leaf.
  std::shared_ptr<Autograd::GradFn> grad_fn;
};

} // namespace NN
