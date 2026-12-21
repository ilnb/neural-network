export module nn.activations;

import std;
import nn.autograd;
import nn.tensor;

namespace NN {

export namespace Act {
// Standard sigmoid.
dtype sigmoid(dtype v);

// Element-wise `max(x, 0)`; NaN is propagated unchanged.
[[nodiscard]] Tensor relu(const Tensor &x);

// Element-wise logistic sigmoid.
[[nodiscard]] Tensor sigmoid(const Tensor &x);

// Normalizes `x` along `dim`: `exp(x_k) / sum_j exp(x_j)`, with the slice
// maximum subtracted before exponentiating for numerical stability.
//
// Every slice along `dim` sums to 1. A rank-0 tensor is treated as a
// one-element slice and yields 1. NaN and infinite entries poison their
// slice.
//
// Throws `std::invalid_argument` if `x` is empty, and `std::out_of_range`
// if `dim` is out of bounds (on a rank-0 tensor only `dim == 0` is valid).
[[nodiscard]] Tensor softmax(const Tensor &x, std::size_t dim);

// Logarithm of `softmax(x, dim)`; A rank-0 tensor yields 0.
// NaN and infinite entries poison their slice.
//
// Throws the same exceptions as `softmax`.
[[nodiscard]] Tensor log_softmax(const Tensor &x, std::size_t dim);

// Raw activation kernels.
//
// These perform the forward computation only and never attach a `GradFn`.
// The public wrappers above add the backward rules when `x` requires grad;
// internal code that must not build a graph calls these directly.
} // namespace Act

namespace Act::Detail {
[[nodiscard]] Tensor relu(const Tensor &x);

[[nodiscard]] Tensor sigmoid(const Tensor &x);

[[nodiscard]] Tensor softmax(const Tensor &x, std::size_t dim);

[[nodiscard]] Tensor log_softmax(const Tensor &x, std::size_t dim);
} // namespace Act::Detail

} // namespace NN
