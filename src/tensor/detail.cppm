export module nn.tensor:detail;

import std;
import :core;

// Raw tensor kernels.
//
// Everything here performs the forward computation only: no `GradFn` is
// attached and `requires_grad` is never consulted. The `Tensor` methods are
// the differentiable wrappers; their backward rules call these directly so
// that adjoint computation stays off the graph.
export namespace NN::Detail {
// Returns a new tensor with every element negated.
//
// Throws `std::invalid_argument` if `t` is empty.
[[nodiscard]] Tensor neg(const Tensor &t);

[[nodiscard]] Tensor sqrt(const Tensor &t);

[[nodiscard]] Tensor sum(const Tensor &t);

[[nodiscard]] Tensor sum(const Tensor &t, std::size_t dim);

[[nodiscard]] Tensor expand(const Tensor &t, std::size_t dim, std::size_t size);

[[nodiscard]] Tensor reshape(const Tensor &t, std::vector<std::size_t> &&v);

[[nodiscard]] Tensor permute(const Tensor &t, const std::vector<std::size_t> &v);

[[nodiscard]] Tensor transpose(const Tensor &t);

[[nodiscard]] Tensor cat(const Tensor &t, const Tensor &b, std::size_t dim);

[[nodiscard]] Tensor stack(const Tensor &t, const Tensor &b, std::size_t dim);

[[nodiscard]] Tensor add(const Tensor &t, const dtype x);

[[nodiscard]] Tensor mul(const Tensor &t, const dtype x);

[[nodiscard]] Tensor matmul(const Tensor &t, const Tensor &b);

// Writes the product of a shared `a` with a batch of `b` into `dst`, without
// allocating it. This is the fast path behind `matmul()`, exposed for callers
// that already own the destination buffer and want to skip the allocation and
// zero-fill of a full-size result.
//
//   a:   [m, k], contiguous, reused for every batch element.
//   b:   [cnt, k, n], contiguous.
//   dst: [cnt, m, n], contiguous, fully overwritten.
//   bias: optional, `m` values added to every output row.
//
// Every element is accumulated over `t` in ascending order, so the result is
// bit-identical to the reference product.
void matmul_into(const dtype *a, const dtype *b, dtype *dst, std::size_t cnt, std::size_t m, std::size_t k, std::size_t n, const dtype *bias = nullptr);

// True if `b` broadcasts into `s` without changing its shape.
[[nodiscard]] inline bool broadcasts_into(const std::vector<std::size_t> &s, const std::vector<std::size_t> &b) {
  if (b.size() > s.size())
    return false;
  const std::size_t off = s.size() - b.size();
  for (std::size_t i = 0; i < b.size(); i++)
    if (b[i] != 1 and b[i] != s[off + i])
      return false;
  return true;
}

// `p`'s strides right-aligned to `out`; broadcast axes (size 1 in `p`) get
// stride 0 so repeated reads land on the same element.
//
// Throws `std::logic_error` if `out` has lower rank than `p->shape`.
[[nodiscard]] inline std::vector<std::size_t> aligned_strides(const std::shared_ptr<Impl> &p, const std::vector<std::size_t> &out) {
  const std::size_t n = p->shape.size();
  if (out.size() < n)
    throw std::logic_error("aligned_strides: Cant align strides to a lower rank shape.");
  std::vector<std::size_t> s(out.size());
  const std::size_t off = out.size() - n;
  for (std::size_t i = 0; i < n; i++)
    if (p->shape[i] != 1)
      s[off + i] = p->strides[i];
  return s;
}

// Right-aligned broadcast of two shapes.
//
// Throws `std::invalid_argument` if the shapes are incompatible.
template <typename R1, typename R2>
  requires ConvIntervalOf<R1, std::size_t> and ConvIntervalOf<R2, std::size_t> and std::integral<std::ranges::range_value_t<R1>> and
           std::integral<std::ranges::range_value_t<R2>> and std::ranges::sized_range<R1> and std::ranges::sized_range<R2>
[[nodiscard]] inline std::vector<std::size_t> broadcast_shape(R1 &&a, R2 &&b) {
  const auto asz = std::ranges::size(a);
  const auto bsz = std::ranges::size(b);
  const std::size_t n = std::max(asz, bsz);
  const std::size_t ao = n - asz, bo = n - bsz;

  std::vector<std::size_t> out(n, 1);
  auto ita = std::ranges::begin(a);
  auto itb = std::ranges::begin(b);
  for (std::size_t i = 0; i < n; i++) {
    const std::size_t x = i < ao ? 1 : ita[i - ao];
    const std::size_t y = i < bo ? 1 : itb[i - bo];
    if (x != y and x != 1 and y != 1)
      throw std::invalid_argument(std::format("broadcast_shape: shapes {} and {} are not broadcastable.", a, b));
    out[i] = std::max(x, y);
  }
  return out;
}

// Returns a new tensor of `op(a, b)` with full broadcasting.
template <typename Op>
  requires std::invocable<Op, dtype, dtype> and std::convertible_to<std::invoke_result_t<Op, dtype, dtype>, dtype>
[[nodiscard]] Tensor binary_broadcast(const Tensor &a, const Tensor &b, Op op) {
  auto out = Detail::broadcast_shape(a.p->shape, b.p->shape);
  const auto out_sz = out.size();

  std::vector<std::size_t> a_scratch, b_scratch;
  std::span<const std::size_t> as = a.p->strides;
  std::span<const std::size_t> bs = b.p->strides;
  if (a.p->shape != out) {
    a_scratch = Detail::aligned_strides(a.p, out);
    as = a_scratch;
  }
  if (b.p->shape != out) {
    b_scratch = Detail::aligned_strides(b.p, out);
    bs = b_scratch;
  }

  Tensor ret(std::move(out));
  for (std::size_t i = 0; i < ret.p->num_el; i++) {
    std::size_t a_off = 0, b_off = 0, tmp = i;
    for (std::size_t k = out_sz; k-- > 0;) {
      const std::size_t c = tmp % ret.p->shape[k];
      tmp /= ret.p->shape[k];
      a_off += c * as[k];
      b_off += c * bs[k];
    }

    ret.p->data[i] = op(a.p->data[a_off], b.p->data[b_off]);
  }
  return ret;
}

// Reduces `dim` with `op`, starting from `init` and removing that axis.
// `op` is applied left to right, so non-commutative operations are well
// defined. When `dim` is the only axis, the result is rank 0.
//
// Throws `std::domain_error` if `t` is empty, and `std::out_of_range` if
// `dim >= rank`.
template <typename Op>
  requires std::invocable<Op, dtype, dtype> and std::convertible_to<std::invoke_result_t<Op, dtype, dtype>, dtype>
[[nodiscard]] Tensor reduce(const Tensor &t, std::size_t dim, dtype init, Op op) {
  if (t.empty())
    throw std::domain_error("reduce: empty tensor.");
  auto &p = t.p;
  const std::size_t n = p->shape.size();
  if (dim >= n)
    throw std::out_of_range(std::format("reduce: dim {} is out of bounds {}", dim, n));

  std::vector<std::size_t> new_size;
  new_size.reserve(n - 1);
  for (std::size_t i = 0; i < n; i++)
    if (i != dim)
      new_size.push_back(p->shape[i]);

  Tensor ret;
  if (new_size.empty())
    ret = Tensor(init);
  else
    ret.set_dims(std::move(new_size), false);
  auto &data = p->data, &rdata = ret.p->data;
  auto &strides = p->strides;
  auto &shape = p->shape, &rshape = ret.p->shape;

  for (std::size_t out = 0, itr = ret.p->num_el; out < itr; out++) {
    std::size_t offset = 0, tmp = out;

    for (std::size_t i = n, j = rshape.size(); i-- > 0;) {
      if (i == dim)
        continue;
      j--;
      const std::size_t c = tmp % rshape[j];
      tmp /= rshape[j];
      offset += c * strides[i];
    }

    auto val = init;
    for (std::size_t k = 0; k < shape[dim]; k++)
      val = op(val, data[offset + k * strides[dim]]);
    rdata[out] = val;
  }

  return ret;
}

// Reduces `dim` with the comparison `op`, returning the reduced tensor and,
// for every output element, the index along `dim` that won.
//
// Ties keep the first winning index. Throws `std::domain_error` if `t` is
// empty, and `std::out_of_range` if `dim >= rank`.
template <typename Op>
  requires std::convertible_to<std::invoke_result_t<Op, dtype, dtype>, bool> and std::convertible_to<std::invoke_result_t<Op, dtype, dtype>, dtype>
[[nodiscard]] std::pair<Tensor, std::vector<std::size_t>> cmp(const Tensor &t, std::size_t dim, Op op) {
  if (t.empty())
    throw std::domain_error("cmp: empty tensor.");
  auto &p = t.p;
  const std::size_t n = p->shape.size();
  if (dim >= n)
    throw std::out_of_range(std::format("cmp: dim {} is out of bounds {}", dim, n));

  std::vector<std::size_t> new_size;
  new_size.reserve(n - 1);
  for (std::size_t i = 0; i < n; i++)
    if (i != dim)
      new_size.push_back(p->shape[i]);

  Tensor ret;
  if (new_size.empty())
    ret = Tensor(p->data[0]);
  else
    ret.set_dims(std::move(new_size), false);
  std::vector<std::size_t> indices(ret.p->num_el);

  auto &data = p->data, &rdata = ret.p->data;
  auto &strides = p->strides;
  auto &shape = p->shape, &rshape = ret.p->shape;

  for (std::size_t out = 0, itr = ret.p->num_el; out < itr; out++) {
    std::size_t offset = 0, tmp = out;

    for (std::size_t i = n, j = rshape.size(); i-- > 0;) {
      if (i == dim)
        continue;
      j--;
      const std::size_t c = tmp % rshape[j];
      tmp /= rshape[j];
      offset += c * strides[i];
    }

    auto val = data[offset];
    std::size_t idx = 0;
    for (std::size_t k = 1; k < shape[dim]; k++) {
      if (auto nval = data[offset + k * strides[dim]]; op(nval, val)) {
        val = nval;
        idx = k;
      }
    }
    rdata[out] = val;
    indices[out] = idx;
  }

  return { std::move(ret), std::move(indices) };
}

// Applies `op(data[i], b[offset])` in place, with `b` broadcast into `*this`.
// Checks if `b` can be broadcasted into `this`; no shape change.
template <typename Op>
  requires requires(Op op, dtype x) {
    { op(x, x) } -> std::convertible_to<dtype>;
  }
[[nodiscard]] Tensor &binary_inplace(Tensor &a, const Tensor &b, Op op) {
  std::vector<std::size_t> scratch;
  std::span<const std::size_t> bs = b.p->strides;
  if (b.p->shape != a.p->shape) {
    scratch = Detail::aligned_strides(b.p, a.p->shape);
    bs = scratch;
  }

  auto &ashape = a.p->shape;
  auto &adata = a.p->data, &bdata = b.p->data;
  for (std::size_t i = 0, n = a.p->num_el; i < n; i++) {
    std::size_t off = 0, tmp = i;
    for (std::size_t k = ashape.size(); k-- > 0;) {
      const std::size_t c = tmp % ashape[k];
      tmp /= ashape[k];
      off += c * bs[k];
    }

    adata[i] = op(adata[i], bdata[off]);
  }
  return a;
}

// Returns a copy of `t` with `op(v, x)` applied to every element.
//
// Throws `std::invalid_argument` if `t` is empty.
template <typename Op>
  requires requires(Op op, dtype x) {
    { op(x, x) } -> std::convertible_to<dtype>;
  }
[[nodiscard]] Tensor binary_scalar(const Tensor &t, const dtype x, Op op) {
  auto r = t.clone();
  std::ranges::for_each(r.p->data, [&](dtype &v) { v = op(v, x); });
  return r;
}

// Applies `op(v, x)` to every element of `t` in-place and returns `t`.
// No autograd checks are performed here; callers must have validated that
// `t` is mutable.
template <typename Op>
  requires requires(Op op, dtype x) {
    { op(x, x) } -> std::convertible_to<dtype>;
  }
[[nodiscard]] Tensor &binary_inplace(Tensor &t, const dtype x, Op op) {
  std::ranges::for_each(t.p->data, [&](dtype &v) { v = op(v, x); });
  return t;
}

// Applies `f` to every element of `x` in place.
//
// `f` takes `dtype` or `dtype &` as input.
template <typename F>
  requires requires(F f, dtype x) {
    { f(x) } -> std::convertible_to<dtype>;
  }
[[nodiscard]] Tensor map_(Tensor &x, F f) {
  std::ranges::for_each(x.p->data, [f](dtype &v) { v = f(v); });
  return x;
}

// Applies `f` to every element of `x` and returns a copy.
// `f` takes `dtype` or `dtype &` as input.
// The result is a leaf.
template <typename F>
  requires requires(F f, dtype x) {
    { f(x) } -> std::convertible_to<dtype>;
  }
[[nodiscard]] Tensor map(const Tensor &x, F f) {
  Tensor r = x.clone();
  return map_(r, f);
}

// Applies `f` to every element of `x` in place.
//
// `f` takes index and value as inputs.
template <typename F>
  requires requires(F f, std::size_t idx, dtype x) {
    { f(idx, x) } -> std::convertible_to<dtype>;
  }
[[nodiscard]] Tensor map_(Tensor &x, F f) {
  dtype *d = x.p->data.data();
  for (std::size_t i = 0, n = x.p->num_el; i < n; i++)
    d[i] = f(i, d[i]);
  return x;
}

// Applies `f` to every element of `x` and returns a copy.
// `f` takes index and value as inputs.
// The result is a leaf.
template <typename F>
  requires requires(F f, std::size_t idx, dtype x) {
    { f(idx, x) } -> std::convertible_to<dtype>;
  }
[[nodiscard]] Tensor map(const Tensor &x, F f) {
  Tensor r = x.clone();
  return map_(r, f);
}

// True if `strides` are the contiguous row-major strides of `shape`.
[[nodiscard]] inline bool valid_strides(const std::shared_ptr<Impl> &p) {
  const auto &strides = p->strides;
  const auto &shape = p->shape;
  if (strides.size() != shape.size())
    return false;
  for (std::size_t i = shape.size(), acc = 1; i-- > 0;) {
    if (strides[i] != acc)
      return false;
    acc *= shape[i];
  }
  return true;
}

// Row-major strides for `shape`.
[[nodiscard]] inline std::vector<std::size_t> compute_strides(const std::vector<std::size_t> &shape) {
  std::vector<std::size_t> strides(shape.size());
  std::size_t acc = 1;
  for (std::size_t i = shape.size(); i-- > 0;) {
    strides[i] = acc;
    acc *= shape[i];
  }
  return strides;
}
} // namespace NN::Detail
