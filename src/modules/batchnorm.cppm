export module nn.modules:batchnorm;

import std;
import nn.tensor;
import nn.autograd;
import :base;

using NN::Autograd::GradFn, NN::Autograd::accumulate;

export namespace NN {
// Shared base for BatchNorm1d and BatchNorm2d.
//
// Normalizes every axis except the channel axis (axis 1). A rank `r` input
// `{N, C, ...}` is reduced to per-channel statistics; the remaining axes are
// pooled, so `BatchNorm1d` on `{N, C, L}` and `BatchNorm2d` on
// `{N, C, H, W}` share the same math.
//
// In training mode the layer uses batch statistics and updates the running
// buffers. In eval mode it uses the running buffers. The forward pass is
// differentiable in both modes; `gamma` and `beta` are the only parameters.
//
// The forward and backward are fused because the tensor API has no
// tensor-tensor division or reciprocal. With `mu` the batch mean and `var`
// the biased batch variance, `xhat = (x - mu) / sqrt(var + eps)`,
// `y = gamma * xhat + beta`, and
//
// ```
// dbeta[c]  = sum dz
// dgamma[c] = sum dz * xhat
// dx        = gamma * inv_std * (dz - dbeta / n - xhat * dgamma / n)
// ```
//
// where `n` is the number of elements per channel. `running_var` is updated
// with the unbiased variance `n / (n - 1) * var`, matching PyTorch; the
// correction is skipped when `n == 1`.
//
// A graph supports one backward pass, like every other module.
struct BatchNorm : ModuleBase<BatchNorm> {
  struct Config {
    dtype mom = 0.1, eps = 1e-5;
  };

  std::size_t channels;
  [[= ParamAnn{}]] Tensor gamma, beta;
  [[= BufAnn{}]] Tensor running_mean, running_var;
  Config cfg;

  // Creates a layer for `n` channels.
  //
  // `gamma` starts at 1, `beta` at 0, `running_mean` at 0 and
  // `running_var` at 1.
  //
  // Throws `std::invalid_argument` if `n == 0`, `mom` is not finite or not
  // in `[0, 1]`, or `eps` is not finite or not positive.
  BatchNorm(std::size_t n, const Config &c) : channels(n), gamma({ n }), beta({ n }), running_mean({ n }), running_var({ n }), cfg(c) {
    if (channels == 0)
      throw std::invalid_argument("BatchNorm: n should be > 0.");
    if (!std::isfinite(cfg.mom) or cfg.mom < 0 or 1 < cfg.mom)
      throw std::invalid_argument(std::format("BatchNorm: momentum {} should be in [0, 1].", cfg.mom));
    if (!std::isfinite(cfg.eps) or cfg.eps <= 0)
      throw std::invalid_argument(std::format("BatchNorm: eps {} should be a positive real number.", cfg.eps));

    std::ranges::fill(gamma.p->data, dtype(1));
    std::ranges::fill(running_var.p->data, dtype(1));

    gamma.set_requires_grad(true);
    beta.set_requires_grad(true);
  }

  Tensor forward(const Tensor &x) final;

protected:
  // True if the derived layer accepts an input of this rank.
  virtual bool accepts(std::size_t rank) const = 0;

  // Message used when `accepts` rejects the rank.
  virtual const char *expected() const = 0;
};

// BatchNorm over the channel axis of `{N, C}` or `{N, C, L}`.
//
// In `{N, C, L}` every channel is normalized over both `N` and `L`, which is
// the PyTorch convention for `nn.BatchNorm1d` on 3D input.
struct BatchNorm1d : BatchNorm {
  BatchNorm1d(std::size_t n, const Config &c = {}) : BatchNorm(n, c) {}

protected:
  bool accepts(std::size_t rank) const override { return rank == 2 or rank == 3; }
  const char *expected() const override { return "BatchNorm1d expects a rank 2 {N, C} or rank 3 {N, C, L} input."; }
};

// BatchNorm over the channel axis of `{N, C, H, W}`.
//
// Every channel is normalized over all of `N`, `H` and `W`.
struct BatchNorm2d : BatchNorm {
  BatchNorm2d(std::size_t n, const Config &c = {}) : BatchNorm(n, c) {}

protected:
  bool accepts(std::size_t rank) const override { return rank == 4; }
  const char *expected() const override { return "BatchNorm2d expects a rank 4 {N, C, H, W} input."; }
};
} // namespace NN
