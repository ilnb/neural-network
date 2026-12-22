module;
#if __has_include(<__config>) // libc++'s std module doesn't export <meta>
#include <meta>
#endif

export module nn.modules:conv2d;

import std;
import nn.tensor;
import :base;

export namespace NN {
struct Conv2d : ModuleBase<Conv2d> {
  struct Config {
    std::size_t stride = 1;
    std::size_t padding = 0;
    std::size_t dilation = 1;
    [[= CfgOfAnn{ std::define_static_string("b") }]] bool bias = true;
    u32 seed = std::random_device{}();
  };

  [[= ParamAnn{}]] Tensor w;
  [[= ParamAnn{ .cfg = true }]] Tensor b;
  std::size_t in_channels, out_channels;
  std::size_t kernel_h, kernel_w;
  Config cfg;
  std::mt19937 rng;

  // Recycled im2col buffers. Forward takes from here and backward puts
  // it back. Shared so a backward that outlives the module cant dangle.
  std::shared_ptr<std::vector<std::shared_ptr<Tensor>>> col_pool = std::make_shared<std::vector<std::shared_ptr<Tensor>>>();

  // N x C_out x H x W initialization
  Conv2d(std::size_t in, std::size_t out, std::size_t kernel_h, std::size_t kernel_w, const Config &c)
      : in_channels(in), out_channels(out), kernel_h(kernel_h), kernel_w(kernel_w), cfg(c), rng(cfg.seed) {
    w.set_dims(out, in, kernel_h, kernel_w);
    if (cfg.bias)
      b.set_dims(out);

    std::normal_distribution dist(dtype(0), dtype(2) / (in * kernel_h * kernel_w));
    std::ranges::generate(w.p->data, [&]() { return dist(rng); });

    w.set_requires_grad(true);
    if (cfg.bias)
      b.set_requires_grad(true);
  }

  Conv2d(std::size_t in, std::size_t out, std::size_t kernel, const Config &c) : Conv2d(in, out, kernel, kernel, c) {}

  Conv2d(std::size_t in, std::size_t out, std::size_t kernel_h, std::size_t kernel_w) : Conv2d(in, out, kernel_h, kernel_w, {}) {}

  Conv2d(std::size_t in, std::size_t out, std::size_t kernel) : Conv2d(in, out, kernel, kernel) {}

  [[nodiscard]] Tensor forward(const Tensor &x) override;
};
} // namespace NN
