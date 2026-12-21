export module nn.modules:maxpool2d;

import std;
import nn.tensor;
import :base;

export namespace NN {
struct MaxPool2d : ModuleBase<MaxPool2d> {
  struct Config {
    // 0 means use kernel size
    std::size_t stride_h = 0;
    std::size_t stride_w = 0;
  };

  std::size_t kernel_h, kernel_w;
  std::size_t stride_h, stride_w;

  MaxPool2d(std::size_t kernel_h, std::size_t kernel_w, const Config &c)
      : kernel_h(kernel_h), kernel_w(kernel_w), stride_h(c.stride_h ? c.stride_h : kernel_h), stride_w(c.stride_w ? c.stride_w : kernel_w) {
    if (!kernel_h or !kernel_w)
      throw std::invalid_argument("MaxPool2d: kernel size should be > 0.");
  }

  MaxPool2d(std::size_t kernel_h, std::size_t kernel_w) : MaxPool2d(kernel_h, kernel_w, {}) {}

  explicit MaxPool2d(std::size_t kernel) : MaxPool2d(kernel, kernel) {}

  [[nodiscard]] Tensor forward(const Tensor &x) override;
};
} // namespace NN
