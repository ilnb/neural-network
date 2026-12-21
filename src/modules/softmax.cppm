export module nn.modules:softmax;

import std;
import nn.activations;
import nn.tensor;
import :base;

export namespace NN {
struct Softmax : ModuleBase<Softmax> {
  std::size_t dim;
  Softmax(std::size_t dim) : dim(dim) {}
  [[nodiscard]] Tensor forward(const Tensor &x) override { return Act::softmax(x, dim); }
};
} // namespace NN
