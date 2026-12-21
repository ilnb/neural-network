export module nn.modules:sigmoid;

import std;
import nn.activations;
import nn.tensor;
import :base;

export namespace NN {
struct Sigmoid : ModuleBase<Sigmoid> {
  [[nodiscard]] Tensor forward(const Tensor &x) override { return Act::sigmoid(x); }
};
} // namespace NN
