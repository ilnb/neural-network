export module nn.modules:relu;

import std;
import nn.activations;
import :base;
import nn.tensor;

export namespace NN {
struct ReLU : ModuleBase<ReLU> {
  [[nodiscard]] Tensor forward(const Tensor &x) override { return Act::relu(x); }
};
} // namespace NN
