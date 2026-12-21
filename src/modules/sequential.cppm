export module nn.modules:sequential;

import std;
import nn.tensor;
import :base;

export namespace NN {
struct Sequential : Module {
  std::vector<std::unique_ptr<Module>> modules;

  Sequential() = default;

  template <typename... M>
    requires((not std::same_as<std::remove_cvref_t<M>, Sequential>) and ...)
  Sequential(M &&...args) {
    (modules.push_back(std::make_unique<std::remove_cvref_t<M>>(std::forward<M>(args))), ...);
  }

  template <typename M>
    requires(not std::same_as<std::remove_cvref_t<M>, Sequential>)
  Sequential(std::initializer_list<M> l) {
    for (auto &&m : l)
      modules.push_back(std::make_unique<std::remove_cvref_t<M>>(m));
  }

  std::size_t size() const { return modules.size(); }

  Module &at(std::size_t i) { return *modules.at(i); }

  const Module &at(std::size_t i) const { return *modules.at(i); }

  Module &operator[](std::size_t i) { return *modules[i]; }

  const Module &operator[](std::size_t i) const { return *modules[i]; }

  Tensor operator()(const Tensor &x) { return forward(x); }

  [[nodiscard]] Tensor forward(const Tensor &x) override;

  std::vector<NamedTensor> named_params() const override;

  std::vector<NamedTensor> named_buffers() const override;

  void train(bool mode = true) override;
};
} // namespace NN
