module;
#if __has_include(<__config>) // libc++'s std module doesn't export <meta>
#include <meta>
#endif

export module nn.modules:base;

import std;
import nn.tensor;

export namespace NN {
// One named tensor in a module's state.
struct NamedTensor {
  std::string name;
  Tensor t;
};

// Annotations
struct ParamAnn {
  const char *name = nullptr;
  bool cfg = false;
};
struct BufAnn {
  const char *name = nullptr;
  bool cfg = false;
};
struct CfgOfAnn {
  const char *name = nullptr;
};

// Shared base for modules.
struct Module {
  virtual ~Module() = default;
  virtual Tensor forward(const Tensor &x) = 0;
  virtual void train(bool mode = true) { training = mode; }
  void eval() { train(false); }

  // Trainable tensors, keyed by a stable name.
  // Default: no params.
  virtual std::vector<NamedTensor> named_params() const = 0;

  // Non-trainable state that must survive a checkpoint.
  // Default: none. Never passed to an optimizer.
  virtual std::vector<NamedTensor> named_buffers() const = 0;

  // Flattened named_params, for optimizers.
  std::vector<Tensor> params() const {
    std::vector<Tensor> out;
    for (auto &[_, t] : named_params())
      out.push_back(t);
    return out;
  }

  void save(const std::filesystem::path &path) const;

  void load(const std::filesystem::path &path);

protected:
  bool training = true;
};

template <typename Derived>
struct ModuleBase : Module {
  std::vector<NamedTensor> named_params() const final { return collect<ParamAnn>(static_cast<const Derived &>(*this)); }

  std::vector<NamedTensor> named_buffers() const final { return collect<BufAnn>(static_cast<const Derived &>(*this)); }

private:
  template <typename Ann>
  static auto collect(const Derived &obj) {
    std::vector<NamedTensor> ret;
    constexpr auto info = ^^Derived;
    constexpr auto ctx = std::meta::access_context::unchecked();

    template for (constexpr auto mem : std::define_static_array(std::meta::nonstatic_data_members_of(info, ctx))) {
      constexpr auto id = std::meta::identifier_of(mem);
      constexpr auto ann = std::define_static_array(std::meta::annotations_of_with_type(mem, ^^Ann));

      if constexpr (!ann.empty()) {
        constexpr auto attr = std::meta::extract<Ann>(ann[0]);

        bool show = true;
        if constexpr (attr.cfg)
          show = cfg_enabled<mem>(obj);
        if (!show)
          continue;

        auto name = std::string(attr.name ? std::string_view(attr.name) : id);
        ret.emplace_back(std::move(name), obj.[:mem:]);
      }
    }

    return ret;
  }

  template <typename Cfg>
  static consteval std::meta::info find_cfg_mem(std::string_view name) {
    constexpr auto ctx = std::meta::access_context::unchecked();
    for (const auto m : std::meta::nonstatic_data_members_of(^^Cfg, ctx)) {
      const auto id = std::meta::identifier_of(m);
      if (id == name) {
        return m;
      }
      const auto cfg_ann = std::meta::annotations_of_with_type(m, ^^CfgOfAnn);
      if (!cfg_ann.empty()) {
        for (const auto info : cfg_ann) {
          if (std::meta::extract<CfgOfAnn>(info).name == name)
            return m;
        }
      }
    }
    throw "Matching member not found in cfg";
  }

  template <std::meta::info Mem>
  static bool cfg_enabled(const Derived &obj) {
    if constexpr (requires { obj.cfg; }) {
      constexpr auto id = std::meta::identifier_of(Mem);
      constexpr auto cfg_mem = find_cfg_mem<decltype(obj.cfg)>(id);
      return obj.cfg.[:cfg_mem:];
    } else {
      static_assert(requires { obj.cfg; }, "attribute has cfg enabled but type doens't have a cfg member");
      return true; // dummy; unreachable
    }
  }
};
} // namespace NN
