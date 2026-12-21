module nn.modules;

import std;

void NN::Module::save(const std::filesystem::path &path) const { Serial::save(*this, path); }

void NN::Module::load(const std::filesystem::path &path) { Serial::load(*this, path); }
