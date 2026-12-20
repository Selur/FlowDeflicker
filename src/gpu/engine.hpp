// SPDX-License-Identifier: MIT
// GPU path: the same stages as the CPU engine, on a GPU backend (gpu/backend.hpp). Working planes and flow fields
// stay on the GPU and are reused by the next frames.
#pragma once

#include <functional>
#include <memory>
#include <string>

#include "core/engine.hpp"
#include "gpu/backend.hpp"

namespace fd {
namespace gpu {

class Engine {
 public:
  Engine(std::unique_ptr<Backend> backend, const Settings& s, const Geometry& g);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  const std::string& deviceName() const;

  // Frames lo..hi whose working planes are not on the GPU yet.
  std::vector<int> missing(int lo, int hi) const;

  // Deflickers frame n of the window [lo, hi]. working(t) returns the working planes (Y, Cb, Cr) of frame t and is
  // called only for frames not on the GPU yet; source is the centre frame in the input colour space (RGB input).
  void render(int lo, int hi, int n, const std::function<std::shared_ptr<const Frame>(int)>& working,
              const Frame* source, Frame& out);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gpu
}  // namespace fd
