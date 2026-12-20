// SPDX-License-Identifier: MIT
#include "core/filter.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <thread>
#include <vector>

#include "params.hpp"

namespace fd {

namespace {

unsigned threads() { return std::max(1u, std::thread::hardware_concurrency()); }

// Frames in flight on all threads plus their windows.
size_t frameCapacity() { return size_t(2 * kRadius + 2 + threads()); }

// Two new fields per output frame.
size_t flowCapacity() { return size_t(4 * kRadius + 4 * threads()); }

}  // namespace

Filter::Filter(const Settings& s, const Format& f, int numFrames)
    : s_(s), f_(f), numFrames_(numFrames), frames_(frameCapacity()), flows_(flowCapacity()) {
  if (f.width < 2 || f.height < 2) throw std::runtime_error("frames must be at least 2x2");
  Isa isa;
  if (!selectKernels(s.opt, &k_, &isa)) throw std::runtime_error(optError(s.opt));
#if !defined(__APPLE__)
  if (s.backend == Backend::Metal) throw std::runtime_error("backend \"metal\" is only available on macOS.");
#endif
  if (s.backend != Backend::CPU) {
    Geometry g;
    g.width = f.width;
    g.height = f.height;
    g.planes = f.planes;
    g.rgb = f.rgb;
#if defined(__APPLE__)
    std::unique_ptr<gpu::Backend> api =
        s.backend == Backend::Metal ? gpu::createMetal(s.gpu) : gpu::createOpenCL(s.gpu);
#else
    std::unique_ptr<gpu::Backend> api = gpu::createOpenCL(s.gpu);
#endif
    gpu_ = std::make_unique<gpu::Engine>(std::move(api), s, g);
  }
}

std::pair<int, int> Filter::requestRange(int n) const {
  return {std::max(0, n - kRadius), std::min(numFrames_ - 1, n + kRadius)};
}

std::pair<int, int> Filter::window(int n, FrameSource& src) const {
  const auto [first, last] = requestRange(n);
  int lo = n, hi = n;
  while (lo > first && !src.sceneChangePrev(lo) && !src.sceneChangeNext(lo - 1)) lo--;
  while (hi < last && !src.sceneChangeNext(hi) && !src.sceneChangePrev(hi + 1)) hi++;
  return {lo, hi};
}

void Filter::load(const ConstPlanes& in, Frame& f) const {
  const int w = f_.width, h = f_.height;
  const size_t hw = size_t(w) * h;
  for (int p = 0; p < f_.planes; p++) {
    f.plane[p].resize(hw);
    float* o = f.plane[p].data();
    const bool chroma = !f_.rgb && p > 0;
    for (int y = 0; y < h; y++) {
      const uint8_t* row = in.ptr[p] + ptrdiff_t(y) * in.stride[p];
      float* d = o + size_t(y) * w;
      if (f_.fp) {
        std::memcpy(d, row, size_t(w) * sizeof(float));
      } else {
        const float scale = 1.0f / float((1 << f_.bits) - 1);
        const float offset = chroma ? float(1 << (f_.bits - 1)) : 0.0f;
        if (f_.bits == 8) {
          k_->load8(row, d, w, offset, scale);
        } else {
          k_->load16(reinterpret_cast<const uint16_t*>(row), d, w, offset, scale);
        }
      }
    }
  }
}

void Filter::store(const Frame& f, Planes out) const {
  const int w = f_.width, h = f_.height;
  for (int p = 0; p < f_.planes; p++) {
    const float* s = f.plane[p].data();
    const bool chroma = !f_.rgb && p > 0;
    for (int y = 0; y < h; y++) {
      uint8_t* row = out.ptr[p] + ptrdiff_t(y) * out.stride[p];
      const float* src = s + size_t(y) * w;
      if (f_.fp) {
        std::memcpy(row, src, size_t(w) * sizeof(float));
      } else {
        const int maximum = (1 << f_.bits) - 1;
        const float scale = float(maximum);
        const float offset = chroma ? float(1 << (f_.bits - 1)) : 0.0f;
        if (f_.bits == 8) {
          k_->store8(src, row, w, scale, offset, maximum);
        } else {
          k_->store16(src, reinterpret_cast<uint16_t*>(row), w, scale, offset, maximum);
        }
      }
    }
  }
}

void Filter::render(int n, FrameSource& src, Planes out) {
  const std::pair<int, int> win = window(n, src);
  const int lo = win.first, hi = win.second;
  const int count = hi - lo + 1;
  const size_t hw = size_t(f_.width) * size_t(f_.height);
  if (gpu_) {
    // Working planes are made only for frames the GPU does not hold yet.
    const auto working = [&](int t) {
      auto f = std::make_shared<Frame>();
      if (f_.rgb) {
        Frame rgb;
        load(src.planes(t), rgb);
        toWorking(rgb, hw, *f);
      } else {
        load(src.planes(t), *f);
      }
      return std::shared_ptr<const Frame>(std::move(f));
    };
    // made before the GPU lock is taken, each frame once across threads
    std::map<int, std::shared_ptr<const Frame>> ready;
    for (int t : gpu_->missing(lo, hi)) ready.emplace(t, frames_.get(t, [&] { return working(t); }));
    const auto prepared = [&](int t) {
      const auto it = ready.find(t);
      return it != ready.end() ? it->second : frames_.get(t, [&] { return working(t); });
    };
    Frame centreSource, result;
    if (f_.rgb) load(src.planes(n), centreSource);
    gpu_->render(lo, hi, n, prepared, f_.rgb ? &centreSource : nullptr, result);
    store(result, out);
    return;
  }
  // Working planes of every window frame (cached); the centre also in the input colour space.
  Frame centreSource;
  std::vector<SharedCache<int, Frame>::Ptr> work(static_cast<size_t>(count));
  std::vector<const Frame*> ptrs(static_cast<size_t>(count));
  for (int j = 0; j < count; j++) {
    const int t = lo + j;
    work[size_t(j)] = frames_.get(t, [&] {
      auto f = std::make_shared<Frame>();
      if (f_.rgb) {
        Frame rgb;
        load(src.planes(t), rgb);
        toWorking(rgb, hw, *f);
        if (t == n) centreSource = std::move(rgb);
      } else {
        load(src.planes(t), *f);
      }
      return std::shared_ptr<const Frame>(std::move(f));
    });
    ptrs[size_t(j)] = work[size_t(j)].get();
  }
  if (f_.rgb && centreSource.plane[0].empty()) load(src.planes(n), centreSource);
  Geometry g;
  g.width = f_.width;
  g.height = f_.height;
  g.planes = f_.planes;
  g.rgb = f_.rgb;
  const int movement = s_.movement, w = f_.width, h = f_.height;
  const KernelTable& k = *k_;
  const FlowFn flow = [&](int a, int b, const float* la, const float* lb) {
    return flows_.get(std::make_pair(lo + a, lo + b),
                      [&] { return std::make_shared<const Flow>(pairFlow(k, la, lb, w, h, movement)); });
  };
  Frame result;
  process(k, s_, g, ptrs, n - lo, f_.rgb ? centreSource : *ptrs[size_t(n - lo)], flow, result);
  store(result, out);
}

}  // namespace fd
