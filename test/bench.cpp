// SPDX-License-Identifier: MIT
// Single-thread timing of the phases on synthetic frames: bench [width height frames]
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <vector>

#include "core/engine.hpp"

using namespace fd;

namespace {

double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Smooth texture with grain, shifted by `shift` pixels per frame and with a per-frame gain (flicker).
Frame synth(int w, int h, int t, unsigned seed) {
  Frame f;
  std::mt19937 rng(seed + unsigned(t));
  std::normal_distribution<float> grain(0.0f, 0.01f);
  const float gain = 1.0f + 0.05f * float(std::sin(t * 2.1));
  for (int p = 0; p < 3; p++) f.plane[p].resize(size_t(w) * h);
  for (int y = 0; y < h; y++) {
    for (int x = 0; x < w; x++) {
      const float u = float(x) + 1.5f * float(t), v = float(y) + 0.5f * float(t);
      const float base = 0.5f + 0.2f * std::sin(u * 0.05f) * std::cos(v * 0.04f) + 0.1f * std::sin((u + v) * 0.13f);
      const size_t i = size_t(y) * w + x;
      f.plane[0][i] = base * gain + grain(rng);
      f.plane[1][i] = 0.05f * std::sin(u * 0.02f) * gain;
      f.plane[2][i] = 0.05f * std::cos(v * 0.03f) * gain;
    }
  }
  return f;
}

}  // namespace

int main(int argc, char** argv) {
  const int w = argc > 2 ? std::atoi(argv[1]) : 1280, h = argc > 2 ? std::atoi(argv[2]) : 720;
  const int frames = argc > 3 ? std::atoi(argv[3]) : 3;
  const int opt = argc > 4 ? std::atoi(argv[4]) : -1;
  const KernelTable* kp = nullptr;
  Isa isa;
  if (!selectKernels(opt, &kp, &isa)) {
    std::printf("opt %d not available\n", opt);
    return 1;
  }
  const KernelTable& k = *kp;
  std::printf("kernels %s\n", isaName(isa));
  std::vector<Frame> clip;
  for (int t = 0; t < 2 * kRadius + 1; t++) clip.push_back(synth(w, h, t, 1));
  std::vector<const Frame*> win;
  for (const Frame& f : clip) win.push_back(&f);

  double t0 = now();
  const Flow one = denseFlow(k, clip[5].plane[0].data(), clip[6].plane[0].data(), w, h, 0);
  const double flowSec = now() - t0;

  // All flows precomputed so that process() times only the accumulation and the detail transfer.
  std::vector<std::shared_ptr<const Flow>> fwd(clip.size()), bwd(clip.size());
  const FlowFn flow = [&](int a, int b, const float* la, const float* lb) {
    auto& slot = b > a ? fwd[size_t(a)] : bwd[size_t(a)];
    if (!slot) slot = std::make_shared<const Flow>(denseFlow(k, la, lb, w, h, 0));
    return slot;
  };
  Settings s;
  Geometry g;
  g.width = w;
  g.height = h;
  Frame out;
  process(k, s, g, win, 5, clip[5], flow, out);  // warms the flow slots
  t0 = now();
  for (int i = 0; i < frames; i++) process(k, s, g, win, 5, clip[5], flow, out);
  const double processSec = (now() - t0) / frames;

  Frame copy = clip[5];
  float* planes[3] = {copy.plane[0].data(), copy.plane[1].data(), copy.plane[2].data()};
  t0 = now();
  gaussian(k, planes, 3, w, h, detailSigma(w, h, 100.0));
  const double gaussSec = now() - t0;

  std::printf("%dx%d  flow %.1f ms (x2 per output frame)  accumulate+transfer %.1f ms  (of which gaussian %.1f ms)\n",
              w, h, flowSec * 1000, processSec * 1000, gaussSec * 1000);
  std::printf("flow level size %dx%d, checksum %.6f\n", one.width, one.height, double(out.plane[0][size_t(w) * h / 2]));
  return 0;
}
