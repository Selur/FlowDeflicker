// SPDX-License-Identifier: MIT
// Flow quality per movement setting: for each pair of neighbouring frames of a raw float luma sequence, the warp error
// mean |A(x) - B(x + flow(x))| (8-bit units) of the flow from A to B with movement 0, 1 and 2, and the motion size.
// flow_probe <frames.f32> <width> <height> <frames> [opt]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "core/engine.hpp"

using namespace fd;

namespace {

float sampleClamp(const float* p, int w, int h, float x, float y) {
  const float fx = std::floor(x), fy = std::floor(y);
  const int x0 = int(fx), y0 = int(fy);
  const float ax = x - fx, ay = y - fy;
  const int xa = std::clamp(x0, 0, w - 1), xb = std::clamp(x0 + 1, 0, w - 1);
  const int ya = std::clamp(y0, 0, h - 1), yb = std::clamp(y0 + 1, 0, h - 1);
  const float top = p[ya * w + xa] + (p[ya * w + xb] - p[ya * w + xa]) * ax;
  const float bottom = p[yb * w + xa] + (p[yb * w + xb] - p[yb * w + xa]) * ax;
  return top + (bottom - top) * ay;
}

// Warp error at full resolution; the half-resolution flow is replicated and doubled as in the engine. Pixels that
// land outside B are left out.
double warpError(const float* a, const float* b, const Flow& f, int w, int h, double* magnitude) {
  double sum = 0.0, mag = 0.0;
  size_t n = 0;
  const size_t fhw = size_t(f.width) * f.height;
  for (int y = 0; y < h; y++) {
    for (int x = 0; x < w; x++) {
      const int hx = std::min(x / 2, f.width - 1), hy = std::min(y / 2, f.height - 1);
      const float u = f.data[size_t(hy) * f.width + hx] * 2.0f, v = f.data[fhw + size_t(hy) * f.width + hx] * 2.0f;
      mag += std::sqrt(double(u) * u + double(v) * v);
      const float tx = float(x) + u, ty = float(y) + v;
      if (tx < 0 || ty < 0 || tx > float(w - 1) || ty > float(h - 1)) continue;
      sum += std::fabs(double(a[size_t(y) * w + x]) - sampleClamp(b, w, h, tx, ty));
      n++;
    }
  }
  *magnitude = mag / (double(w) * h);
  return n ? sum / double(n) * 255.0 : 0.0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) {
    std::fprintf(stderr, "flow_probe <frames.f32> <width> <height> <frames> [opt]\n");
    return 2;
  }
  const int w = std::atoi(argv[2]), h = std::atoi(argv[3]), n = std::atoi(argv[4]);
  const int opt = argc > 5 ? std::atoi(argv[5]) : -1;
  const KernelTable* k = nullptr;
  Isa isa;
  if (!selectKernels(opt, &k, &isa)) return 2;
  std::FILE* f = std::fopen(argv[1], "rb");
  if (!f) return 2;
  const size_t hw = size_t(w) * h;
  std::vector<float> frames(hw * size_t(n));
  if (std::fread(frames.data(), sizeof(float), frames.size(), f) != frames.size()) return 2;
  std::fclose(f);
  std::printf("pair,err_slow,err_moderate,err_fast,motion_slow,motion_fast\n");
  for (int i = 0; i + 1 < n; i++) {
    const float* a = frames.data() + hw * size_t(i);
    const float* b = frames.data() + hw * size_t(i + 1);
    double err[3], mag[3];
    for (int m = 0; m < 3; m++) {
      const Flow flow = denseFlow(*k, a, b, w, h, m);
      err[m] = warpError(a, b, flow, w, h, &mag[m]);
    }
    std::printf("%d,%.4f,%.4f,%.4f,%.3f,%.3f\n", i, err[0], err[1], err[2], mag[0], mag[2]);
    std::fflush(stdout);
  }
  return 0;
}
