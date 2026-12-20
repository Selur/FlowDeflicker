// SPDX-License-Identifier: MIT
// Every kernel tier this CPU runs against the C kernels on random data: the results must be identical bit for bit.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "core/kernels.hpp"

using namespace fd;

namespace {

std::mt19937 rng(12345);

std::vector<float> random(size_t n, float lo, float hi) {
  std::uniform_real_distribution<float> d(lo, hi);
  std::vector<float> v(n);
  for (float& x : v) x = d(rng);
  return v;
}

int failures = 0;

void check(const char* tier, const char* name, const void* a, const void* b, size_t bytes) {
  if (std::memcmp(a, b, bytes) != 0) {
    std::printf("FAIL %s %s\n", tier, name);
    failures++;
  }
}

void testTier(const char* tier, const KernelTable& t, const KernelTable& c) {
  // Odd sizes so that every vector loop has a remainder.
  for (const std::pair<int, int>& size : {std::pair<int, int>{37, 23}, {4, 4}, {101, 9}}) {
    const int w = size.first, h = size.second;
    const size_t hw = size_t(w) * h;
    const std::vector<float> img = random(hw, 0.0f, 1.0f), img2 = random(hw, 0.0f, 1.0f);
    const std::vector<float> flow = random(2 * hw, -6.0f, 6.0f), dual4 = random(4 * hw, -0.3f, 0.3f);
    const std::vector<float> diff = random(hw, 1e-6f, 1.0f);

    std::vector<float> o1(4 * hw), o2(4 * hw);
    t.warp(img.data(), flow.data(), o1.data(), w, h);
    c.warp(img.data(), flow.data(), o2.data(), w, h);
    check(tier, "warp", o1.data(), o2.data(), hw * 4);

    t.diffusion(img.data(), o1.data(), w, h);
    c.diffusion(img.data(), o2.data(), w, h);
    check(tier, "diffusion", o1.data(), o2.data(), hw * 4);

    std::vector<float> m1(5 * hw), m2(5 * hw);
    LevelArgs la{w, h, img.data(), img2.data(), flow.data(), diff.data(),
                 m1.data(), m1.data() + hw, m1.data() + 2 * hw, m1.data() + 3 * hw, m1.data() + 4 * hw};
    t.linearize(la);
    LevelArgs lc = la;
    lc.ma = m2.data();
    lc.mc = m2.data() + hw;
    lc.mb = m2.data() + 2 * hw;
    lc.rx = m2.data() + 3 * hw;
    lc.ry = m2.data() + 4 * hw;
    c.linearize(lc);
    check(tier, "linearize", m1.data(), m2.data(), 5 * hw * 4);

    t.primal(flow.data(), dual4.data(), m1.data(), m1.data() + hw, m1.data() + 2 * hw, m1.data() + 3 * hw,
             m1.data() + 4 * hw, o1.data(), w, h, 0.5f);
    c.primal(flow.data(), dual4.data(), m1.data(), m1.data() + hw, m1.data() + 2 * hw, m1.data() + 3 * hw,
             m1.data() + 4 * hw, o2.data(), w, h, 0.5f);
    check(tier, "primal", o1.data(), o2.data(), 2 * hw * 4);

    t.dual(flow.data(), dual4.data(), diff.data(), o1.data(), w, h, 0.5f, 0.99f);
    c.dual(flow.data(), dual4.data(), diff.data(), o2.data(), w, h, 0.5f, 0.99f);
    check(tier, "dual", o1.data(), o2.data(), 4 * hw * 4);

    for (int last = 0; last < 2; last++) {
      t.rofReconstruct(img.data(), dual4.data(), o1.data(), w, h, 0.5f, 0.25f, last);
      c.rofReconstruct(img.data(), dual4.data(), o2.data(), w, h, 0.5f, 0.25f, last);
      check(tier, "rofReconstruct", o1.data(), o2.data(), hw * 4);
    }
    t.rofDual(img.data(), dual4.data(), o1.data(), w, h, 1.0f);
    c.rofDual(img.data(), dual4.data(), o2.data(), w, h, 1.0f);
    check(tier, "rofDual", o1.data(), o2.data(), 2 * hw * 4);

    t.median3(img.data(), o1.data(), w, h);
    c.median3(img.data(), o2.data(), w, h);
    check(tier, "median3", o1.data(), o2.data(), hw * 4);

    const int dw = w * 2 + 1, dh = h / 2 + 1;
    std::vector<float> r1(size_t(dw) * dh), r2(size_t(dw) * dh);
    t.resize(img.data(), w, h, r1.data(), dw, dh);
    c.resize(img.data(), w, h, r2.data(), dw, dh);
    check(tier, "resize", r1.data(), r2.data(), r1.size() * 4);

    const std::vector<float> taps = random(9, 0.0f, 0.2f);
    for (int stride : {1, 4}) {
      const int ow = (w - 1) / stride + 1;
      const std::vector<float> padded = random(size_t(w + 9 + stride), -1.0f, 1.0f);
      t.convolveRow(padded.data(), o1.data(), ow, taps.data(), 9, stride);
      c.convolveRow(padded.data(), o2.data(), ow, taps.data(), 9, stride);
      check(tier, "convolveRow", o1.data(), o2.data(), size_t(ow) * 4);
    }
    std::copy(img.begin(), img.end(), o1.begin());
    std::copy(img.begin(), img.end(), o2.begin());
    t.axpy(o1.data(), img2.data(), 0.37f, int(hw));
    c.axpy(o2.data(), img2.data(), 0.37f, int(hw));
    check(tier, "axpy", o1.data(), o2.data(), hw * 4);

    std::vector<int> q(4 * size_t(w));
    for (size_t i = 0; i < q.size(); i++) q[i] = int(rng() % unsigned(w));
    const std::vector<float> wq = random(4 * size_t(w), 0.0f, 1.0f);
    t.gather4(img.data(), q.data(), wq.data(), o1.data(), w);
    c.gather4(img.data(), q.data(), wq.data(), o2.data(), w);
    check(tier, "gather4", o1.data(), o2.data(), size_t(w) * 4);

    std::vector<uint8_t> b8(hw), c8(hw);
    std::vector<uint16_t> b16(hw), c16(hw);
    for (size_t i = 0; i < hw; i++) {
      b8[i] = uint8_t(rng());
      b16[i] = uint16_t(rng() & 1023);
    }
    t.load8(b8.data(), o1.data(), int(hw), 128.0f, 1.0f / 255.0f);
    c.load8(b8.data(), o2.data(), int(hw), 128.0f, 1.0f / 255.0f);
    check(tier, "load8", o1.data(), o2.data(), hw * 4);
    t.load16(b16.data(), o1.data(), int(hw), 0.0f, 1.0f / 1023.0f);
    c.load16(b16.data(), o2.data(), int(hw), 0.0f, 1.0f / 1023.0f);
    check(tier, "load16", o1.data(), o2.data(), hw * 4);
    const std::vector<float> wide = random(hw, -0.2f, 1.2f);
    t.store8(wide.data(), b8.data(), int(hw), 255.0f, 0.0f, 255);
    c.store8(wide.data(), c8.data(), int(hw), 255.0f, 0.0f, 255);
    check(tier, "store8", b8.data(), c8.data(), hw);
    t.store16(wide.data(), b16.data(), int(hw), 1023.0f, 0.0f, 1023);
    c.store16(wide.data(), c16.data(), int(hw), 1023.0f, 0.0f, 1023);
    check(tier, "store16", b16.data(), c16.data(), hw * 2);

    // accumulation, both field layouts, with and without chroma, first and later lags
    for (int shift = 0; shift < 2; shift++) {
      const int fw = shift ? w / 2 : w, fh = shift ? h / 2 : h;
      if (fw < 1 || fh < 1) continue;
      const std::vector<float> field = random(2 * size_t(fw) * fh, -4.0f, 4.0f);
      const std::vector<float> u = random(hw, -0.5f, 0.5f), v = random(hw, -0.5f, 0.5f);
      for (int chroma = 0; chroma < 2; chroma++) {
        for (int first = 0; first < 2; first++) {
          std::vector<float> s1(9 * hw), s2;
          const std::vector<float> pos = random(2 * hw, -3.0f, float(w) + 3.0f);
          for (size_t i = 0; i < hw; i++) {
            s1[i] = pos[i];
            s1[hw + i] = pos[hw + i];
            s1[7 * hw + i] = 1.0f;
            s1[8 * hw + i] = 1.0f;
          }
          s2 = s1;
          auto args = [&](std::vector<float>& s) {
            LagArgs a{};
            a.w = w;
            a.h = h;
            a.field = field.data();
            a.fw = fw;
            a.fh = fh;
            a.shift = shift;
            a.sx = shift ? 2.0f : 1.0f;
            a.sy = a.sx;
            a.centreY = img.data();
            a.nY = img2.data();
            a.nU = chroma ? u.data() : nullptr;
            a.nV = chroma ? v.data() : nullptr;
            a.posX = s.data();
            a.posY = s.data() + hw;
            a.accY = s.data() + 2 * hw;
            a.accU = s.data() + 3 * hw;
            a.accV = s.data() + 4 * hw;
            a.sumY = s.data() + 7 * hw;
            a.sumC = s.data() + 8 * hw;
            a.first = first;
            a.tw = 0.857375f;
            a.luma = 0.1f;
            a.chroma = 0.07f;
            a.motion = 50.0f;
            return a;
          };
          t.accumulate(args(s1), 0, h);
          c.accumulate(args(s2), 0, h);
          check(tier, "accumulate", s1.data(), s2.data(), s1.size() * 4);
        }
      }
    }
  }
}

}  // namespace

int main() {
  const KernelTable* c = nullptr;
  Isa isa;
  selectKernels(0, &c, &isa);
  int tested = 0;
  for (int opt = 1; opt <= 5; opt++) {
    const KernelTable* t = nullptr;
    if (!selectKernels(opt, &t, &isa)) continue;
    testTier(isaName(isa), *t, *c);
    std::printf("%s checked\n", isaName(isa));
    tested++;
  }
  std::printf("%d tiers, %d failures\n", tested, failures);
  return failures ? 1 : 0;
}
