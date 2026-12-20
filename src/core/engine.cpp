// SPDX-License-Identifier: MIT
#include "core/engine.hpp"
#include "core/plan.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace fd {

std::vector<std::pair<int, int>> pyramidSizes(int h, int w, int movement) {
  const int minimum = movement == 2 ? 4 : movement == 1 ? 16 : 32;
  const int count = std::max(1, int(std::floor(std::log2(double(std::min(h, w)) / 4))) + 1);
  std::vector<std::pair<int, int>> sizes{{h, w}};
  for (int i = 0; i < count - 1; i++) {
    std::pair<int, int> next{(sizes.back().first + 1) / 2, (sizes.back().second + 1) / 2};
    if (std::min(next.first, next.second) < minimum) break;
    sizes.push_back(next);
  }
  return sizes;
}

std::vector<float> gaussianTaps(float sigma) {
  if (sigma < 0.01f || sigma * sigma < 0.0001f) return {1.0f};
  const float tail = std::sqrt(-2.0f * std::log(float(double(sigma / 65536.0f) * 2.5066282746310002)));
  const int radius = std::min(255, int(std::ceil(double(sigma * tail))));
  const int taps = 2 * radius + 1;
  const float inverse = 1.0f / (2.0f * sigma * sigma);
  std::vector<float> k(static_cast<size_t>(taps));
  double total = 0.0;
  for (int i = 0; i < taps; i++) {
    const float p = float(i - radius);
    k[size_t(i)] = std::exp(-(p * p) * inverse);
    total += k[size_t(i)];
  }
  for (float& v : k) v = float(v / total);
  return k;
}

std::vector<float> reconstructWeights(int factor, int size) {
  std::vector<float> wts(4 * size_t(size));
  for (int pos = 0; pos < size; pos++) {
    const float phase = float(pos % factor) / float(factor);
    float e[4];
    for (int t = 0; t < 4; t++) {
      const float d = float(t - 1) - phase;
      e[t] = std::exp(-(d * d) / 0.72f);
    }
    const float total = ((e[0] + e[1]) + e[2]) + e[3];
    for (int t = 0; t < 4; t++) wts[size_t(t) * size + pos] = e[t] / total;
  }
  return wts;
}

GaussianPlan gaussianPlan(double s) {
  GaussianPlan g;
  const int candidate = std::max(1, std::min(8, int(s * 3.14159265358979323846 / 3.5725898484791005)));
  g.factor = 1 << int(std::log2(double(candidate)));
  if (g.factor == 1) {
    g.pre = gaussianTaps(float(s));
    return g;
  }
  const float pre = float(double(g.factor) * 3.0348542798424325 / 3.14159265358979323846);
  const float compensated = float(s * s - double(pre) * double(pre));
  const float residual = std::sqrt(compensated / float(g.factor * g.factor) - 0.36f);
  g.pre = gaussianTaps(pre);
  g.residual = gaussianTaps(residual);
  return g;
}

namespace {

using Plane = std::vector<float>;

inline int symmetric(int i, int n) {
  int f = i % (2 * n);
  if (f < 0) f += 2 * n;
  return f < n ? f : 2 * n - 1 - f;
}

Plane resize(const KernelTable& k, const float* src, int sw, int sh, int dw, int dh) {
  Plane out(size_t(dw) * size_t(dh));
  k.resize(src, sw, sh, out.data(), dw, dh);
  return out;
}

Plane median3(const KernelTable& k, const Plane& src, int w, int h, int planes) {
  Plane out(src.size());
  const size_t hw = size_t(w) * size_t(h);
  for (int p = 0; p < planes; p++) k.median3(src.data() + p * hw, out.data() + p * hw, w, h);
  return out;
}

// Texture part of a structure/texture split: the image minus half its ROF-smoothed version (5 dual steps).
Plane rofTexture(const KernelTable& k, const Plane& image, int w, int h) {
  const size_t hw = size_t(w) * size_t(h);
  const float alpha = 0.5f, beta = 0.25f, step = 0.25f / beta;
  Plane dual(2 * hw, 0.0f), next(2 * hw), z(hw);
  for (int s = 0; s < 5; s++) {
    const bool last = s == 4;
    k.rofReconstruct(image.data(), dual.data(), z.data(), w, h, alpha, beta, last ? 1 : 0);
    if (last) break;
    k.rofDual(z.data(), dual.data(), next.data(), w, h, step);
    std::swap(dual, next);
  }
  return z;
}

Plane upscaleFlow(const KernelTable& k, const Plane& flow, int w, int h, int nw, int nh) {
  const float sx = float(double(nw) / w), sy = float(double(nh) / h);
  const size_t nhw = size_t(nw) * size_t(nh), hw = size_t(w) * size_t(h);
  Plane out(2 * nhw);
  if (nw == 2 * w && nh == 2 * h) {
    for (int c = 0; c < 2; c++) {
      const float s = c ? sy : sx;
      for (int y = 0; y < nh; y++) {
        const float* src = flow.data() + c * hw + size_t(y / 2) * w;
        float* o = out.data() + c * nhw + size_t(y) * nw;
        for (int x = 0; x < nw; x++) o[x] = src[x / 2] * s;
      }
    }
    return out;
  }
  for (int c = 0; c < 2; c++) {
    k.resize(flow.data() + c * hw, w, h, out.data() + c * nhw, nw, nh);
    const float s = c ? sy : sx;
    float* o = out.data() + c * nhw;
    for (size_t i = 0; i < nhw; i++) o[i] = o[i] * s;
  }
  return out;
}

// One pyramid level of the flow: two warps, six primal-dual iterations each, a median after each warp.
void refineLevel(const KernelTable& k, const Plane& source, const Plane& target, Plane& flow, int w, int h) {
  const size_t hw = size_t(w) * size_t(h);
  const float theta = 0.5f, step = 0.5f, damping = 1.0f - step * 0.02f;
  Plane diffusion(hw);
  k.diffusion(source.data(), diffusion.data(), w, h);
  Plane dual(4 * hw, 0.0f), nextDual(4 * hw), nextFlow(2 * hw);
  Plane ma(hw), mc(hw), mb(hw), rx(hw), ry(hw), warped(hw);
  for (int outer = 0; outer < 2; outer++) {
    k.warp(target.data(), flow.data(), warped.data(), w, h);
    const LevelArgs la{w, h, source.data(), warped.data(), flow.data(), diffusion.data(),
                       ma.data(), mc.data(), mb.data(), rx.data(), ry.data()};
    k.linearize(la);
    for (int inner = 0; inner < 6; inner++) {
      const bool last = outer == 1 && inner == 5;
      k.primal(flow.data(), dual.data(), ma.data(), mc.data(), mb.data(), rx.data(), ry.data(), nextFlow.data(), w,
               h, theta);
      if (!last) {
        k.dual(nextFlow.data(), dual.data(), diffusion.data(), nextDual.data(), w, h, step, damping);
        std::swap(dual, nextDual);
      }
      std::swap(flow, nextFlow);
    }
    flow = median3(k, flow, w, h, 2);
  }
}

void fromWorking(Frame& f, size_t hw) {
  float* p0 = f.plane[0].data();
  float* p1 = f.plane[1].data();
  float* p2 = f.plane[2].data();
  for (size_t i = 0; i < hw; i++) {
    const float y = p0[i], cb = p1[i], cr = p2[i];
    p0[i] = y + cr * 1.539648f;
    p1[i] = (y + cb * -0.183143f) + cr * -0.457675f;
    p2[i] = y + cb * 1.814180f;
  }
}

// Convolution along one axis with symmetric borders, keeping every `stride`-th sample.
Plane convolve(const KernelTable& kt, const float* in, int iw, int ih, const std::vector<float>& k, int stride,
               bool vertical, int& ow, int& oh) {
  const int taps = int(k.size()), radius = taps / 2;
  ow = vertical ? iw : (iw - 1) / stride + 1;
  oh = vertical ? (ih - 1) / stride + 1 : ih;
  Plane out(size_t(ow) * size_t(oh), 0.0f);
  if (vertical) {
    for (int y = 0; y < oh; y++) {
      float* o = out.data() + size_t(y) * ow;
      const int base = y * stride - radius;
      for (int t = 0; t < taps; t++) kt.axpy(o, in + size_t(symmetric(base + t, ih)) * iw, k[size_t(t)], ow);
    }
  } else {
    std::vector<float> padded(size_t(iw + 2 * radius + stride));
    for (int y = 0; y < oh; y++) {
      const float* row = in + size_t(y) * iw;
      for (int x = 0; x < iw + 2 * radius; x++) padded[size_t(x)] = row[symmetric(x - radius, iw)];
      kt.convolveRow(padded.data(), out.data() + size_t(y) * ow, ow, k.data(), taps, stride);
    }
  }
  return out;
}

Plane reconstructVertical(const KernelTable& kt, const float* in, int iw, int ih, int factor, int size) {
  const std::vector<float> wts = reconstructWeights(factor, size);
  Plane out(size_t(iw) * size_t(size), 0.0f);
  for (int y = 0; y < size; y++) {
    float* o = out.data() + size_t(y) * iw;
    const int origin = y / factor;
    for (int t = 0; t < 4; t++)
      kt.axpy(o, in + size_t(symmetric(origin + t - 1, ih)) * iw, wts[size_t(t) * size + y], iw);
  }
  return out;
}

Plane reconstructHorizontal(const KernelTable& kt, const float* in, int iw, int ih, int factor, int size) {
  const std::vector<float> wts = reconstructWeights(factor, size);
  std::vector<int> q(4 * size_t(size));
  for (int x = 0; x < size; x++)
    for (int t = 0; t < 4; t++) q[size_t(t) * size + x] = symmetric(x / factor + t - 1, iw);
  Plane out(size_t(size) * size_t(ih));
  for (int y = 0; y < ih; y++)
    kt.gather4(in + size_t(y) * iw, q.data(), wts.data(), out.data() + size_t(y) * size, size);
  return out;
}

void gaussianPlane(const KernelTable& kt, float* image, int W, int H, double s) {
  const GaussianPlan plan = gaussianPlan(s);
  const int factor = plan.factor;
  int w1, h1, w2, h2;
  if (factor == 1) {
    const std::vector<float>& k = plan.pre;
    Plane a = convolve(kt, image, W, H, k, 1, false, w1, h1);
    Plane b = convolve(kt, a.data(), w1, h1, k, 1, true, w2, h2);
    std::copy(b.begin(), b.end(), image);
    return;
  }
  const std::vector<float>& preK = plan.pre;
  const std::vector<float>& resK = plan.residual;
  Plane a = convolve(kt, image, W, H, preK, factor, false, w1, h1);
  Plane b = convolve(kt, a.data(), w1, h1, preK, factor, true, w2, h2);
  int w3, h3, w4, h4;
  Plane c = convolve(kt, b.data(), w2, h2, resK, 1, false, w3, h3);
  Plane d = convolve(kt, c.data(), w3, h3, resK, 1, true, w4, h4);
  Plane e = reconstructVertical(kt, d.data(), w4, h4, factor, H);
  Plane f = reconstructHorizontal(kt, e.data(), w4, H, factor, W);
  std::copy(f.begin(), f.end(), image);
}

}  // namespace

Flow denseFlow(const KernelTable& k, const float* lumaA, const float* lumaB, int W, int H, int movement) {
  const int rw = W / 2, rh = H / 2;
  if (rw < 1 || rh < 1) throw std::runtime_error("frames must be at least 2x2");
  const auto sizes = pyramidSizes(rh, rw, movement);
  std::vector<Plane> pa, pb;
  pa.push_back(median3(k, resize(k, lumaA, W, H, rw, rh), rw, rh, 1));
  pb.push_back(median3(k, resize(k, lumaB, W, H, rw, rh), rw, rh, 1));
  for (size_t i = 1; i < sizes.size(); i++) {
    const int ph = sizes[i - 1].first, pw = sizes[i - 1].second;
    const int nh = sizes[i].first, nw = sizes[i].second;
    pa.push_back(resize(k, pa.back().data(), pw, ph, nw, nh));
    pb.push_back(resize(k, pb.back().data(), pw, ph, nw, nh));
  }
  Plane flow;
  int fw = 0, fh = 0;
  for (int level = int(sizes.size()) - 1; level >= 0; level--) {
    const int h = sizes[size_t(level)].first, w = sizes[size_t(level)].second;
    const Plane source = rofTexture(k, pa[size_t(level)], w, h), target = rofTexture(k, pb[size_t(level)], w, h);
    flow = flow.empty() ? Plane(2 * size_t(w) * size_t(h), 0.0f) : upscaleFlow(k, flow, fw, fh, w, h);
    fw = w;
    fh = h;
    refineLevel(k, source, target, flow, w, h);
  }
  Flow result;
  result.width = fw;
  result.height = fh;
  result.data = std::move(flow);
  return result;
}

double meanMotion(const float* data, int width, int height) {
  const size_t hw = size_t(width) * size_t(height);
  double total = 0.0;
  for (int y = 0; y < height; y++) {
    const float* u = data + size_t(y) * size_t(width);
    const float* v = u + hw;
    float row = 0.0f;
    for (int x = 0; x < width; x++) row += std::sqrt(u[x] * u[x] + v[x] * v[x]);
    total += double(row);
  }
  return hw ? 2.0 * total / double(hw) : 0.0;
}

Flow pairFlow(const KernelTable& k, const float* lumaA, const float* lumaB, int W, int H, int movement) {
  if (movement >= 0) return denseFlow(k, lumaA, lumaB, W, H, movement);
  Flow f = denseFlow(k, lumaA, lumaB, W, H, 0);
  if (meanMotion(f.data.data(), f.width, f.height) > kAutoMotion) f = denseFlow(k, lumaA, lumaB, W, H, 2);
  return f;
}

void toWorking(const Frame& in, size_t hw, Frame& out) {
  for (int p = 0; p < 3; p++) out.plane[p].resize(hw);
  const float* r = in.plane[0].data();
  const float* g = in.plane[1].data();
  const float* b = in.plane[2].data();
  float* y = out.plane[0].data();
  float* cb = out.plane[1].data();
  float* cr = out.plane[2].data();
  for (size_t i = 0; i < hw; i++) {
    y[i] = (r[i] * 0.212600f + g[i] * 0.715200f) + b[i] * 0.072200f;
    cb[i] = (r[i] * -0.117188f + g[i] * -0.394228f) + b[i] * 0.511415f;
    cr[i] = (r[i] * 0.511416f + g[i] * -0.464522f) + b[i] * -0.046894f;
  }
}

double detailSigma(int width, int height, double texture) {
  const double detail = texture / 100.0;
  return 0.1 * detail * detail * std::sqrt(double(width) * double(height));
}

void gaussian(const KernelTable& k, float* const* planes, int count, int width, int height, double sigma) {
  if (!(sigma >= 0.01)) return;
  for (int p = 0; p < count; p++) gaussianPlane(k, planes[p], width, height, sigma);
}

void process(const KernelTable& k, const Settings& s, const Geometry& g, const std::vector<const Frame*>& work, int c,
             const Frame& source, const FlowFn& flowFn, Frame& out) {
  const int w = g.width, h = g.height, n = int(work.size()), np = g.planes;
  const size_t hw = size_t(w) * size_t(h);

  const bool chroma = np == 3;
  const int nc = chroma ? 3 : 1;
  Frame target;
  for (int p = 0; p < nc; p++) target.plane[p] = work[size_t(c)]->plane[p];
  Plane sumY(hw, 1.0f), sumC(chroma ? hw : 0, 1.0f), posX(hw), posY(hw);
  const Plane zeroField(2 * hw, 0.0f);

  LagArgs a{};
  a.w = w;
  a.h = h;
  a.centreY = work[size_t(c)]->plane[0].data();
  a.posX = posX.data();
  a.posY = posY.data();
  a.accY = target.plane[0].data();
  a.accU = chroma ? target.plane[1].data() : nullptr;
  a.accV = chroma ? target.plane[2].data() : nullptr;
  a.sumY = sumY.data();
  a.sumC = chroma ? sumC.data() : nullptr;
  a.luma = float(s.luma * 0.001);
  a.chroma = float(s.chroma * 0.001);
  a.motion = float(s.motion * 0.5);

  for (int sign : {-1, 1}) {
    for (int lag = 1; lag <= kRadius; lag++) {
      const int nid = std::min(n - 1, std::max(0, c + sign * lag));
      const int fid = std::max(0, std::min(n - 1, c + sign * (lag - 1)));
      const int to = fid + sign;
      FlowPtr f;
      Plane full;
      if (to >= 0 && to < n) {
        f = flowFn(fid, to, work[size_t(fid)]->plane[0].data(), work[size_t(to)]->plane[0].data());
        if (f->width * 2 == w && f->height * 2 == h) {
          a.field = f->data.data();
          a.fw = f->width;
          a.fh = f->height;
          a.shift = 1;
          a.sx = 2.0f;
          a.sy = 2.0f;
        } else {
          full = upscaleFlow(k, f->data, f->width, f->height, w, h);
          a.field = full.data();
          a.fw = w;
          a.fh = h;
          a.shift = 0;
          a.sx = a.sy = 1.0f;
        }
      } else {
        a.field = zeroField.data();
        a.fw = w;
        a.fh = h;
        a.shift = 0;
        a.sx = a.sy = 1.0f;
      }
      const Frame& nb = *work[size_t(nid)];
      a.nY = nb.plane[0].data();
      a.nU = chroma ? nb.plane[1].data() : nullptr;
      a.nV = chroma ? nb.plane[2].data() : nullptr;
      a.first = lag == 1 ? 1 : 0;
      a.tw = float(std::pow(0.95, lag + 1));
      k.accumulate(a, 0, h);
    }
  }

  // Temporal target, back in the input colour space.
  for (size_t i = 0; i < hw; i++) target.plane[0][i] = target.plane[0][i] / sumY[i];
  if (chroma) {
    for (size_t i = 0; i < hw; i++) {
      target.plane[1][i] = target.plane[1][i] / sumC[i];
      target.plane[2][i] = target.plane[2][i] / sumC[i];
    }
  }
  if (g.rgb) fromWorking(target, hw);

  // Correction = target - source, low-passed, added to the source.
  float* corr[3] = {nullptr, nullptr, nullptr};
  for (int p = 0; p < nc; p++) {
    const float* src = source.plane[p].data();
    float* t = target.plane[p].data();
    for (size_t i = 0; i < hw; i++) t[i] = t[i] - src[i];
    corr[p] = t;
  }
  if (s.texture > 0) gaussian(k, corr, nc, w, h, detailSigma(w, h, s.texture));
  for (int p = 0; p < nc; p++) {
    const float* src = source.plane[p].data();
    out.plane[p].resize(hw);
    for (size_t i = 0; i < hw; i++) out.plane[p][i] = src[i] + corr[p][i];
  }
}

}  // namespace fd
