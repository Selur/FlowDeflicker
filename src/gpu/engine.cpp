// SPDX-License-Identifier: MIT
#include "gpu/engine.hpp"

#include <algorithm>
#include <cmath>
#include <list>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "core/plan.hpp"

namespace fd {
namespace gpu {

namespace {

// Device buffers are recycled by size: on the in-order queue a buffer handed back after its last use is safe to reuse.
class Pool {
 public:
  explicit Pool(Backend& b) : backend_(b) {}
  ~Pool() {
    for (auto& e : free_) backend_.release(e.second);
  }
  Handle take(size_t floats) {
    auto it = free_.find(floats);
    if (it != free_.end()) {
      Handle h = it->second;
      free_.erase(it);
      return h;
    }
    return backend_.create(floats);
  }
  void give(Handle h, size_t floats) { free_.emplace(floats, h); }

 private:
  Backend& backend_;
  std::multimap<size_t, Handle> free_;
};

class Buf {
 public:
  Buf() = default;
  Buf(Pool* pool, size_t floats) : pool_(pool), handle_(pool->take(floats)), floats_(floats) {}
  Buf(Buf&& o) noexcept : pool_(o.pool_), handle_(o.handle_), floats_(o.floats_) { o.handle_ = nullptr; }
  Buf& operator=(Buf&& o) noexcept {
    if (this != &o) {
      release();
      pool_ = o.pool_;
      handle_ = o.handle_;
      floats_ = o.floats_;
      o.handle_ = nullptr;
    }
    return *this;
  }
  ~Buf() { release(); }
  Handle get() const { return handle_; }
  bool empty() const { return handle_ == nullptr; }

 private:
  void release() {
    if (handle_) pool_->give(handle_, floats_);
    handle_ = nullptr;
  }
  Pool* pool_ = nullptr;
  Handle handle_ = nullptr;
  size_t floats_ = 0;
};

inline Arg toArg(const Buf& b) { return Arg(b.get()); }
inline Arg toArg(Handle h) { return Arg(h); }
inline Arg toArg(int v) { return Arg(v); }
inline Arg toArg(float v) { return Arg(v); }

struct DevFrame {
  Buf p[3];
};

struct DevFlow {
  Buf data;  // x offsets, then y offsets
  int w = 0, h = 0;
};

}  // namespace

struct Engine::Impl {
  std::unique_ptr<Backend> backend;  // destroyed last: everything below releases buffers into it
  Pool pool;
  Settings s;
  Geometry g;
  std::mutex mutex;
  size_t frameCapacity = 0, flowCapacity = 0;
  std::map<int, std::shared_ptr<DevFrame>> frames;
  std::list<int> frameOrder;
  std::map<std::pair<int, int>, std::shared_ptr<DevFlow>> flows;
  std::list<std::pair<int, int>> flowOrder;
  Buf zeroField;

  explicit Impl(std::unique_ptr<Backend> b) : backend(std::move(b)), pool(*backend) {}

  Buf alloc(size_t floats) { return Buf(&pool, floats); }

  template <class... A>
  void run2(const char* n, int w, int h, const A&... args) {
    backend->run(n, size_t(w), size_t(h), {toArg(args)...});
  }

  template <class... A>
  void run1(const char* n, size_t count, const A&... args) {
    backend->run(n, count, 1, {toArg(args)...});
  }

  void fill(const Buf& b, size_t n, float v) { run1("k_fill", n, b, int(n), v); }
  void upload(const Buf& b, const float* host, size_t floats) { backend->upload(b.get(), host, floats); }
  void download(const Buf& b, float* host, size_t floats) { backend->download(b.get(), host, floats); }
  void copy(const Buf& from, size_t fromOffset, const Buf& to, size_t toOffset, size_t floats) {
    backend->copy(from.get(), fromOffset, to.get(), toOffset, floats);
  }

  // -------------------------------------------------------------- flow
  Buf resize(const Buf& src, int srcOffset, int sw, int sh, int dw, int dh) {
    Buf out = alloc(size_t(dw) * size_t(dh));
    run2("k_resize", dw, dh, src, srcOffset, sw, sh, out, 0, dw, dh);
    return out;
  }

  Buf median(const Buf& src, int w, int h) {
    Buf out = alloc(size_t(w) * size_t(h));
    run2("k_median3", w, h, src, out, w, h);
    return out;
  }

  Buf rofTexture(const Buf& image, int w, int h) {
    const size_t hw = size_t(w) * size_t(h);
    const float alpha = 0.5f, beta = 0.25f, step = 0.25f / beta;
    Buf dual = alloc(2 * hw), next = alloc(2 * hw), z = alloc(hw);
    fill(dual, 2 * hw, 0.0f);
    for (int i = 0; i < 5; i++) {
      const int last = i == 4 ? 1 : 0;
      run2("k_rof_reconstruct", w, h, image, dual, z, w, h, alpha, beta, last);
      if (last) break;
      run2("k_rof_dual", w, h, z, dual, next, w, h, step);
      std::swap(dual, next);
    }
    return z;
  }

  Buf upscaleFlow(const Buf& flow, int w, int h, int nw, int nh) {
    const float sx = float(double(nw) / w), sy = float(double(nh) / h);
    const size_t nhw = size_t(nw) * size_t(nh);
    Buf out = alloc(2 * nhw);
    if (nw == 2 * w && nh == 2 * h) {
      run2("k_upscale_replicate", nw, nh, flow, out, w, h, nw, nh, sx, sy);
      return out;
    }
    for (int c = 0; c < 2; c++) {
      run2("k_resize", nw, nh, flow, int(c * size_t(w) * h), w, h, out, int(c * nhw), nw, nh);
      run1("k_scale", nhw, out, int(c * nhw), int(nhw), c ? sy : sx);
    }
    return out;
  }

  void refineLevel(const Buf& source, const Buf& target, Buf& flow, int w, int h) {
    const size_t hw = size_t(w) * size_t(h);
    const float theta = 0.5f, step = 0.5f, damping = 1.0f - step * 0.02f;
    Buf diffusion = alloc(hw);
    run2("k_diffusion", w, h, source, diffusion, w, h);
    Buf dual = alloc(4 * hw), nextDual = alloc(4 * hw), nextFlow = alloc(2 * hw);
    fill(dual, 4 * hw, 0.0f);
    Buf ma = alloc(hw), mc = alloc(hw), mb = alloc(hw), rx = alloc(hw), ry = alloc(hw), warped = alloc(hw);
    for (int outer = 0; outer < 2; outer++) {
      run2("k_warp", w, h, target, flow, warped, w, h);
      run2("k_linearize", w, h, source, warped, flow, diffusion, ma, mc, mb, rx, ry, w, h);
      for (int inner = 0; inner < 6; inner++) {
        const bool last = outer == 1 && inner == 5;
        run2("k_primal", w, h, flow, dual, ma, mc, mb, rx, ry, nextFlow, w, h, theta);
        if (!last) {
          run2("k_dual", w, h, nextFlow, dual, diffusion, nextDual, w, h, step, damping);
          std::swap(dual, nextDual);
        }
        std::swap(flow, nextFlow);
      }
      // 3x3 median of both planes (the kernel works on one plane, the y offsets go through copies)
      Buf filtered = alloc(2 * hw);
      run2("k_median3", w, h, flow, filtered, w, h);
      Buf yIn = alloc(hw), yOut = alloc(hw);
      copy(flow, hw, yIn, 0, hw);
      run2("k_median3", w, h, yIn, yOut, w, h);
      copy(yOut, 0, filtered, hw, hw);
      flow = std::move(filtered);
    }
  }

  std::shared_ptr<DevFlow> denseFlow(const Buf& lumaA, const Buf& lumaB, int movement) {
    const int W = g.width, H = g.height, rw = W / 2, rh = H / 2;
    const auto sizes = pyramidSizes(rh, rw, movement);
    std::vector<Buf> pa, pb;
    {
      Buf a = resize(lumaA, 0, W, H, rw, rh), b = resize(lumaB, 0, W, H, rw, rh);
      pa.push_back(median(a, rw, rh));
      pb.push_back(median(b, rw, rh));
    }
    for (size_t i = 1; i < sizes.size(); i++) {
      const int ph = sizes[i - 1].first, pw = sizes[i - 1].second, nh = sizes[i].first, nw = sizes[i].second;
      pa.push_back(resize(pa.back(), 0, pw, ph, nw, nh));
      pb.push_back(resize(pb.back(), 0, pw, ph, nw, nh));
    }
    Buf flow;
    int fw = 0, fh = 0;
    for (int level = int(sizes.size()) - 1; level >= 0; level--) {
      const int h = sizes[size_t(level)].first, w = sizes[size_t(level)].second;
      Buf source = rofTexture(pa[size_t(level)], w, h), target = rofTexture(pb[size_t(level)], w, h);
      if (flow.empty()) {
        flow = alloc(2 * size_t(w) * size_t(h));
        fill(flow, 2 * size_t(w) * size_t(h), 0.0f);
      } else {
        flow = upscaleFlow(flow, fw, fh, w, h);
      }
      fw = w;
      fh = h;
      refineLevel(source, target, flow, w, h);
    }
    auto f = std::make_shared<DevFlow>();
    f->data = std::move(flow);
    f->w = fw;
    f->h = fh;
    return f;
  }

  // -------------------------------------------------------------- caches
  std::shared_ptr<DevFrame> frame(int t, const std::function<std::shared_ptr<const Frame>(int)>& working) {
    auto it = frames.find(t);
    if (it != frames.end()) {
      frameOrder.remove(t);
      frameOrder.push_back(t);
      return it->second;
    }
    const std::shared_ptr<const Frame> host = working(t);
    const size_t hw = size_t(g.width) * size_t(g.height);
    auto f = std::make_shared<DevFrame>();
    for (int p = 0; p < g.planes; p++) {
      f->p[p] = alloc(hw);
      upload(f->p[p], host->plane[p].data(), hw);
    }
    frames.emplace(t, f);
    frameOrder.push_back(t);
    while (frameOrder.size() > frameCapacity) {
      frames.erase(frameOrder.front());
      frameOrder.pop_front();
    }
    return f;
  }

  std::shared_ptr<DevFlow> flow(int a, int b, const DevFrame& fa, const DevFrame& fb) {
    const std::pair<int, int> key{a, b};
    auto it = flows.find(key);
    if (it != flows.end()) {
      flowOrder.remove(key);
      flowOrder.push_back(key);
      return it->second;
    }
    auto f = denseFlow(fa.p[0], fb.p[0], std::max(s.movement, 0));
    if (s.movement < 0) {
      // the decision runs on the host so that every backend takes the same one
      std::vector<float> host(2 * size_t(f->w) * size_t(f->h));
      download(f->data, host.data(), host.size());
      if (meanMotion(host.data(), f->w, f->h) > kAutoMotion) f = denseFlow(fa.p[0], fb.p[0], 2);
    }
    flows.emplace(key, f);
    flowOrder.push_back(key);
    while (flowOrder.size() > flowCapacity) {
      flows.erase(flowOrder.front());
      flowOrder.pop_front();
    }
    return f;
  }

  // -------------------------------------------------------------- detail transfer
  void gaussianPlane(Buf& image, double sigma) {
    const int W = g.width, H = g.height;
    const GaussianPlan plan = gaussianPlan(sigma);
    auto taps = [&](const std::vector<float>& k) {
      Buf b = alloc(k.size());
      upload(b, k.data(), k.size());
      return b;
    };
    auto convolveH = [&](const Buf& in, int iw, int ih, const Buf& k, int nk, int stride, int& ow) {
      ow = (iw - 1) / stride + 1;
      Buf out = alloc(size_t(ow) * size_t(ih));
      run2("k_convolve_h", ow, ih, in, out, k, nk, iw, ih, ow, stride);
      return out;
    };
    auto convolveV = [&](const Buf& in, int iw, int ih, const Buf& k, int nk, int stride, int& oh) {
      oh = (ih - 1) / stride + 1;
      Buf out = alloc(size_t(iw) * size_t(oh));
      run2("k_convolve_v", iw, oh, in, out, k, nk, iw, ih, oh, stride);
      return out;
    };
    int w1, h1;
    if (plan.factor == 1) {
      const Buf k = taps(plan.pre);
      Buf a = convolveH(image, W, H, k, int(plan.pre.size()), 1, w1);
      image = convolveV(a, w1, H, k, int(plan.pre.size()), 1, h1);
      return;
    }
    const int f = plan.factor;
    const Buf preK = taps(plan.pre), resK = taps(plan.residual);
    const int np = int(plan.pre.size()), nr = int(plan.residual.size());
    int w2, h2;
    Buf a = convolveH(image, W, H, preK, np, f, w1);
    Buf b = convolveV(a, w1, H, preK, np, f, h1);
    Buf c = convolveH(b, w1, h1, resK, nr, 1, w2);
    Buf d = convolveV(c, w2, h1, resK, nr, 1, h2);
    const std::vector<float> wv = reconstructWeights(f, H), wh = reconstructWeights(f, W);
    const Buf wvb = taps(wv), whb = taps(wh);
    Buf e = alloc(size_t(w2) * size_t(H));
    run2("k_reconstruct_v", w2, H, d, e, wvb, w2, h2, H, f);
    Buf out = alloc(size_t(W) * size_t(H));
    run2("k_reconstruct_h", W, H, e, out, whb, w2, H, W, f);
    image = std::move(out);
  }
};

Engine::Engine(std::unique_ptr<Backend> backend, const Settings& s, const Geometry& g)
    : impl_(std::make_unique<Impl>(std::move(backend))) {
  Impl& m = *impl_;
  m.s = s;
  m.g = g;
  // Caches large enough for the frames all host threads have in flight (consecutive frames share their windows and
  // flows), within a third of the device memory: 3/4 of it for frames, 1/4 for flow fields.
  const size_t hw = size_t(g.width) * size_t(g.height);
  const size_t threads = std::max(1u, std::thread::hardware_concurrency());
  const double budget = double(m.backend->memory()) / 3.0;
  const double frameBytes = double(g.planes) * double(hw) * 4.0;
  const double flowBytes = 2.0 * double(g.width / 2) * double(g.height / 2) * 4.0;
  const size_t minFrames = size_t(2 * kRadius + 2), minFlows = size_t(4 * kRadius + 4);
  m.frameCapacity = std::max(minFrames, std::min(minFrames + threads, size_t(budget * 0.75 / frameBytes)));
  m.flowCapacity = std::max(minFlows, std::min(minFlows + 4 * threads, size_t(budget * 0.25 / flowBytes)));
  m.zeroField = m.alloc(2 * hw);
  m.fill(m.zeroField, 2 * hw, 0.0f);
  m.backend->finish();
}

Engine::~Engine() {
  // Caches first, then the pool, then the backend (member order of Impl).
  impl_->frames.clear();
  impl_->flows.clear();
}

const std::string& Engine::deviceName() const { return impl_->backend->deviceName(); }

std::vector<int> Engine::missing(int lo, int hi) const {
  Impl& m = *impl_;
  std::lock_guard<std::mutex> lock(m.mutex);
  std::vector<int> result;
  for (int t = lo; t <= hi; t++)
    if (m.frames.find(t) == m.frames.end()) result.push_back(t);
  return result;
}

void Engine::render(int lo, int hi, int n, const std::function<std::shared_ptr<const Frame>(int)>& working,
                    const Frame* source, Frame& out) {
  Impl& m = *impl_;
  std::lock_guard<std::mutex> lock(m.mutex);
  const int w = m.g.width, h = m.g.height, count = hi - lo + 1, c = n - lo;
  const size_t hw = size_t(w) * size_t(h);
  const bool chroma = m.g.planes == 3;
  const int nc = chroma ? 3 : 1;

  std::vector<std::shared_ptr<DevFrame>> win(static_cast<size_t>(count));
  for (int j = 0; j < count; j++) win[size_t(j)] = m.frame(lo + j, working);
  const DevFrame& centre = *win[size_t(c)];

  Buf acc[3];
  for (int p = 0; p < nc; p++) {
    acc[p] = m.alloc(hw);
    m.copy(centre.p[p], 0, acc[p], 0, hw);
  }
  Buf sumY = m.alloc(hw), sumC = m.alloc(chroma ? hw : 1), posX = m.alloc(hw), posY = m.alloc(hw);
  m.fill(sumY, hw, 1.0f);
  if (chroma) m.fill(sumC, hw, 1.0f);
  const float lumaT = float(m.s.luma * 0.001) + 1e-6f, chromaT = float(m.s.chroma * 0.001) + 1e-6f;
  const float motionT = float(m.s.motion * 0.5) + 1e-6f;

  for (int sign : {-1, 1}) {
    for (int lag = 1; lag <= kRadius; lag++) {
      const int nid = std::min(count - 1, std::max(0, c + sign * lag));
      const int fid = std::max(0, std::min(count - 1, c + sign * (lag - 1)));
      const int to = fid + sign;
      std::shared_ptr<DevFlow> f;
      Buf full;
      Handle field = m.zeroField.get();
      int fw = w, fh = h, shift = 0;
      float sx = 1.0f, sy = 1.0f;
      if (to >= 0 && to < count) {
        f = m.flow(lo + fid, lo + to, *win[size_t(fid)], *win[size_t(to)]);
        if (f->w * 2 == w && f->h * 2 == h) {
          field = f->data.get();
          fw = f->w;
          fh = f->h;
          shift = 1;
          sx = sy = 2.0f;
        } else {
          full = m.upscaleFlow(f->data, f->w, f->h, w, h);
          field = full.get();
        }
      }
      const DevFrame& nb = *win[size_t(nid)];
      const float tw = float(std::pow(0.95, lag + 1));
      const Handle nU = chroma ? nb.p[1].get() : nb.p[0].get(), nV = chroma ? nb.p[2].get() : nb.p[0].get();
      const Handle aU = chroma ? acc[1].get() : acc[0].get(), aV = chroma ? acc[2].get() : acc[0].get();
      m.run2("k_accumulate", w, h, field, fw, fh, shift, sx, sy, centre.p[0], nb.p[0], nU, nV, posX, posY, acc[0], aU,
             aV, sumY, sumC, w, h, lag == 1 ? 1 : 0, chroma ? 1 : 0, tw, lumaT, chromaT, motionT);
    }
  }

  // Source planes in the input colour space: uploaded for RGB, the working planes otherwise.
  Buf src[3];
  Handle srcMem[3] = {centre.p[0].get(), chroma ? centre.p[1].get() : centre.p[0].get(),
                      chroma ? centre.p[2].get() : centre.p[0].get()};
  if (m.g.rgb) {
    for (int p = 0; p < 3; p++) {
      src[p] = m.alloc(hw);
      m.upload(src[p], source->plane[p].data(), hw);
      srcMem[p] = src[p].get();
    }
  }
  const Handle t1 = chroma ? acc[1].get() : acc[0].get(), t2 = chroma ? acc[2].get() : acc[0].get();
  m.run1("k_finish", hw, acc[0], t1, t2, sumY, sumC, srcMem[0], srcMem[1], srcMem[2], int(hw), chroma ? 1 : 0,
         m.g.rgb ? 1 : 0);
  if (m.s.texture > 0) {
    const double sigma = detailSigma(w, h, m.s.texture);
    if (sigma >= 0.01)
      for (int p = 0; p < nc; p++) m.gaussianPlane(acc[p], sigma);
  }
  for (int p = 0; p < nc; p++) {
    Buf result = m.alloc(hw);
    m.run1("k_add", hw, srcMem[p], acc[p], result, int(hw));
    out.plane[p].resize(hw);
    m.download(result, out.plane[p].data(), hw);
  }
}

}  // namespace gpu
}  // namespace fd
