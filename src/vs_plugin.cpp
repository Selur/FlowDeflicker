// SPDX-License-Identifier: MIT
// VapourSynth (API 4) interface: flowdeflicker.FlowDeflicker. Gray, YUV 4:4:4 and RGB, 8-16 bit integer and 32 bit
// float.
#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "VSHelper4.h"
#include "VapourSynth4.h"
#include "core/filter.hpp"
#include "params.hpp"
#include "version.hpp"

using namespace fd;

namespace {

struct FilterData {
  VSNode* node = nullptr;
  Format f;
  std::unique_ptr<Filter> filter;
};

class VsArgs : public Args {
 public:
  VsArgs(const VSMap* in, const VSAPI* vsapi) : in_(in), vsapi_(vsapi) {}
  bool has(const char* name) const override { return vsapi_->mapNumElements(in_, name) > 0; }
  int i(const char* name, int def) const override {
    return has(name) ? int(vsapi_->mapGetInt(in_, name, 0, nullptr)) : def;
  }
  double f(const char* name, double def) const override {
    return has(name) ? vsapi_->mapGetFloat(in_, name, 0, nullptr) : def;
  }
  std::string s(const char* name, const std::string& def) const override {
    if (!has(name)) return def;
    const char* v = vsapi_->mapGetData(in_, name, 0, nullptr);
    return std::string(v, size_t(vsapi_->mapGetDataSize(in_, name, 0, nullptr)));
  }

 private:
  const VSMap* in_;
  const VSAPI* vsapi_;
};

class VsSource : public FrameSource {
 public:
  VsSource(const FilterData* d, int first, int last, VSFrameContext* ctx, const VSAPI* vsapi)
      : d_(d), first_(first), last_(last), frames_(size_t(last - first + 1), nullptr), ctx_(ctx), vsapi_(vsapi) {}
  ~VsSource() override {
    for (const VSFrame* f : frames_) vsapi_->freeFrame(f);
  }
  const VSFrame* frame(int t) {
    if (t < first_ || t > last_) throw std::runtime_error("internal error: frame outside the requested range");
    const VSFrame*& f = frames_[size_t(t - first_)];
    if (!f) f = vsapi_->getFrameFilter(t, d_->node, ctx_);
    return f;
  }
  ConstPlanes planes(int t) override {
    const VSFrame* f = frame(t);
    ConstPlanes p;
    for (int i = 0; i < d_->f.planes; i++) {
      p.ptr[i] = vsapi_->getReadPtr(f, i);
      p.stride[i] = vsapi_->getStride(f, i);
    }
    return p;
  }
  bool sceneChangePrev(int t) override { return flag(t, "_SceneChangePrev"); }
  bool sceneChangeNext(int t) override { return flag(t, "_SceneChangeNext"); }

 private:
  bool flag(int t, const char* name) {
    int err = 0;
    const int64_t v = vsapi_->mapGetInt(vsapi_->getFramePropertiesRO(frame(t)), name, 0, &err);
    return !err && v != 0;
  }
  const FilterData* d_;
  int first_, last_;
  std::vector<const VSFrame*> frames_;
  VSFrameContext* ctx_;
  const VSAPI* vsapi_;
};

const VSFrame* VS_CC getFrame(int n, int reason, void* instance, void**, VSFrameContext* ctx, VSCore* core,
                              const VSAPI* vsapi) {
  auto* d = static_cast<FilterData*>(instance);
  const auto [first, last] = d->filter->requestRange(n);
  if (reason == arInitial) {
    for (int t = first; t <= last; t++) vsapi->requestFrameFilter(t, d->node, ctx);
    return nullptr;
  }
  if (reason != arAllFramesReady) return nullptr;

  VsSource source(d, first, last, ctx, vsapi);
  const VSFrame* src = source.frame(n);
  VSFrame* dst = vsapi->newVideoFrame(vsapi->getVideoFrameFormat(src), d->f.width, d->f.height, src, core);
  Planes out;
  for (int i = 0; i < d->f.planes; i++) {
    out.ptr[i] = vsapi->getWritePtr(dst, i);
    out.stride[i] = vsapi->getStride(dst, i);
  }
  try {
    d->filter->render(n, source, out);
  } catch (const std::exception& e) {
    vsapi->freeFrame(dst);
    vsapi->setFilterError((std::string("FlowDeflicker: ") + e.what()).c_str(), ctx);
    return nullptr;
  }
  return dst;
}

void VS_CC freeFilter(void* instance, VSCore*, const VSAPI* vsapi) {
  auto* d = static_cast<FilterData*>(instance);
  vsapi->freeNode(d->node);
  delete d;
}

void VS_CC create(const VSMap* in, VSMap* out, void*, VSCore* core, const VSAPI* vsapi) {
  auto d = std::make_unique<FilterData>();
  d->node = vsapi->mapGetNode(in, "clip", 0, nullptr);
  auto fail = [&](const std::string& msg) {
    vsapi->mapSetError(out, (msg.rfind("FlowDeflicker", 0) == 0 ? msg : "FlowDeflicker: " + msg).c_str());
    vsapi->freeNode(d->node);
  };

  const VSVideoInfo* vi = vsapi->getVideoInfo(d->node);
  const VSVideoFormat& vf = vi->format;
  if (!vsh::isConstantVideoFormat(vi)) return fail("only constant format input is supported.");
  const bool int_ok = vf.sampleType == stInteger && vf.bitsPerSample >= 8 && vf.bitsPerSample <= 16;
  const bool float_ok = vf.sampleType == stFloat && vf.bitsPerSample == 32;
  if (!int_ok && !float_ok) return fail("8-16 bit integer or 32 bit float samples required.");
  if (vf.colorFamily == cfYUV && (vf.subSamplingW || vf.subSamplingH)) return fail("YUV input must be 4:4:4.");

  try {
    const Settings s = buildSettings(VsArgs(in, vsapi));
    Format& f = d->f;
    f.width = vi->width;
    f.height = vi->height;
    f.planes = vf.numPlanes;
    f.rgb = vf.colorFamily == cfRGB;
    f.bits = vf.bitsPerSample;
    f.fp = vf.sampleType == stFloat;
    d->filter = std::make_unique<Filter>(s, f, vi->numFrames);
  } catch (const std::exception& ex) {
    return fail(ex.what());
  }

  VSFilterDependency deps[1] = {{d->node, rpGeneral}};
  vsapi->createVideoFilter(out, "FlowDeflicker", vi, getFrame, freeFilter, fmParallel, deps, 1, d.release(), core);
}

}  // namespace

VS_EXTERNAL_API(void) VapourSynthPluginInit2(VSPlugin* plugin, const VSPLUGINAPI* vspapi) {
  vspapi->configPlugin("io.github.selur.flowdeflicker", "flowdeflicker", "FlowDeflicker " FD_VERSION,
                       VS_MAKE_VERSION(FD_VERSION_MAJOR, FD_VERSION_MINOR), VAPOURSYNTH_API_VERSION, 0, plugin);
  vspapi->registerFunction("FlowDeflicker",
                           "clip:vnode;movement:int:opt;luma:float:opt;chroma:float:opt;motion:float:opt;"
                           "texture:float:opt;opt:int:opt;backend:data:opt;gpu:int:opt;",
                           "clip:vnode;", create, nullptr, plugin);
}
