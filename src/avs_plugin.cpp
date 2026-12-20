// SPDX-License-Identifier: MIT
// AviSynth+ interface: FlowDeflicker. Planar Y, YUV(A) 4:4:4 and RGB(A), 8-16 bit integer and 32 bit float.
// Reads _SceneChangePrev/_SceneChangeNext (frame properties, interface version 9). Alpha is passed through.
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "avisynth.h"
#include "core/filter.hpp"
#include "params.hpp"
#include "version.hpp"

using namespace fd;

namespace {

const char* const kSignature = "c[movement]i[luma]f[chroma]f[motion]f[texture]f[opt]i[backend]s[gpu]i";

class AvsSource : public FrameSource {
 public:
  AvsSource(PClip child, const int* planes, int nplanes, IScriptEnvironment* env)
      : child_(child), planes_(planes), nplanes_(nplanes), env_(env) {}
  PVideoFrame frame(int t) {
    auto it = frames_.find(t);
    if (it == frames_.end()) it = frames_.emplace(t, child_->GetFrame(t, env_)).first;
    return it->second;
  }
  ConstPlanes planes(int t) override {
    PVideoFrame f = frame(t);
    ConstPlanes p;
    for (int i = 0; i < nplanes_; i++) {
      p.ptr[i] = f->GetReadPtr(planes_[i]);
      p.stride[i] = f->GetPitch(planes_[i]);
    }
    return p;
  }
  bool sceneChangePrev(int t) override { return flag(t, "_SceneChangePrev"); }
  bool sceneChangeNext(int t) override { return flag(t, "_SceneChangeNext"); }

 private:
  bool flag(int t, const char* name) {
    int err = 0;
    const int64_t v = env_->propGetInt(env_->getFramePropsRO(frame(t)), name, 0, &err);
    return !err && v != 0;
  }
  PClip child_;
  const int* planes_;
  int nplanes_;
  IScriptEnvironment* env_;
  std::unordered_map<int, PVideoFrame> frames_;
};

class FlowDeflickerAvs : public GenericVideoFilter {
 public:
  FlowDeflickerAvs(PClip child, const Settings& s) : GenericVideoFilter(child) {
    f_.width = vi.width;
    f_.height = vi.height;
    f_.rgb = vi.IsRGB();
    f_.planes = vi.IsY() ? 1 : 3;
    f_.bits = vi.BitsPerComponent();
    f_.fp = f_.bits == 32;
    static const int yuv[3] = {PLANAR_Y, PLANAR_U, PLANAR_V};
    static const int rgb[3] = {PLANAR_R, PLANAR_G, PLANAR_B};
    for (int i = 0; i < 3; i++) planes_[i] = f_.rgb ? rgb[i] : yuv[i];
    filter_ = std::make_unique<Filter>(s, f_, vi.num_frames);
  }

  PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment* env) override {
    AvsSource source(child, planes_, f_.planes, env);
    PVideoFrame src = source.frame(n);
    PVideoFrame dst = env->NewVideoFrameP(vi, &src);
    if (vi.IsYUVA() || vi.IsPlanarRGBA())
      env->BitBlt(dst->GetWritePtr(PLANAR_A), dst->GetPitch(PLANAR_A), src->GetReadPtr(PLANAR_A),
                  src->GetPitch(PLANAR_A), src->GetRowSize(PLANAR_A), src->GetHeight(PLANAR_A));
    Planes out;
    for (int i = 0; i < f_.planes; i++) {
      out.ptr[i] = dst->GetWritePtr(planes_[i]);
      out.stride[i] = dst->GetPitch(planes_[i]);
    }
    try {
      filter_->render(n, source, out);
    } catch (const std::exception& e) {
      env->ThrowError("FlowDeflicker: %s", e.what());
    }
    return dst;
  }

  int __stdcall SetCacheHints(int cachehints, int frame_range) override {
    (void)frame_range;
    return cachehints == CACHE_GET_MTMODE ? MT_NICE_FILTER : 0;
  }

 private:
  Format f_;
  int planes_[3] = {PLANAR_Y, PLANAR_U, PLANAR_V};
  std::unique_ptr<Filter> filter_;
};

class AvsArgs : public Args {
 public:
  explicit AvsArgs(const AVSValue& a) : a_(a) {}
  bool has(const char* name) const override {
    const int k = index(name);
    return k >= 0 && a_[k].Defined();
  }
  int i(const char* name, int def) const override { return has(name) ? a_[index(name)].AsInt() : def; }
  double f(const char* name, double def) const override { return has(name) ? a_[index(name)].AsFloat() : def; }
  std::string s(const char* name, const std::string& def) const override {
    return has(name) ? std::string(a_[index(name)].AsString()) : def;
  }

 private:
  static int index(const char* name) {
    static const char* const names[] = {"clip", "movement", "luma", "chroma", "motion", "texture", "opt", "backend",
                                        "gpu"};
    for (int k = 0; k < 9; k++)
      if (std::strcmp(names[k], name) == 0) return k;
    return -1;
  }
  const AVSValue& a_;
};

AVSValue __cdecl Create(AVSValue a, void*, IScriptEnvironment* env) {
  try {
    env->CheckVersion(9);
  } catch (const AvisynthError&) {
    env->ThrowError("FlowDeflicker: AviSynth+ 3.7.3 or later is required (frame properties).");
  }
  PClip child = a[0].AsClip();
  const VideoInfo& vi = child->GetVideoInfo();
  if (!vi.IsPlanar() || !(vi.IsY() || vi.Is444() || vi.IsPlanarRGB() || vi.IsPlanarRGBA()))
    env->ThrowError("FlowDeflicker: planar Y, YUV 4:4:4 or RGB required.");
  const int bits = vi.BitsPerComponent();
  if (!((bits >= 8 && bits <= 16) || bits == 32))
    env->ThrowError("FlowDeflicker: 8-16 bit integer or 32 bit float required.");
  try {
    return new FlowDeflickerAvs(child, buildSettings(AvsArgs(a)));
  } catch (const std::exception& e) {
    env->ThrowError("%s", e.what());
  }
  return AVSValue();
}

}  // namespace

#ifdef _WIN32
#define FD_AVS_EXPORT extern "C" __declspec(dllexport)
#else
#define FD_AVS_EXPORT extern "C" __attribute__((visibility("default")))
#endif

const AVS_Linkage* AVS_linkage = nullptr;

FD_AVS_EXPORT const char* __stdcall AvisynthPluginInit3(IScriptEnvironment* env, const AVS_Linkage* const vectors) {
  AVS_linkage = vectors;
  env->AddFunction("FlowDeflicker", kSignature, Create, nullptr);
  return "FlowDeflicker " FD_VERSION;
}
