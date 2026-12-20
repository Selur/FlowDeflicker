// SPDX-License-Identifier: MIT
// Motion-compensated deflicker: dense optical flow between neighbouring frames, a weighted temporal mean along the
// flow trajectories and a low-pass transfer of the correction (the original frame keeps its grain and detail).
#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

#include "core/kernels.hpp"

namespace fd {

constexpr int kRadius = 5;  // frames on either side of the centre

enum class Backend { CPU, OpenCL, Metal };

struct Settings {
  int movement = 0;       // -1 auto, 0 slow, 1 moderate, 2 fast: smallest pyramid level 32, 16 or 4 pixels
  double luma = 100.0;    // brightness tolerance, 0..100
  double chroma = 100.0;  // colour tolerance, 0..100
  double motion = 100.0;  // motion tolerance, 0..100
  double texture = 100.0; // texture recovery, 0..100 (%)
  int opt = -1;           // kernels: -1 best, 0 C, 1 SSE2, 2 SSE4.1, 3 AVX, 4 AVX2, 5 NEON
  Backend backend = Backend::CPU;
  int gpu = 0;            // GPU index (backend OpenCL or Metal), 0 = the preferred GPU
};

struct Geometry {
  int width = 0, height = 0;
  int planes = 3;    // 1 (luma only) or 3
  bool rgb = false;  // planes are R, G, B (converted to Y, Cb, Cr inside); otherwise Y, Cb, Cr
};

// One frame as float planes: luma/RGB in 0..1, chroma centred on 0.
struct Frame {
  std::vector<float> plane[3];
};

// Flow field at half resolution: for each pixel of frame a, the offset of its position in frame b.
struct Flow {
  int width = 0, height = 0;
  std::vector<float> data;  // x offsets, then y offsets
};

using FlowPtr = std::shared_ptr<const Flow>;

// Flow from window frame a to window frame b (b = a +- 1); lumaA/lumaB are the full-resolution luma planes.
using FlowFn = std::function<FlowPtr(int a, int b, const float* lumaA, const float* lumaB)>;

Flow denseFlow(const KernelTable& k, const float* lumaA, const float* lumaB, int width, int height, int movement);

// movement -1: a slow flow whose mean motion exceeds this many full-resolution pixels is computed again as fast.
constexpr double kAutoMotion = 8.0;

// Mean length of the flow vectors in full-resolution pixels (rows summed in float, left to right).
double meanMotion(const float* data, int width, int height);

// denseFlow with movement -1 resolved per frame pair.
Flow pairFlow(const KernelTable& k, const float* lumaA, const float* lumaB, int width, int height, int movement);

// Working planes (Y, Cb, Cr; BT.709, full range) of an R, G, B frame.
void toWorking(const Frame& in, size_t hw, Frame& out);

// Deflickers window frame `centre`. `work` holds the working planes (Y, Cb, Cr) of the window, all inside one shot;
// `source` is the centre frame in the input colour space (the same planes unless RGB).
void process(const KernelTable& k, const Settings& s, const Geometry& g, const std::vector<const Frame*>& work,
             int centre, const Frame& source, const FlowFn& flow, Frame& out);

// Separable Gaussian of the given sigma on `planes` planes (in place), with symmetric borders.
void gaussian(const KernelTable& k, float* const* planes, int count, int width, int height, double sigma);

double detailSigma(int width, int height, double texture);

}  // namespace fd
