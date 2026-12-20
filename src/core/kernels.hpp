// SPDX-License-Identifier: MIT
// Inner loops compiled once per instruction set (one static library each) and chosen at runtime. All tiers share one
// source (kernels_impl.hpp): the compiler vectorises the loops, and since nothing is contracted (no FMA) or
// reordered and exp is a polynomial of plain operations, every tier gives the same bits as the C kernels.
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__x86_64__) || defined(_M_X64)
#define FD_X86 1
#elif defined(__aarch64__) || defined(_M_ARM64)
#define FD_NEON 1
#endif

namespace fd {

enum class Isa { C, SSE2, SSE41, AVX, AVX2, NEON };

// One lag of the temporal accumulation (see engine.cpp). The flow field of this lag is either the half-resolution
// field (shift 1, fw x fh, values scaled by scale) or a full-resolution one (shift 0, scale 1).
struct LagArgs {
  int w, h;
  const float* field;  // x offsets, then y offsets (fw * fh each)
  int fw, fh, shift;
  float sx, sy;        // scale of the x and y offsets
  const float* centreY;
  const float* nY;
  const float* nU;     // nullptr: luma only
  const float* nV;
  float* posX;         // trajectory position, updated
  float* posY;
  float* accY;
  float* accU;
  float* accV;
  float* sumY;
  float* sumC;
  int first;           // first lag: start at the pixel itself
  float tw, luma, chroma, motion;
};

// One pyramid level of the flow refinement: per-pixel data of the linearised data term.
struct LevelArgs {
  int w, h;
  const float* source;
  const float* warped;
  const float* flow;      // x then y
  const float* diffusion;
  float* ma;
  float* mc;
  float* mb;
  float* rx;
  float* ry;
};

struct KernelTable {
  // LagArgs, rows [y0, y1)
  void (*accumulate)(const LagArgs& a, int y0, int y1);
  // out(x, y) = target sampled (bilinear, mirrored) at (x + fx, y + fy)
  void (*warp)(const float* target, const float* flow, float* out, int w, int h);
  // d = max(1e-6, exp(-sqrt(dx^2 + dy^2))) of the central differences (mirrored borders)
  void (*diffusion)(const float* source, float* d, int w, int h);
  // 5-point gradients of the warped image and the coefficients of the data term
  void (*linearize)(const LevelArgs& a);
  // primal step: next flow from flow, dual and the data term; theta 0.5, positions clamped to +-(size - 1)
  void (*primal)(const float* flow, const float* dual, const float* ma, const float* mc, const float* mb,
                 const float* rx, const float* ry, float* next, int w, int h, float theta);
  // dual step: projected gradient ascent with step and damping, bound by the diffusion weight
  void (*dual)(const float* flow, const float* old, const float* diffusion, float* next, int w, int h, float step,
               float damping);
  // ROF reconstruction: z = image + beta * div(dual); last: image - alpha * z
  void (*rofReconstruct)(const float* image, const float* dual, float* z, int w, int h, float alpha, float beta,
                         int last);
  // ROF dual step from z
  void (*rofDual)(const float* z, const float* old, float* next, int w, int h, float step);
  // 3x3 median with zero padding
  void (*median3)(const float* src, float* out, int w, int h);
  // bilinear resize (mirrored borders), output centres mapped onto the input
  void (*resize)(const float* src, int sw, int sh, float* out, int dw, int dh);
  // o[x] = sum_t k[t] * row[x * stride + t] over `taps`, x in [0, ow); row padded by radius on both sides
  void (*convolveRow)(const float* padded, float* o, int ow, const float* k, int taps, int stride);
  // o[x] += k * row[x], x in [0, n)
  void (*axpy)(float* o, const float* row, float k, int n);
  // o[x] = sum_t w[t][x] * in[q[t][x]] for four taps (horizontal reconstruction)
  void (*gather4)(const float* in, const int* q, const float* w, float* o, int n);
  // integer samples (8 or 16 bit) to float: (v - offset) * scale
  void (*load8)(const uint8_t* s, float* d, int n, float offset, float scale);
  void (*load16)(const uint16_t* s, float* d, int n, float offset, float scale);
  // float to integer samples: clamp(floor(v * scale + offset + 0.5), 0, maximum)
  void (*store8)(const float* s, uint8_t* d, int n, float scale, float offset, int maximum);
  void (*store16)(const float* s, uint16_t* d, int n, float scale, float offset, int maximum);
};

const KernelTable& kernelsC();
#if defined(FD_X86)
const KernelTable& kernelsSSE2();
const KernelTable& kernelsSSE41();
const KernelTable& kernelsAVX();
const KernelTable& kernelsAVX2();
#elif defined(FD_NEON)
const KernelTable& kernelsNEON();
#endif

// The kernels for opt (-1 = best available, 0 C, 1 SSE2, 2 SSE4.1, 3 AVX, 4 AVX2, 5 NEON); false if the CPU lacks
// the instruction set or it is not built for this architecture.
bool selectKernels(int opt, const KernelTable** table, Isa* isa);

const char* isaName(Isa isa);

}  // namespace fd
