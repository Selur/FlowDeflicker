// SPDX-License-Identifier: MIT
// The kernels of kernels.hpp, included by one source file per instruction set. Everything here has internal linkage
// (anonymous namespace): code compiled for a wider instruction set must never be merged with the code of another
// tier by the linker. Loops are written for the vectoriser: interior and border columns are separate loops, and the
// operations of every pixel are the same in both, so all tiers give the same bits.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "core/kernels.hpp"

namespace fd {
namespace {

#if defined(_MSC_VER) && !defined(__clang__)
#define FD_RESTRICT __restrict
#else
#define FD_RESTRICT __restrict__
#endif

// Same results as minps / maxps for ordered values (second argument on ties).
inline float kmin(float a, float b) { return a < b ? a : b; }
inline float kmax(float a, float b) { return a > b ? a : b; }
inline int imin(int a, int b) { return a < b ? a : b; }
inline int imax(int a, int b) { return a > b ? a : b; }
inline int iclamp(int v, int lo, int hi) { return imin(imax(v, lo), hi); }

// Index reflected at the borders with the edge sample repeated (-1 -> 0, n -> n-1), any distance.
inline int symmetric(int i, int n) {
  int f = i % (2 * n);
  if (f < 0) f += 2 * n;
  return f < n ? f : 2 * n - 1 - f;
}

// exp(x) for x in [-87, 88] (clamped outside) from plain operations: 2^n by the exponent bits and a degree 6
// polynomial on the remainder (Cephes coefficients), about 2 ulp.
inline float fexp(float x) {
  x = kmax(kmin(x, 88.0f), -87.0f);
  const float n = std::floor(x * 1.44269504088896341f + 0.5f);
  float r = x - n * 0.693359375f;
  r = r - n * -2.12194440e-4f;
  float p = 1.9875691500e-4f;
  p = p * r + 1.3981999507e-3f;
  p = p * r + 8.3334519073e-3f;
  p = p * r + 4.1665795894e-2f;
  p = p * r + 1.6666665459e-1f;
  p = p * r + 5.0000001201e-1f;
  const float y = (p * r) * r + r + 1.0f;
  const uint32_t bits = uint32_t(int(n) + 127) << 23;
  float scale;
  std::memcpy(&scale, &bits, sizeof(scale));
  return y * scale;
}

// Bilinear sample at texel coordinates (texel centres on integers) with mirrored addressing (period 2n).
inline float sampleMirror(const float* p, int w, int h, float x, float y) {
  float u = (x + 0.5f) / float(w), v = (y + 0.5f) / float(h);
  const float fu = std::floor(u), fv = std::floor(v);
  u = u - fu;
  v = v - fv;
  u = (int(fu) & 1) ? 1.0f - u : u;
  v = (int(fv) & 1) ? 1.0f - v : v;
  const float tx = u * float(w) - 0.5f, ty = v * float(h) - 0.5f;
  const float gx = std::floor(tx), gy = std::floor(ty);
  const float ax = tx - gx, ay = ty - gy;
  const int x0 = int(gx), y0 = int(gy);
  const int xa = imax(x0, 0), xb = imin(x0 + 1, w - 1), ya = imax(y0, 0), yb = imin(y0 + 1, h - 1);
  const float p00 = p[ya * w + xa], p01 = p[ya * w + xb], p10 = p[yb * w + xa], p11 = p[yb * w + xb];
  const float top = p00 + (p01 - p00) * ax, bottom = p10 + (p11 - p10) * ax;
  return top + (bottom - top) * ay;
}

// One row of one lag; the row pointers (pos, acc, sum) start at the row, centre rows cy0..cy2 are y-2, y, y+2.
template <bool First, bool Chroma>
void accumulateRow(int y, int w, int h, int fw, int shift, const float* FD_RESTRICT fxp, const float* FD_RESTRICT fyp,
                   float fsx, float fsy, const float* FD_RESTRICT cy0, const float* FD_RESTRICT cy1,
                   const float* FD_RESTRICT cy2, const float* FD_RESTRICT nYp, const float* FD_RESTRICT nUp,
                   const float* FD_RESTRICT nVp, float* FD_RESTRICT posX, float* FD_RESTRICT posY,
                   float* FD_RESTRICT accY, float* FD_RESTRICT accU, float* FD_RESTRICT accV, float* FD_RESTRICT sumY,
                   float* FD_RESTRICT sumC, float tw, float lumaT, float chromaT, float motionT) {
  for (int x = 0; x < w; x++) {
    const float px = First ? float(x) : posX[x], py = First ? float(y) : posY[x];
    // flow at the current trajectory position
    const float gx = std::floor(px), gy = std::floor(py);
    const float ax = px - gx, ay = py - gy;
    const int xa = iclamp(int(gx), 0, w - 1) >> shift, xb = iclamp(int(gx) + 1, 0, w - 1) >> shift;
    const int ra = (iclamp(int(gy), 0, h - 1) >> shift) * fw, rb = (iclamp(int(gy) + 1, 0, h - 1) >> shift) * fw;
    const float u00 = fxp[ra + xa] * fsx, u01 = fxp[ra + xb] * fsx, u10 = fxp[rb + xa] * fsx,
                u11 = fxp[rb + xb] * fsx;
    const float v00 = fyp[ra + xa] * fsy, v01 = fyp[ra + xb] * fsy, v10 = fyp[rb + xa] * fsy,
                v11 = fyp[rb + xb] * fsy;
    const float ut = u00 + (u01 - u00) * ax, ub = u10 + (u11 - u10) * ax;
    const float vt = v00 + (v01 - v00) * ax, vb = v10 + (v11 - v10) * ax;
    const float sx = ut + (ub - ut) * ay, sy = vt + (vb - vt) * ay;
    const float nx = px + sx, ny = py + sy;
    const float travel = std::fabs(sx) + std::fabs(sy);
    const float change = std::fabs(sx - (px - float(x))) + std::fabs(sy - (py - float(y)));
    const float penalty = First ? travel : change * 5.0f + travel;
    posX[x] = nx;
    posY[x] = ny;

    // neighbour patch (3x3 samples, 2 pixels apart) against the centre frame
    const float hx = std::floor(nx), hy = std::floor(ny);
    const float bx = nx - hx, by = ny - hy;
    const int X = int(hx), Y = int(hy);
    const int c0 = iclamp(X - 2, 0, w - 1), c1 = iclamp(X - 1, 0, w - 1), c2 = iclamp(X, 0, w - 1);
    const int c3 = iclamp(X + 1, 0, w - 1), c4 = iclamp(X + 2, 0, w - 1), c5 = iclamp(X + 3, 0, w - 1);
    const int q0 = iclamp(Y - 2, 0, h - 1) * w, q1 = iclamp(Y - 1, 0, h - 1) * w, q2 = iclamp(Y, 0, h - 1) * w;
    const int q3 = iclamp(Y + 1, 0, h - 1) * w, q4 = iclamp(Y + 2, 0, h - 1) * w, q5 = iclamp(Y + 3, 0, h - 1) * w;
    const int e0 = iclamp(x - 2, 0, w - 1), e1 = x, e2 = iclamp(x + 2, 0, w - 1);
    auto sample = [&](int qa, int qb, int ca, int cb) {
      const float p00 = nYp[qa + ca], p01 = nYp[qa + cb], p10 = nYp[qb + ca], p11 = nYp[qb + cb];
      const float top = p00 + (p01 - p00) * bx, bottom = p10 + (p11 - p10) * bx;
      return top + (bottom - top) * by;
    };
    const float s00 = sample(q0, q1, c0, c1), s01 = sample(q0, q1, c2, c3), s02 = sample(q0, q1, c4, c5);
    const float s10 = sample(q2, q3, c0, c1), s11 = sample(q2, q3, c2, c3), s12 = sample(q2, q3, c4, c5);
    const float s20 = sample(q4, q5, c0, c1), s21 = sample(q4, q5, c2, c3), s22 = sample(q4, q5, c4, c5);
    float distance = 0.0f;
    distance = distance + std::fabs(s00 - cy0[e0]);
    distance = distance + std::fabs(s01 - cy0[e1]);
    distance = distance + std::fabs(s02 - cy0[e2]);
    distance = distance + std::fabs(s10 - cy1[e0]);
    distance = distance + std::fabs(s11 - cy1[e1]);
    distance = distance + std::fabs(s12 - cy1[e2]);
    distance = distance + std::fabs(s20 - cy2[e0]);
    distance = distance + std::fabs(s21 - cy2[e1]);
    distance = distance + std::fabs(s22 - cy2[e2]);
    distance = distance / 9.0f;
    const float pm = fexp(-penalty / motionT);
    const float wy = pm * (fexp(-distance / lumaT) * tw);
    accY[x] = wy * s11 + accY[x];
    sumY[x] = sumY[x] + wy;
    if (Chroma) {
      const float wc = pm * (fexp(-distance / chromaT) * tw);
      const float k00 = nUp[q2 + c2], k01 = nUp[q2 + c3], k10 = nUp[q3 + c2], k11 = nUp[q3 + c3];
      const float kt = k00 + (k01 - k00) * bx, kb = k10 + (k11 - k10) * bx;
      const float d00 = nVp[q2 + c2], d01 = nVp[q2 + c3], d10 = nVp[q3 + c2], d11 = nVp[q3 + c3];
      const float dt = d00 + (d01 - d00) * bx, db = d10 + (d11 - d10) * bx;
      accU[x] = wc * (kt + (kb - kt) * by) + accU[x];
      accV[x] = wc * (dt + (db - dt) * by) + accV[x];
      sumC[x] = sumC[x] + wc;
    }
  }
}

template <bool First, bool Chroma>
void accumulateRows(const LagArgs& a, int y0, int y1) {
  const int w = a.w, h = a.h;
  const float* fyp = a.field + size_t(a.fw) * size_t(a.fh);
  const float lumaT = a.luma + 1e-6f, chromaT = a.chroma + 1e-6f, motionT = a.motion + 1e-6f;
  for (int y = y0; y < y1; y++) {
    const size_t row = size_t(y) * size_t(w);
    const float* cy0 = a.centreY + size_t(iclamp(y - 2, 0, h - 1)) * w;
    const float* cy1 = a.centreY + row;
    const float* cy2 = a.centreY + size_t(iclamp(y + 2, 0, h - 1)) * w;
    accumulateRow<First, Chroma>(y, w, h, a.fw, a.shift, a.field, fyp, a.sx, a.sy, cy0, cy1, cy2, a.nY, a.nU, a.nV,
                                 a.posX + row, a.posY + row, a.accY + row, Chroma ? a.accU + row : nullptr,
                                 Chroma ? a.accV + row : nullptr, a.sumY + row, Chroma ? a.sumC + row : nullptr, a.tw,
                                 lumaT, chromaT, motionT);
  }
}

void accumulate(const LagArgs& a, int y0, int y1) {
  if (a.first) {
    if (a.nU) accumulateRows<true, true>(a, y0, y1); else accumulateRows<true, false>(a, y0, y1);
  } else {
    if (a.nU) accumulateRows<false, true>(a, y0, y1); else accumulateRows<false, false>(a, y0, y1);
  }
}

void warp(const float* FD_RESTRICT target, const float* FD_RESTRICT flow, float* FD_RESTRICT out, int w, int h) {
  const size_t hw = size_t(w) * size_t(h);
  for (int y = 0; y < h; y++) {
    const size_t row = size_t(y) * size_t(w);
    for (int x = 0; x < w; x++)
      out[row + x] = sampleMirror(target, w, h, float(x) + flow[row + x], float(y) + flow[hw + row + x]);
  }
}

inline float diffusionWeight(float dx, float dy) { return kmax(1e-6f, fexp(-std::sqrt(dx * dx + dy * dy))); }

void diffusion(const float* FD_RESTRICT s, float* FD_RESTRICT d, int w, int h) {
  for (int y = 0; y < h; y++) {
    const float* r = s + size_t(y) * w;
    const float* up = s + size_t(imax(y - 1, 0)) * w;
    const float* down = s + size_t(imin(y + 1, h - 1)) * w;
    float* o = d + size_t(y) * w;
    o[0] = diffusionWeight(r[imin(1, w - 1)] - r[0], down[0] - up[0]);
    for (int x = 1; x < w - 1; x++) o[x] = diffusionWeight(r[x + 1] - r[x - 1], down[x] - up[x]);
    if (w > 1) o[w - 1] = diffusionWeight(r[w - 1] - r[w - 2], down[w - 1] - up[w - 1]);
  }
}

// One row: 5-point gradients of the warped image and the coefficients of the data term. The rows u2..d2 are the
// warped rows y-2..y+2 (mirrored), c the row y; all other pointers start at the row.
inline void linearizePixel(int x, float wl2, float wl1, float wr1, float wr2, const float* FD_RESTRICT u2,
                           const float* FD_RESTRICT u1, const float* FD_RESTRICT d1, const float* FD_RESTRICT d2,
                           const float* FD_RESTRICT c, const float* FD_RESTRICT fx, const float* FD_RESTRICT fy,
                           const float* FD_RESTRICT src, const float* FD_RESTRICT diff, float* FD_RESTRICT ma,
                           float* FD_RESTRICT mc, float* FD_RESTRICT mb, float* FD_RESTRICT rx,
                           float* FD_RESTRICT ry) {
  const float gx = (((wl2 - wl1 * 8.0f) + wr1 * 8.0f) - wr2) / 12.0f;
  const float gy = (((u2[x] - u1[x] * 8.0f) + d1[x] * 8.0f) - d2[x]) / 12.0f;
  const float r = ((c[x] - gx * fx[x]) - gy * fy[x]) - src[x];
  const float k = diff[x] * 400.0f;
  ma[x] = k * (gx * gx) + 1.0f;
  mc[x] = k * (gy * gy) + 1.0f;
  mb[x] = k * (gx * gy);
  rx[x] = k * (gx * r);
  ry[x] = k * (gy * r);
}

void linearizeRow(int w, const float* FD_RESTRICT u2, const float* FD_RESTRICT u1, const float* FD_RESTRICT d1,
                  const float* FD_RESTRICT d2, const float* FD_RESTRICT c, const float* FD_RESTRICT fx,
                  const float* FD_RESTRICT fy, const float* FD_RESTRICT src, const float* FD_RESTRICT diff,
                  float* FD_RESTRICT ma, float* FD_RESTRICT mc, float* FD_RESTRICT mb, float* FD_RESTRICT rx,
                  float* FD_RESTRICT ry) {
  const int xs = imin(2, w), xe = imax(xs, w - 2);
  for (int x = 0; x < xs; x++)
    linearizePixel(x, c[symmetric(x - 2, w)], c[symmetric(x - 1, w)], c[symmetric(x + 1, w)], c[symmetric(x + 2, w)],
                   u2, u1, d1, d2, c, fx, fy, src, diff, ma, mc, mb, rx, ry);
  for (int x = xs; x < xe; x++)
    linearizePixel(x, c[x - 2], c[x - 1], c[x + 1], c[x + 2], u2, u1, d1, d2, c, fx, fy, src, diff, ma, mc, mb, rx,
                   ry);
  for (int x = xe; x < w; x++)
    linearizePixel(x, c[symmetric(x - 2, w)], c[symmetric(x - 1, w)], c[symmetric(x + 1, w)], c[symmetric(x + 2, w)],
                   u2, u1, d1, d2, c, fx, fy, src, diff, ma, mc, mb, rx, ry);
}

void linearize(const LevelArgs& a) {
  const int w = a.w, h = a.h;
  const size_t hw = size_t(w) * size_t(h);
  const float* wp = a.warped;
  for (int y = 0; y < h; y++) {
    const size_t row = size_t(y) * w;
    linearizeRow(w, wp + size_t(symmetric(y - 2, h)) * w, wp + size_t(symmetric(y - 1, h)) * w,
                 wp + size_t(symmetric(y + 1, h)) * w, wp + size_t(symmetric(y + 2, h)) * w, wp + row,
                 a.flow + row, a.flow + hw + row, a.source + row, a.diffusion + row, a.ma + row, a.mc + row,
                 a.mb + row, a.rx + row, a.ry + row);
  }
}

inline void primalPixel(const float* flow, const float* dual, const float* ma, const float* mc, const float* mb,
                        const float* rx, const float* ry, float* next, size_t hw, size_t i, size_t left, size_t above,
                        float x, float y, float lx, float ly, float theta) {
  const float fx = flow[i] - rx[i], fy = flow[hw + i] - ry[i];
  const float det = ma[i] * mc[i] - mb[i] * mb[i];
  const float sx = (fx * mc[i] - fy * mb[i]) / det;
  const float sy = (fy * ma[i] - fx * mb[i]) / det;
  const float divx = (dual[i] - dual[left]) + (dual[hw + i] - dual[hw + above]);
  const float divy = (dual[2 * hw + i] - dual[2 * hw + left]) + (dual[3 * hw + i] - dual[3 * hw + above]);
  const float qx = (divx * theta + sx) + x, qy = (divy * theta + sy) + y;
  next[i] = kmin(kmax(-lx, qx), lx) - x;
  next[hw + i] = kmin(kmax(-ly, qy), ly) - y;
}

// det = 1 + k (gx^2 + gy^2) >= 1, so the division needs no guard.
void primal(const float* FD_RESTRICT flow, const float* FD_RESTRICT dual, const float* FD_RESTRICT ma,
            const float* FD_RESTRICT mc, const float* FD_RESTRICT mb, const float* FD_RESTRICT rx,
            const float* FD_RESTRICT ry, float* FD_RESTRICT next, int w, int h, float theta) {
  const size_t hw = size_t(w) * size_t(h);
  const float lx = float(w) - 1.0f, ly = float(h) - 1.0f;
  for (int y = 0; y < h; y++) {
    const size_t row = size_t(y) * w, up = y == 0 ? 0 : size_t(w);
    primalPixel(flow, dual, ma, mc, mb, rx, ry, next, hw, row, row, row - up, 0.0f, float(y), lx, ly, theta);
    for (int x = 1; x < w; x++) {
      const size_t i = row + x;
      primalPixel(flow, dual, ma, mc, mb, rx, ry, next, hw, i, i - 1, i - up, float(x), float(y), lx, ly, theta);
    }
  }
}

inline void dualPixel(const float* f, const float* old, const float* diff, float* next, size_t hw, size_t i,
                      size_t right, size_t below, float step, float damping) {
  const float g0 = f[right] - f[i], g1 = f[below] - f[i];
  const float g2 = f[hw + right] - f[hw + i], g3 = f[hw + below] - f[hw + i];
  const float d = diff[i];
  const float t0 = g0 * step + damping * old[i], t1 = g1 * step + damping * old[hw + i];
  const float t2 = g2 * step + damping * old[2 * hw + i], t3 = g3 * step + damping * old[3 * hw + i];
  next[i] = d * (t0 / kmax(std::fabs(t0), d));
  next[hw + i] = d * (t1 / kmax(std::fabs(t1), d));
  next[2 * hw + i] = d * (t2 / kmax(std::fabs(t2), d));
  next[3 * hw + i] = d * (t3 / kmax(std::fabs(t3), d));
}

void dual(const float* FD_RESTRICT flow, const float* FD_RESTRICT old, const float* FD_RESTRICT diffusion,
          float* FD_RESTRICT next, int w, int h, float step, float damping) {
  const size_t hw = size_t(w) * size_t(h);
  for (int y = 0; y < h; y++) {
    const size_t row = size_t(y) * w, down = y + 1 < h ? size_t(w) : 0;
    for (int x = 0; x < w - 1; x++) {
      const size_t i = row + x;
      dualPixel(flow, old, diffusion, next, hw, i, i + 1, i + down, step, damping);
    }
    const size_t i = row + size_t(w - 1);
    dualPixel(flow, old, diffusion, next, hw, i, i, i + down, step, damping);
  }
}

void rofReconstruct(const float* FD_RESTRICT image, const float* FD_RESTRICT dual, float* FD_RESTRICT z, int w, int h,
                    float alpha, float beta, int last) {
  const size_t hw = size_t(w) * size_t(h);
  for (int y = 0; y < h; y++) {
    const size_t row = size_t(y) * w, up = y > 0 ? size_t(w) : 0;
    {
      const size_t i = row;
      const float v = ((dual[i] - dual[i]) + (dual[hw + i] - dual[hw + i - up])) * beta + image[i];
      z[i] = last ? image[i] - v * alpha : v;
    }
    for (int x = 1; x < w; x++) {
      const size_t i = row + x;
      const float v = ((dual[i] - dual[i - 1]) + (dual[hw + i] - dual[hw + i - up])) * beta + image[i];
      z[i] = last ? image[i] - v * alpha : v;
    }
  }
}

void rofDual(const float* FD_RESTRICT z, const float* FD_RESTRICT old, float* FD_RESTRICT next, int w, int h,
             float step) {
  const size_t hw = size_t(w) * size_t(h);
  for (int y = 0; y < h; y++) {
    const size_t row = size_t(y) * w, down = y + 1 < h ? size_t(w) : 0;
    for (int x = 0; x < w; x++) {
      const size_t i = row + x, right = x + 1 < w ? i + 1 : i;
      const float dx = z[right] - z[i], dy = z[i + down] - z[i];
      const float den = 1.0f + step * std::sqrt(dx * dx + dy * dy);
      next[i] = (old[i] + step * dx) / den;
      next[hw + i] = (old[hw + i] + step * dy) / den;
    }
  }
}

#define FD_SORT(a, b)          \
  {                            \
    const float lo = kmin(a, b); \
    b = kmax(a, b);            \
    a = lo;                    \
  }

// Median of nine values with a fixed network of 19 exchanges.
inline float median9(float p0, float p1, float p2, float p3, float p4, float p5, float p6, float p7, float p8) {
  FD_SORT(p1, p2) FD_SORT(p4, p5) FD_SORT(p7, p8)
  FD_SORT(p0, p1) FD_SORT(p3, p4) FD_SORT(p6, p7)
  FD_SORT(p1, p2) FD_SORT(p4, p5) FD_SORT(p7, p8)
  FD_SORT(p0, p3) FD_SORT(p5, p8) FD_SORT(p4, p7)
  FD_SORT(p3, p6) FD_SORT(p1, p4) FD_SORT(p2, p5)
  FD_SORT(p4, p7) FD_SORT(p4, p2) FD_SORT(p6, p4)
  FD_SORT(p4, p2)
  (void)p0; (void)p1; (void)p3; (void)p5; (void)p6; (void)p7; (void)p8;
  return p4;
}
#undef FD_SORT

void median3Row(const float* FD_RESTRICT a, const float* FD_RESTRICT b, const float* FD_RESTRICT c,
                float* FD_RESTRICT o, int w) {
  for (int x = 1; x < w - 1; x++)
    o[x] = median9(a[x - 1], a[x], a[x + 1], b[x - 1], b[x], b[x + 1], c[x - 1], c[x], c[x + 1]);
}

inline float zeroPadded(const float* src, int w, int h, int x, int y) {
  return (x >= 0 && x < w && y >= 0 && y < h) ? src[size_t(y) * w + x] : 0.0f;
}

void median3Border(const float* src, float* out, int w, int h, int x, int y) {
  auto at = [&](int dx, int dy) { return zeroPadded(src, w, h, x + dx, y + dy); };
  out[size_t(y) * w + x] = median9(at(-1, -1), at(0, -1), at(1, -1), at(-1, 0), at(0, 0), at(1, 0), at(-1, 1),
                                   at(0, 1), at(1, 1));
}

void median3(const float* src, float* out, int w, int h) {
  for (int y = 0; y < h; y++) {
    if (y == 0 || y == h - 1) {
      for (int x = 0; x < w; x++) median3Border(src, out, w, h, x, y);
      continue;
    }
    median3Border(src, out, w, h, 0, y);
    median3Row(src + size_t(y - 1) * w, src + size_t(y) * w, src + size_t(y + 1) * w, out + size_t(y) * w, w);
    if (w > 1) median3Border(src, out, w, h, w - 1, y);
  }
}

void resize(const float* FD_RESTRICT src, int sw, int sh, float* FD_RESTRICT out, int dw, int dh) {
  for (int y = 0; y < dh; y++) {
    const float ty = (float(y) + 0.5f) * float(sh) / float(dh) - 0.5f;
    float* o = out + size_t(y) * dw;
    for (int x = 0; x < dw; x++) {
      const float tx = (float(x) + 0.5f) * float(sw) / float(dw) - 0.5f;
      o[x] = sampleMirror(src, sw, sh, tx, ty);
    }
  }
}

void convolveRow(const float* FD_RESTRICT padded, float* FD_RESTRICT o, int ow, const float* FD_RESTRICT k, int taps,
                 int stride) {
  for (int x = 0; x < ow; x++) o[x] = 0.0f;
  for (int t = 0; t < taps; t++) {
    const float kt = k[t];
    const float* s = padded + t;
    if (stride == 1) {
      for (int x = 0; x < ow; x++) o[x] = kt * s[x] + o[x];
    } else {
      for (int x = 0; x < ow; x++) o[x] = kt * s[size_t(x) * stride] + o[x];
    }
  }
}

void axpy(float* FD_RESTRICT o, const float* FD_RESTRICT row, float k, int n) {
  for (int x = 0; x < n; x++) o[x] = k * row[x] + o[x];
}

void gather4(const float* FD_RESTRICT in, const int* FD_RESTRICT q, const float* FD_RESTRICT wt, float* FD_RESTRICT o,
             int n) {
  for (int x = 0; x < n; x++) {
    const float c0 = in[q[x]] * wt[x], c1 = in[q[n + x]] * wt[n + x];
    const float c2 = in[q[2 * n + x]] * wt[2 * n + x], c3 = in[q[3 * n + x]] * wt[3 * n + x];
    o[x] = ((c0 + c1) + c2) + c3;
  }
}

void load8(const uint8_t* FD_RESTRICT s, float* FD_RESTRICT d, int n, float offset, float scale) {
  for (int x = 0; x < n; x++) d[x] = (float(s[x]) - offset) * scale;
}

void load16(const uint16_t* FD_RESTRICT s, float* FD_RESTRICT d, int n, float offset, float scale) {
  for (int x = 0; x < n; x++) d[x] = (float(s[x]) - offset) * scale;
}

void store8(const float* FD_RESTRICT s, uint8_t* FD_RESTRICT d, int n, float scale, float offset, int maximum) {
  const float hi = float(maximum);
  for (int x = 0; x < n; x++) d[x] = uint8_t(int(kmin(kmax(std::floor(s[x] * scale + offset + 0.5f), 0.0f), hi)));
}

void store16(const float* FD_RESTRICT s, uint16_t* FD_RESTRICT d, int n, float scale, float offset, int maximum) {
  const float hi = float(maximum);
  for (int x = 0; x < n; x++) d[x] = uint16_t(int(kmin(kmax(std::floor(s[x] * scale + offset + 0.5f), 0.0f), hi)));
}

const KernelTable& table() {
  static const KernelTable t = {accumulate, warp,    diffusion, linearize,   primal, dual,   rofReconstruct,
                                rofDual,    median3, resize,    convolveRow, axpy,   gather4, load8,
                                load16,     store8,  store16};
  return t;
}

}  // namespace
}  // namespace fd
