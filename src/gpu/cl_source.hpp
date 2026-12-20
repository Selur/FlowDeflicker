// SPDX-License-Identifier: MIT
// OpenCL C source of the GPU kernels: the operations of src/core/kernels_impl.hpp in the same order (no
// contraction, the same exp polynomial), one work item per output sample.
#pragma once

namespace fd {
namespace gpu {

// Split into several literals: MSVC limits a single string literal to 16 KiB.
inline const char* const kSource[] = {
R"CLC(
#pragma OPENCL FP_CONTRACT OFF

inline float kmin(float a, float b) { return a < b ? a : b; }
inline float kmax(float a, float b) { return a > b ? a : b; }
inline int imin(int a, int b) { return a < b ? a : b; }
inline int imax(int a, int b) { return a > b ? a : b; }
inline int iclamp(int v, int lo, int hi) { return imin(imax(v, lo), hi); }

inline int symmetric(int i, int n) {
  int f = i % (2 * n);
  if (f < 0) f += 2 * n;
  return f < n ? f : 2 * n - 1 - f;
}

inline float fexp(float x) {
  x = kmax(kmin(x, 88.0f), -87.0f);
  const float n = floor(x * 1.44269504088896341f + 0.5f);
  float r = x - n * 0.693359375f;
  r = r - n * -2.12194440e-4f;
  float p = 1.9875691500e-4f;
  p = p * r + 1.3981999507e-3f;
  p = p * r + 8.3334519073e-3f;
  p = p * r + 4.1665795894e-2f;
  p = p * r + 1.6666665459e-1f;
  p = p * r + 5.0000001201e-1f;
  const float y = (p * r) * r + r + 1.0f;
  return y * as_float((uint)((int)n + 127) << 23);
}

inline float sampleMirror(__global const float* p, int w, int h, float x, float y) {
  float u = (x + 0.5f) / (float)w, v = (y + 0.5f) / (float)h;
  const float fu = floor(u), fv = floor(v);
  u = u - fu;
  v = v - fv;
  u = ((int)fu & 1) ? 1.0f - u : u;
  v = ((int)fv & 1) ? 1.0f - v : v;
  const float tx = u * (float)w - 0.5f, ty = v * (float)h - 0.5f;
  const float gx = floor(tx), gy = floor(ty);
  const float ax = tx - gx, ay = ty - gy;
  const int x0 = (int)gx, y0 = (int)gy;
  const int xa = imax(x0, 0), xb = imin(x0 + 1, w - 1), ya = imax(y0, 0), yb = imin(y0 + 1, h - 1);
  const float p00 = p[ya * w + xa], p01 = p[ya * w + xb], p10 = p[yb * w + xa], p11 = p[yb * w + xb];
  const float top = p00 + (p01 - p00) * ax, bottom = p10 + (p11 - p10) * ax;
  return top + (bottom - top) * ay;
}

__kernel void k_resize(__global const float* src, int srcOffset, int sw, int sh, __global float* out, int outOffset,
                       int dw, int dh) {
  const int x = get_global_id(0), y = get_global_id(1);
  if (x >= dw || y >= dh) return;
  const float ty = ((float)y + 0.5f) * (float)sh / (float)dh - 0.5f;
  const float tx = ((float)x + 0.5f) * (float)sw / (float)dw - 0.5f;
  out[outOffset + y * dw + x] = sampleMirror(src + srcOffset, sw, sh, tx, ty);
}

#define FD_SORT(a, b) { const float lo = kmin(a, b); b = kmax(a, b); a = lo; }

inline float median9(float p0, float p1, float p2, float p3, float p4, float p5, float p6, float p7, float p8) {
  FD_SORT(p1, p2) FD_SORT(p4, p5) FD_SORT(p7, p8)
  FD_SORT(p0, p1) FD_SORT(p3, p4) FD_SORT(p6, p7)
  FD_SORT(p1, p2) FD_SORT(p4, p5) FD_SORT(p7, p8)
  FD_SORT(p0, p3) FD_SORT(p5, p8) FD_SORT(p4, p7)
  FD_SORT(p3, p6) FD_SORT(p1, p4) FD_SORT(p2, p5)
  FD_SORT(p4, p7) FD_SORT(p4, p2) FD_SORT(p6, p4)
  FD_SORT(p4, p2)
  return p4;
}

inline float zeroPadded(__global const float* s, int w, int h, int x, int y) {
  return (x >= 0 && x < w && y >= 0 && y < h) ? s[y * w + x] : 0.0f;
}

__kernel void k_median3(__global const float* src, __global float* out, int w, int h) {
  const int x = get_global_id(0), y = get_global_id(1);
  if (x >= w || y >= h) return;
  out[y * w + x] = median9(zeroPadded(src, w, h, x - 1, y - 1), zeroPadded(src, w, h, x, y - 1),
                           zeroPadded(src, w, h, x + 1, y - 1), zeroPadded(src, w, h, x - 1, y),
                           zeroPadded(src, w, h, x, y), zeroPadded(src, w, h, x + 1, y),
                           zeroPadded(src, w, h, x - 1, y + 1), zeroPadded(src, w, h, x, y + 1),
                           zeroPadded(src, w, h, x + 1, y + 1));
}

__kernel void k_rof_reconstruct(__global const float* image, __global const float* dual, __global float* z, int w,
                                int h, float alpha, float beta, int last) {
  const int x = get_global_id(0), y = get_global_id(1);
  if (x >= w || y >= h) return;
  const int hw = w * h, i = y * w + x, left = x > 0 ? 1 : 0, up = y > 0 ? w : 0;
  const float v = ((dual[i] - dual[i - left]) + (dual[hw + i] - dual[hw + i - up])) * beta + image[i];
  z[i] = last ? image[i] - v * alpha : v;
}

__kernel void k_rof_dual(__global const float* z, __global const float* old, __global float* next, int w, int h,
                         float step) {
  const int x = get_global_id(0), y = get_global_id(1);
  if (x >= w || y >= h) return;
  const int hw = w * h, i = y * w + x, right = x + 1 < w ? i + 1 : i, down = y + 1 < h ? w : 0;
  const float dx = z[right] - z[i], dy = z[i + down] - z[i];
  const float den = 1.0f + step * sqrt(dx * dx + dy * dy);
  next[i] = (old[i] + step * dx) / den;
  next[hw + i] = (old[hw + i] + step * dy) / den;
}

__kernel void k_upscale_replicate(__global const float* flow, __global float* out, int w, int h, int nw, int nh,
                                  float sx, float sy) {
  const int x = get_global_id(0), y = get_global_id(1);
  if (x >= nw || y >= nh) return;
  const int hw = w * h, nhw = nw * nh;
  out[y * nw + x] = flow[(y / 2) * w + x / 2] * sx;
  out[nhw + y * nw + x] = flow[hw + (y / 2) * w + x / 2] * sy;
}

__kernel void k_scale(__global float* v, int offset, int n, float s) {
  const int i = get_global_id(0);
  if (i < n) v[offset + i] = v[offset + i] * s;
}

__kernel void k_fill(__global float* v, int n, float value) {
  const int i = get_global_id(0);
  if (i < n) v[i] = value;
}

__kernel void k_diffusion(__global const float* s, __global float* d, int w, int h) {
  const int x = get_global_id(0), y = get_global_id(1);
  if (x >= w || y >= h) return;
  const int r = y * w, up = imax(y - 1, 0) * w, down = imin(y + 1, h - 1) * w;
  const float dx = s[r + imin(x + 1, w - 1)] - s[r + imax(x - 1, 0)];
  const float dy = s[down + x] - s[up + x];
  d[r + x] = kmax(1e-6f, fexp(-sqrt(dx * dx + dy * dy)));
}

__kernel void k_warp(__global const float* target, __global const float* flow, __global float* out, int w, int h) {
  const int x = get_global_id(0), y = get_global_id(1);
  if (x >= w || y >= h) return;
  const int i = y * w + x;
  out[i] = sampleMirror(target, w, h, (float)x + flow[i], (float)y + flow[w * h + i]);
}
)CLC",
R"CLC(
__kernel void k_linearize(__global const float* source, __global const float* warped, __global const float* flow,
                          __global const float* diffusion, __global float* ma, __global float* mc, __global float* mb,
                          __global float* rx, __global float* ry, int w, int h) {
  const int x = get_global_id(0), y = get_global_id(1);
  if (x >= w || y >= h) return;
  const int hw = w * h, i = y * w + x;
  __global const float* c = warped + y * w;
  const float wl2 = c[symmetric(x - 2, w)], wl1 = c[symmetric(x - 1, w)];
  const float wr1 = c[symmetric(x + 1, w)], wr2 = c[symmetric(x + 2, w)];
  const float wu2 = warped[symmetric(y - 2, h) * w + x], wu1 = warped[symmetric(y - 1, h) * w + x];
  const float wd1 = warped[symmetric(y + 1, h) * w + x], wd2 = warped[symmetric(y + 2, h) * w + x];
  const float gx = (((wl2 - wl1 * 8.0f) + wr1 * 8.0f) - wr2) / 12.0f;
  const float gy = (((wu2 - wu1 * 8.0f) + wd1 * 8.0f) - wd2) / 12.0f;
  const float r = ((warped[i] - gx * flow[i]) - gy * flow[hw + i]) - source[i];
  const float k = diffusion[i] * 400.0f;
  ma[i] = k * (gx * gx) + 1.0f;
  mc[i] = k * (gy * gy) + 1.0f;
  mb[i] = k * (gx * gy);
  rx[i] = k * (gx * r);
  ry[i] = k * (gy * r);
}

__kernel void k_primal(__global const float* flow, __global const float* dual, __global const float* ma,
                       __global const float* mc, __global const float* mb, __global const float* rx,
                       __global const float* ry, __global float* next, int w, int h, float theta) {
  const int x = get_global_id(0), y = get_global_id(1);
  if (x >= w || y >= h) return;
  const int hw = w * h, i = y * w + x, left = x == 0 ? i : i - 1, above = y == 0 ? i : i - w;
  const float lx = (float)w - 1.0f, ly = (float)h - 1.0f;
  const float fx = flow[i] - rx[i], fy = flow[hw + i] - ry[i];
  const float det = ma[i] * mc[i] - mb[i] * mb[i];
  const float sx = (fx * mc[i] - fy * mb[i]) / det;
  const float sy = (fy * ma[i] - fx * mb[i]) / det;
  const float divx = (dual[i] - dual[left]) + (dual[hw + i] - dual[hw + above]);
  const float divy = (dual[2 * hw + i] - dual[2 * hw + left]) + (dual[3 * hw + i] - dual[3 * hw + above]);
  const float qx = (divx * theta + sx) + (float)x, qy = (divy * theta + sy) + (float)y;
  next[i] = kmin(kmax(-lx, qx), lx) - (float)x;
  next[hw + i] = kmin(kmax(-ly, qy), ly) - (float)y;
}

__kernel void k_dual(__global const float* f, __global const float* old, __global const float* diff,
                     __global float* next, int w, int h, float step, float damping) {
  const int x = get_global_id(0), y = get_global_id(1);
  if (x >= w || y >= h) return;
  const int hw = w * h, i = y * w + x, right = x + 1 < w ? i + 1 : i, below = y + 1 < h ? i + w : i;
  const float g0 = f[right] - f[i], g1 = f[below] - f[i];
  const float g2 = f[hw + right] - f[hw + i], g3 = f[hw + below] - f[hw + i];
  const float d = diff[i];
  const float t0 = g0 * step + damping * old[i], t1 = g1 * step + damping * old[hw + i];
  const float t2 = g2 * step + damping * old[2 * hw + i], t3 = g3 * step + damping * old[3 * hw + i];
  next[i] = d * (t0 / kmax(fabs(t0), d));
  next[hw + i] = d * (t1 / kmax(fabs(t1), d));
  next[2 * hw + i] = d * (t2 / kmax(fabs(t2), d));
  next[3 * hw + i] = d * (t3 / kmax(fabs(t3), d));
}

inline float bilinear(__global const float* p, int qa, int qb, int ca, int cb, float bx, float by) {
  const float p00 = p[qa + ca], p01 = p[qa + cb], p10 = p[qb + ca], p11 = p[qb + cb];
  const float top = p00 + (p01 - p00) * bx, bottom = p10 + (p11 - p10) * bx;
  return top + (bottom - top) * by;
}

// One lag of the temporal accumulation; chroma == 0: luma only.
__kernel void k_accumulate(__global const float* field, int fw, int fh, int shift, float fsx, float fsy,
                           __global const float* centreY, __global const float* nY, __global const float* nU,
                           __global const float* nV, __global float* posX, __global float* posY,
                           __global float* accY, __global float* accU, __global float* accV, __global float* sumY,
                           __global float* sumC, int w, int h, int first, int chroma, float tw, float lumaT,
                           float chromaT, float motionT) {
  const int x = get_global_id(0), y = get_global_id(1);
  if (x >= w || y >= h) return;
  const int i = y * w + x;
  __global const float* fxp = field;
  __global const float* fyp = field + fw * fh;
  const float px = first ? (float)x : posX[i], py = first ? (float)y : posY[i];
  const float gx = floor(px), gy = floor(py);
  const float ax = px - gx, ay = py - gy;
  const int xa = iclamp((int)gx, 0, w - 1) >> shift, xb = iclamp((int)gx + 1, 0, w - 1) >> shift;
  const int ra = (iclamp((int)gy, 0, h - 1) >> shift) * fw, rb = (iclamp((int)gy + 1, 0, h - 1) >> shift) * fw;
  const float u00 = fxp[ra + xa] * fsx, u01 = fxp[ra + xb] * fsx, u10 = fxp[rb + xa] * fsx, u11 = fxp[rb + xb] * fsx;
  const float v00 = fyp[ra + xa] * fsy, v01 = fyp[ra + xb] * fsy, v10 = fyp[rb + xa] * fsy, v11 = fyp[rb + xb] * fsy;
  const float ut = u00 + (u01 - u00) * ax, ub = u10 + (u11 - u10) * ax;
  const float vt = v00 + (v01 - v00) * ax, vb = v10 + (v11 - v10) * ax;
  const float sx = ut + (ub - ut) * ay, sy = vt + (vb - vt) * ay;
  const float nx = px + sx, ny = py + sy;
  const float travel = fabs(sx) + fabs(sy);
  const float change = fabs(sx - (px - (float)x)) + fabs(sy - (py - (float)y));
  const float penalty = first ? travel : change * 5.0f + travel;
  posX[i] = nx;
  posY[i] = ny;

  const float hx = floor(nx), hy = floor(ny);
  const float bx = nx - hx, by = ny - hy;
  const int X = (int)hx, Y = (int)hy;
  const int c0 = iclamp(X - 2, 0, w - 1), c1 = iclamp(X - 1, 0, w - 1), c2 = iclamp(X, 0, w - 1);
  const int c3 = iclamp(X + 1, 0, w - 1), c4 = iclamp(X + 2, 0, w - 1), c5 = iclamp(X + 3, 0, w - 1);
  const int q0 = iclamp(Y - 2, 0, h - 1) * w, q1 = iclamp(Y - 1, 0, h - 1) * w, q2 = iclamp(Y, 0, h - 1) * w;
  const int q3 = iclamp(Y + 1, 0, h - 1) * w, q4 = iclamp(Y + 2, 0, h - 1) * w, q5 = iclamp(Y + 3, 0, h - 1) * w;
  const int e0 = iclamp(x - 2, 0, w - 1), e1 = x, e2 = iclamp(x + 2, 0, w - 1);
  __global const float* cy0 = centreY + iclamp(y - 2, 0, h - 1) * w;
  __global const float* cy1 = centreY + y * w;
  __global const float* cy2 = centreY + iclamp(y + 2, 0, h - 1) * w;
  const float s00 = bilinear(nY, q0, q1, c0, c1, bx, by), s01 = bilinear(nY, q0, q1, c2, c3, bx, by);
  const float s02 = bilinear(nY, q0, q1, c4, c5, bx, by), s10 = bilinear(nY, q2, q3, c0, c1, bx, by);
  const float s11 = bilinear(nY, q2, q3, c2, c3, bx, by), s12 = bilinear(nY, q2, q3, c4, c5, bx, by);
  const float s20 = bilinear(nY, q4, q5, c0, c1, bx, by), s21 = bilinear(nY, q4, q5, c2, c3, bx, by);
  const float s22 = bilinear(nY, q4, q5, c4, c5, bx, by);
  float distance = 0.0f;
  distance = distance + fabs(s00 - cy0[e0]);
  distance = distance + fabs(s01 - cy0[e1]);
  distance = distance + fabs(s02 - cy0[e2]);
  distance = distance + fabs(s10 - cy1[e0]);
  distance = distance + fabs(s11 - cy1[e1]);
  distance = distance + fabs(s12 - cy1[e2]);
  distance = distance + fabs(s20 - cy2[e0]);
  distance = distance + fabs(s21 - cy2[e1]);
  distance = distance + fabs(s22 - cy2[e2]);
  distance = distance / 9.0f;
  const float pm = fexp(-penalty / motionT);
  const float wy = pm * (fexp(-distance / lumaT) * tw);
  accY[i] = wy * s11 + accY[i];
  sumY[i] = sumY[i] + wy;
  if (chroma) {
    const float wc = pm * (fexp(-distance / chromaT) * tw);
    accU[i] = wc * bilinear(nU, q2, q3, c2, c3, bx, by) + accU[i];
    accV[i] = wc * bilinear(nV, q2, q3, c2, c3, bx, by) + accV[i];
    sumC[i] = sumC[i] + wc;
  }
}
)CLC",
R"CLC(
// Temporal target from the sums; rgb: back to R, G, B; then the correction target - source.
__kernel void k_finish(__global float* t0, __global float* t1, __global float* t2, __global const float* sumY,
                       __global const float* sumC, __global const float* s0, __global const float* s1,
                       __global const float* s2, int n, int chroma, int rgb) {
  const int i = get_global_id(0);
  if (i >= n) return;
  float y = t0[i] / sumY[i];
  if (!chroma) {
    t0[i] = y - s0[i];
    return;
  }
  float cb = t1[i] / sumC[i], cr = t2[i] / sumC[i];
  if (rgb) {
    const float r = y + cr * 1.539648f;
    const float g = (y + cb * -0.183143f) + cr * -0.457675f;
    const float b = y + cb * 1.814180f;
    y = r;
    cb = g;
    cr = b;
  }
  t0[i] = y - s0[i];
  t1[i] = cb - s1[i];
  t2[i] = cr - s2[i];
}

__kernel void k_add(__global const float* src, __global const float* corr, __global float* out, int n) {
  const int i = get_global_id(0);
  if (i < n) out[i] = src[i] + corr[i];
}

// Convolution along x keeping every stride-th sample: o(x) = sum_t k[t] * in(sym(x * stride - radius + t)).
__kernel void k_convolve_h(__global const float* in, __global float* out, __global const float* k, int taps, int iw,
                           int ih, int ow, int stride) {
  const int x = get_global_id(0), y = get_global_id(1);
  if (x >= ow || y >= ih) return;
  __global const float* row = in + y * iw;
  const int base = x * stride - taps / 2;
  float v = 0.0f;
  for (int t = 0; t < taps; t++) v = k[t] * row[symmetric(base + t, iw)] + v;
  out[y * ow + x] = v;
}

__kernel void k_convolve_v(__global const float* in, __global float* out, __global const float* k, int taps, int iw,
                           int ih, int oh, int stride) {
  const int x = get_global_id(0), y = get_global_id(1);
  if (x >= iw || y >= oh) return;
  const int base = y * stride - taps / 2;
  float v = 0.0f;
  for (int t = 0; t < taps; t++) v = k[t] * in[symmetric(base + t, ih) * iw + x] + v;
  out[y * iw + x] = v;
}

// Upsampling along y: four taps around origin y / factor with weights wt[t * size + y].
__kernel void k_reconstruct_v(__global const float* in, __global float* out, __global const float* wt, int iw, int ih,
                              int size, int factor) {
  const int x = get_global_id(0), y = get_global_id(1);
  if (x >= iw || y >= size) return;
  const int origin = y / factor;
  float v = 0.0f;
  for (int t = 0; t < 4; t++) v = wt[t * size + y] * in[symmetric(origin + t - 1, ih) * iw + x] + v;
  out[y * iw + x] = v;
}

__kernel void k_reconstruct_h(__global const float* in, __global float* out, __global const float* wt, int iw, int ih,
                              int size, int factor) {
  const int x = get_global_id(0), y = get_global_id(1);
  if (x >= size || y >= ih) return;
  __global const float* row = in + y * iw;
  const int origin = x / factor;
  const float c0 = row[symmetric(origin - 1, iw)] * wt[x], c1 = row[symmetric(origin, iw)] * wt[size + x];
  const float c2 = row[symmetric(origin + 1, iw)] * wt[2 * size + x];
  const float c3 = row[symmetric(origin + 2, iw)] * wt[3 * size + x];
  out[y * size + x] = ((c0 + c1) + c2) + c3;
}
)CLC"};

}  // namespace gpu
}  // namespace fd
