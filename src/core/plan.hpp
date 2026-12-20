// SPDX-License-Identifier: MIT
// Host-side planning shared by the CPU and the GPU paths, so that both use the same sizes and filter taps.
#pragma once

#include <utility>
#include <vector>

namespace fd {

// Pyramid levels (height, width) of the flow, finest first; movement 0/1/2 stops at 32/16/4 pixels.
std::vector<std::pair<int, int>> pyramidSizes(int h, int w, int movement);

// Normalised Gaussian taps (radius from the tail below 1/65536); {1} for sigma < 0.01.
std::vector<float> gaussianTaps(float sigma);

// Weights of the four taps around each output position of an upsampling by `factor` (Gaussian, sigma 0.6):
// weight t of position pos at [t * size + pos].
std::vector<float> reconstructWeights(int factor, int size);

// Multi-stage Gaussian: factor 1 -> separable `pre` at full resolution; otherwise `pre` with stride `factor`, then
// `residual` on the reduced image, then upsampling by `factor`.
struct GaussianPlan {
  int factor = 1;
  std::vector<float> pre, residual;
};
GaussianPlan gaussianPlan(double sigma);

}  // namespace fd
