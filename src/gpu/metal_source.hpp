// SPDX-License-Identifier: MIT
#pragma once

#include <string>

namespace fd {
namespace gpu {

// The OpenCL kernels as Metal Shading Language source (see metal_source.cpp).
std::string metalSource();

}  // namespace gpu
}  // namespace fd
