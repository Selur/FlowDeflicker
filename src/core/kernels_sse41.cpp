// SPDX-License-Identifier: MIT
// Kernels for one instruction set: the flags of this file's library decide which (see meson.build).
#include "core/kernels_impl.hpp"

namespace fd {
const KernelTable& kernelsSSE41() { return table(); }
}  // namespace fd
