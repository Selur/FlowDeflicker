// SPDX-License-Identifier: MIT
// What the GPU engine needs from a GPU API: buffers, transfers, kernel launches. One implementation per API
// (OpenCL everywhere, Metal on macOS); the engine itself (gpu/engine.cpp) knows nothing about the API.
#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

namespace fd {
namespace gpu {

using Handle = void*;  // an API buffer (cl_mem, MTLBuffer)

// Kernel argument: a buffer, an int or a float, in the order of the kernel's parameters.
struct Arg {
  enum class Kind { Buffer, Int, Float } kind;
  Handle buffer = nullptr;
  int i = 0;
  float f = 0.0f;
  Arg(Handle b) : kind(Kind::Buffer), buffer(b) {}  // NOLINT: implicit on purpose
  Arg(int v) : kind(Kind::Int), i(v) {}             // NOLINT
  Arg(float v) : kind(Kind::Float), f(v) {}         // NOLINT
};

class Backend {
 public:
  virtual ~Backend() = default;
  virtual const std::string& deviceName() const = 0;
  virtual uint64_t memory() const = 0;  // device memory in bytes

  virtual Handle create(size_t floats) = 0;
  virtual void release(Handle h) = 0;

  // Blocking transfers between host and device.
  virtual void upload(Handle dst, const float* src, size_t floats) = 0;
  virtual void download(Handle src, float* dst, size_t floats) = 0;
  // Device copy, offsets and size in floats.
  virtual void copy(Handle src, size_t srcOffset, Handle dst, size_t dstOffset, size_t floats) = 0;

  // Launches kernel `name` over a width x height grid (height 1: one-dimensional).
  virtual void run(const char* name, size_t width, size_t height, std::initializer_list<Arg> args) = 0;
  // Waits until all queued work is done.
  virtual void finish() = 0;
};

// OpenCL: names of the GPUs, preferred first (discrete before integrated, then the most memory); throws if the
// runtime or a GPU is missing. createOpenCL opens the GPU at that index and builds the kernels.
std::vector<std::string> openclDeviceNames();
std::unique_ptr<Backend> createOpenCL(int index);

#if defined(__APPLE__)
// Metal (macOS): the same for Metal GPUs.
std::vector<std::string> metalDeviceNames();
std::unique_ptr<Backend> createMetal(int index);
#endif

}  // namespace gpu
}  // namespace fd
