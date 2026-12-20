// SPDX-License-Identifier: MIT
// OpenCL backend. The runtime is loaded at first use, so the plugin does not depend on it.
#define CL_TARGET_OPENCL_VERSION 120
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#include <CL/cl.h>

#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "gpu/backend.hpp"
#include "gpu/cl_source.hpp"

namespace fd {
namespace gpu {

namespace {

#define FD_CL_FUNCTIONS(X)                                                                                           \
  X(clGetPlatformIDs) X(clGetDeviceIDs) X(clGetDeviceInfo) X(clCreateContext) X(clReleaseContext)                    \
  X(clCreateCommandQueue) X(clReleaseCommandQueue) X(clCreateBuffer) X(clReleaseMemObject)                           \
  X(clCreateProgramWithSource) X(clBuildProgram) X(clGetProgramBuildInfo) X(clReleaseProgram) X(clCreateKernel)      \
  X(clReleaseKernel) X(clSetKernelArg) X(clEnqueueNDRangeKernel) X(clEnqueueWriteBuffer) X(clEnqueueReadBuffer)      \
  X(clEnqueueCopyBuffer) X(clFinish)

struct ClApi {
#define FD_DECLARE(name) decltype(&::name) name = nullptr;
  FD_CL_FUNCTIONS(FD_DECLARE)
#undef FD_DECLARE
  bool load() {
#ifdef _WIN32
    HMODULE m = LoadLibraryW(L"OpenCL.dll");
    if (!m) return false;
    auto sym = [&](const char* n) { return reinterpret_cast<void*>(GetProcAddress(m, n)); };
#elif defined(__APPLE__)
    void* m = dlopen("/System/Library/Frameworks/OpenCL.framework/OpenCL", RTLD_NOW | RTLD_LOCAL);
    if (!m) return false;
    auto sym = [&](const char* n) { return dlsym(m, n); };
#else
    void* m = dlopen("libOpenCL.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!m) m = dlopen("libOpenCL.so", RTLD_NOW | RTLD_LOCAL);
    if (!m) return false;
    auto sym = [&](const char* n) { return dlsym(m, n); };
#endif
#define FD_LOAD(name)                                  \
  name = reinterpret_cast<decltype(name)>(sym(#name)); \
  if (!name) return false;
    FD_CL_FUNCTIONS(FD_LOAD)
#undef FD_LOAD
    return true;
  }
};

ClApi& cl() {
  static ClApi api;
  static const bool loaded = api.load();
  if (!loaded) throw std::runtime_error("OpenCL runtime not found.");
  return api;
}

void ck(cl_int e, const char* what) {
  if (e != CL_SUCCESS)
    throw std::runtime_error(std::string("OpenCL ") + what + " failed (error " + std::to_string(e) + ").");
}

std::string deviceString(cl_device_id d, cl_device_info what) {
  size_t n = 0;
  cl().clGetDeviceInfo(d, what, 0, nullptr, &n);
  std::string s(n, '\0');
  if (n) cl().clGetDeviceInfo(d, what, n, &s[0], nullptr);
  while (!s.empty() && s.back() == '\0') s.pop_back();
  return s;
}

// All OpenCL GPUs, preferred first: a discrete GPU (no memory shared with the host) before integrated ones, then the
// most memory.
std::vector<cl_device_id> gpus() {
  auto& c = cl();
  cl_uint platforms = 0;
  if (c.clGetPlatformIDs(0, nullptr, &platforms) != CL_SUCCESS || platforms == 0)
    throw std::runtime_error("no OpenCL platform found.");
  std::vector<cl_platform_id> ids(platforms);
  ck(c.clGetPlatformIDs(platforms, ids.data(), nullptr), "clGetPlatformIDs");
  std::vector<cl_device_id> out;
  for (cl_platform_id p : ids) {
    cl_uint n = 0;
    if (c.clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nullptr, &n) != CL_SUCCESS || n == 0) continue;
    std::vector<cl_device_id> d(n);
    if (c.clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, n, d.data(), nullptr) == CL_SUCCESS)
      out.insert(out.end(), d.begin(), d.end());
  }
  if (out.empty()) throw std::runtime_error("no OpenCL GPU found.");
  auto score = [](cl_device_id d) {
    cl_ulong memory = 0;
    cl_bool unified = CL_FALSE;
    cl().clGetDeviceInfo(d, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(memory), &memory, nullptr);
    cl().clGetDeviceInfo(d, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(unified), &unified, nullptr);
    return std::make_pair(unified ? 0 : 1, memory);
  };
  std::stable_sort(out.begin(), out.end(), [&](cl_device_id a, cl_device_id b) { return score(a) > score(b); });
  return out;
}

class OpenCLBackend : public Backend {
 public:
  explicit OpenCLBackend(int index) {
    auto& c = cl();
    const std::vector<cl_device_id> list = gpus();
    if (index < 0 || size_t(index) >= list.size())
      throw std::runtime_error("gpu " + std::to_string(index) + " does not exist (" + std::to_string(list.size()) +
                               " OpenCL GPU(s)).");
    cl_device_id d = list[size_t(index)];
    name_ = deviceString(d, CL_DEVICE_NAME);
    c.clGetDeviceInfo(d, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(memory_), &memory_, nullptr);
    cl_int e = CL_SUCCESS;
    ctx_ = c.clCreateContext(nullptr, 1, &d, nullptr, nullptr, &e);
    ck(e, "clCreateContext");
    queue_ = c.clCreateCommandQueue(ctx_, d, 0, &e);
    ck(e, "clCreateCommandQueue");
    const size_t parts = sizeof(kSource) / sizeof(kSource[0]);
    program_ = c.clCreateProgramWithSource(ctx_, cl_uint(parts), const_cast<const char**>(kSource), nullptr, &e);
    ck(e, "clCreateProgramWithSource");
    // Correctly rounded division and square root give the same bits as the CPU kernels.
    cl_device_fp_config fp = 0;
    c.clGetDeviceInfo(d, CL_DEVICE_SINGLE_FP_CONFIG, sizeof(fp), &fp, nullptr);
    const char* options = (fp & CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT) ? "-cl-fp32-correctly-rounded-divide-sqrt" : "";
    if (c.clBuildProgram(program_, 1, &d, options, nullptr, nullptr) != CL_SUCCESS) {
      size_t n = 0;
      c.clGetProgramBuildInfo(program_, d, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n);
      std::string log(n, '\0');
      if (n) c.clGetProgramBuildInfo(program_, d, CL_PROGRAM_BUILD_LOG, n, &log[0], nullptr);
      throw std::runtime_error("OpenCL kernels do not build on " + name_ + ": " + log);
    }
  }

  ~OpenCLBackend() override {
    for (auto& k : kernels_) cl().clReleaseKernel(k.second);
    if (program_) cl().clReleaseProgram(program_);
    if (queue_) cl().clReleaseCommandQueue(queue_);
    if (ctx_) cl().clReleaseContext(ctx_);
  }

  const std::string& deviceName() const override { return name_; }
  uint64_t memory() const override { return memory_; }

  Handle create(size_t floats) override {
    cl_int e = CL_SUCCESS;
    cl_mem m = cl().clCreateBuffer(ctx_, CL_MEM_READ_WRITE, std::max<size_t>(floats, 1) * sizeof(float), nullptr, &e);
    ck(e, "clCreateBuffer");
    return m;
  }

  void release(Handle h) override { cl().clReleaseMemObject(static_cast<cl_mem>(h)); }

  void upload(Handle dst, const float* src, size_t floats) override {
    ck(cl().clEnqueueWriteBuffer(queue_, static_cast<cl_mem>(dst), CL_TRUE, 0, floats * sizeof(float), src, 0,
                                 nullptr, nullptr),
       "clEnqueueWriteBuffer");
  }

  void download(Handle src, float* dst, size_t floats) override {
    ck(cl().clEnqueueReadBuffer(queue_, static_cast<cl_mem>(src), CL_TRUE, 0, floats * sizeof(float), dst, 0,
                                nullptr, nullptr),
       "clEnqueueReadBuffer");
  }

  void copy(Handle src, size_t srcOffset, Handle dst, size_t dstOffset, size_t floats) override {
    ck(cl().clEnqueueCopyBuffer(queue_, static_cast<cl_mem>(src), static_cast<cl_mem>(dst), srcOffset * sizeof(float),
                                dstOffset * sizeof(float), floats * sizeof(float), 0, nullptr, nullptr),
       "clEnqueueCopyBuffer");
  }

  void run(const char* name, size_t width, size_t height, std::initializer_list<Arg> args) override {
    cl_kernel k = kernel(name);
    cl_uint i = 0;
    for (const Arg& a : args) {
      cl_int e = CL_SUCCESS;
      switch (a.kind) {
        case Arg::Kind::Buffer: {
          const cl_mem m = static_cast<cl_mem>(a.buffer);
          e = cl().clSetKernelArg(k, i, sizeof(cl_mem), &m);
          break;
        }
        case Arg::Kind::Int:
          e = cl().clSetKernelArg(k, i, sizeof(int), &a.i);
          break;
        case Arg::Kind::Float:
          e = cl().clSetKernelArg(k, i, sizeof(float), &a.f);
          break;
      }
      ck(e, "clSetKernelArg");
      i++;
    }
    const size_t global[2] = {width, height};
    ck(cl().clEnqueueNDRangeKernel(queue_, k, height > 1 ? 2 : 1, nullptr, global, nullptr, 0, nullptr, nullptr),
       name);
  }

  void finish() override { ck(cl().clFinish(queue_), "clFinish"); }

 private:
  cl_kernel kernel(const char* name) {
    auto it = kernels_.find(name);
    if (it != kernels_.end()) return it->second;
    cl_int e = CL_SUCCESS;
    cl_kernel k = cl().clCreateKernel(program_, name, &e);
    ck(e, name);
    kernels_.emplace(name, k);
    return k;
  }

  std::string name_;
  cl_ulong memory_ = 0;
  cl_context ctx_ = nullptr;
  cl_command_queue queue_ = nullptr;
  cl_program program_ = nullptr;
  std::map<std::string, cl_kernel> kernels_;
};

}  // namespace

std::vector<std::string> openclDeviceNames() {
  std::vector<std::string> names;
  for (cl_device_id d : gpus()) names.push_back(deviceString(d, CL_DEVICE_NAME));
  return names;
}

std::unique_ptr<Backend> createOpenCL(int index) { return std::make_unique<OpenCLBackend>(index); }

}  // namespace gpu
}  // namespace fd
