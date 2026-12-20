// SPDX-License-Identifier: MIT
// Metal Shading Language source made from the OpenCL kernels (gpu/cl_source.hpp), so both backends run one body per
// kernel. The OpenCL source keeps to a small subset that this translation covers:
// - kernel parameters are "__global [const ]float* name", "int name" or "float name"; they become buffers and
//   constant references with [[buffer(i)]] in parameter order (the order of the engine's arguments);
// - get_global_id(0/1) become the grid position, __global becomes device, as_float becomes as_type<float>.
#include "gpu/metal_source.hpp"

#include <stdexcept>
#include <string>
#include <vector>

#include "gpu/cl_source.hpp"

namespace fd {
namespace gpu {

namespace {

std::string trim(const std::string& s) {
  const size_t a = s.find_first_not_of(" \t\r\n");
  if (a == std::string::npos) return std::string();
  const size_t b = s.find_last_not_of(" \t\r\n");
  return s.substr(a, b - a + 1);
}

void replaceAll(std::string& s, const std::string& from, const std::string& to) {
  for (size_t p = s.find(from); p != std::string::npos; p = s.find(from, p + to.size())) s.replace(p, from.size(), to);
}

std::string parameter(const std::string& p, int index) {
  const std::string t = trim(p);
  const std::string at = " [[buffer(" + std::to_string(index) + ")]]";
  const size_t space = t.find_last_of(" *");
  const std::string name = t.substr(space + 1);
  if (t.rfind("__global const float*", 0) == 0) return "device const float* " + name + at;
  if (t.rfind("__global float*", 0) == 0) return "device float* " + name + at;
  if (t.rfind("int ", 0) == 0) return "constant int& " + name + at;
  if (t.rfind("float ", 0) == 0) return "constant float& " + name + at;
  throw std::runtime_error("Metal translation: unsupported kernel parameter \"" + t + "\"");
}

}  // namespace

std::string metalSource() {
  std::string cl;
  for (const char* part : kSource) cl += part;
  std::string out;
  size_t pos = 0;
  const std::string key = "__kernel void ";
  for (size_t k = cl.find(key); k != std::string::npos; k = cl.find(key, pos)) {
    out += cl.substr(pos, k - pos);
    const size_t open = cl.find('(', k), close = cl.find(')', open);
    const std::string name = cl.substr(k + key.size(), open - k - key.size());
    std::vector<std::string> params;
    size_t start = open + 1;
    for (size_t c = start; c <= close; c++) {
      if (cl[c] == ',' || c == close) {
        params.push_back(cl.substr(start, c - start));
        start = c + 1;
      }
    }
    out += "kernel void " + name + "(";
    for (size_t i = 0; i < params.size(); i++) out += parameter(params[i], int(i)) + ",\n    ";
    out += "uint2 fd_gid [[thread_position_in_grid]])";
    pos = close + 1;
  }
  out += cl.substr(pos);
  replaceAll(out, "#pragma OPENCL FP_CONTRACT OFF", "#pragma METAL fp contract(off)");
  replaceAll(out, "__global ", "device ");
  replaceAll(out, "get_global_id(0)", "int(fd_gid.x)");
  replaceAll(out, "get_global_id(1)", "int(fd_gid.y)");
  replaceAll(out, "as_float(", "as_type<float>(");
  return "#include <metal_stdlib>\nusing namespace metal;\n" + out;
}

}  // namespace gpu
}  // namespace fd
