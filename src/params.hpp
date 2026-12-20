// SPDX-License-Identifier: MIT
// Parameters shared by both host interfaces.
#pragma once

#include <stdexcept>
#include <string>

#include "core/engine.hpp"

namespace fd {

class Args {
 public:
  virtual ~Args() = default;
  virtual bool has(const char* name) const = 0;
  virtual int i(const char* name, int def) const = 0;
  virtual double f(const char* name, double def) const = 0;
  virtual std::string s(const char* name, const std::string& def) const = 0;
};

inline Settings buildSettings(const Args& a) {
  Settings s;
  s.movement = a.i("movement", s.movement);
  s.luma = a.f("luma", s.luma);
  s.chroma = a.f("chroma", s.chroma);
  s.motion = a.f("motion", s.motion);
  s.texture = a.f("texture", s.texture);
  s.opt = a.i("opt", s.opt);
  std::string backend = a.s("backend", "cpu");
  for (char& ch : backend) ch = char(ch >= 'A' && ch <= 'Z' ? ch - 'A' + 'a' : ch);
  if (backend == "cpu") {
    s.backend = Backend::CPU;
  } else if (backend == "opencl") {
    s.backend = Backend::OpenCL;
  } else if (backend == "metal") {
    s.backend = Backend::Metal;
  } else {
    throw std::runtime_error("FlowDeflicker: backend must be \"cpu\", \"opencl\" or \"metal\".");
  }
  s.gpu = a.i("gpu", s.gpu);
  if (s.movement < -1 || s.movement > 2) throw std::runtime_error("FlowDeflicker: movement must be -1, 0, 1 or 2.");
  auto percent = [](const char* name, double v) {
    if (!(v >= 0.0 && v <= 100.0)) throw std::runtime_error(std::string("FlowDeflicker: ") + name + " must be 0-100.");
  };
  percent("luma", s.luma);
  percent("chroma", s.chroma);
  percent("motion", s.motion);
  percent("texture", s.texture);
  if (s.opt < -1 || s.opt > 5) throw std::runtime_error("FlowDeflicker: opt must be between -1 and 5.");
  if (s.gpu < 0) throw std::runtime_error("FlowDeflicker: gpu must be 0 or more.");
  return s;
}

// Error text for an opt the CPU or this build cannot run.
inline std::string optError(int opt) {
  static const char* const need[] = {"?", "SSE2", "SSE4.1", "AVX", "AVX2", "NEON"};
  return "opt=" + std::to_string(opt) + " requires " + need[opt > 0 && opt < 6 ? opt : 0] + ".";
}

}  // namespace fd
