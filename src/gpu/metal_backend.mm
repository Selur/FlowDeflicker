// SPDX-License-Identifier: MIT
// Metal backend (macOS). Kernels: the OpenCL source translated to MSL (gpu/metal_source.cpp), compiled at run time
// with safe math (no fast-math, no contraction). Buffers are shared with the CPU (unified memory on Apple Silicon);
// all kernels of a frame go into one command buffer, which is committed before the CPU touches buffer contents.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpu/backend.hpp"
#include "gpu/metal_source.hpp"

namespace fd {
namespace gpu {

namespace {

// All Metal GPUs, preferred first: a discrete GPU before integrated ones, then the largest recommended working set.
NSArray<id<MTLDevice>>* devices() {
  NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
  if (all.count == 0) throw std::runtime_error("no Metal GPU found.");
  return [all sortedArrayWithOptions:NSSortStable
                     usingComparator:^NSComparisonResult(id<MTLDevice> a, id<MTLDevice> b) {
                       const bool da = !a.hasUnifiedMemory, db = !b.hasUnifiedMemory;
                       if (da != db) return da ? NSOrderedAscending : NSOrderedDescending;
                       if (a.recommendedMaxWorkingSetSize != b.recommendedMaxWorkingSetSize)
                         return a.recommendedMaxWorkingSetSize > b.recommendedMaxWorkingSetSize ? NSOrderedAscending
                                                                                               : NSOrderedDescending;
                       return NSOrderedSame;
                     }];
}

class MetalBackend : public Backend {
 public:
  explicit MetalBackend(int index) {
    @autoreleasepool {
      NSArray<id<MTLDevice>>* list = devices();
      if (index < 0 || NSUInteger(index) >= list.count)
        throw std::runtime_error("gpu " + std::to_string(index) + " does not exist (" + std::to_string(list.count) +
                                 " Metal GPU(s)).");
      device_ = list[NSUInteger(index)];
      name_ = device_.name.UTF8String;
      memory_ = device_.recommendedMaxWorkingSetSize;
      queue_ = [device_ newCommandQueue];
      MTLCompileOptions* options = [MTLCompileOptions new];
      if (@available(macOS 15.0, *)) {
        options.mathMode = MTLMathModeSafe;
        options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
      } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        options.fastMathEnabled = NO;
#pragma clang diagnostic pop
      }
      NSError* error = nil;
      const std::string source = metalSource();
      library_ = [device_ newLibraryWithSource:[NSString stringWithUTF8String:source.c_str()]
                                       options:options
                                         error:&error];
      if (!library_)
        throw std::runtime_error("Metal kernels do not build on " + name_ + ": " +
                                 std::string(error ? error.localizedDescription.UTF8String : "unknown error"));
    }
  }

  ~MetalBackend() override {
    @autoreleasepool {
      try {
        finish();
      } catch (...) {
      }
    }
  }

  const std::string& deviceName() const override { return name_; }
  uint64_t memory() const override { return memory_; }

  Handle create(size_t floats) override {
    @autoreleasepool {
      id<MTLBuffer> b = [device_ newBufferWithLength:std::max<size_t>(floats, 1) * sizeof(float)
                                             options:MTLResourceStorageModeShared];
      if (!b) throw std::runtime_error("Metal buffer allocation failed.");
      return (__bridge_retained void*)b;
    }
  }

  void release(Handle h) override {
    @autoreleasepool {
      id<MTLBuffer> b = (__bridge_transfer id<MTLBuffer>)h;
      (void)b;
    }
  }

  // The GPU may still use the buffer: everything queued finishes before the CPU writes or reads it.
  void upload(Handle dst, const float* src, size_t floats) override {
    finish();
    std::memcpy(buffer(dst).contents, src, floats * sizeof(float));
  }

  void download(Handle src, float* dst, size_t floats) override {
    finish();
    std::memcpy(dst, buffer(src).contents, floats * sizeof(float));
  }

  void copy(Handle src, size_t srcOffset, Handle dst, size_t dstOffset, size_t floats) override {
    @autoreleasepool {
      endCompute();
      id<MTLBlitCommandEncoder> blit = [commandBuffer() blitCommandEncoder];
      [blit copyFromBuffer:buffer(src)
              sourceOffset:srcOffset * sizeof(float)
                  toBuffer:buffer(dst)
         destinationOffset:dstOffset * sizeof(float)
                      size:floats * sizeof(float)];
      [blit endEncoding];
    }
  }

  void run(const char* name, size_t width, size_t height, std::initializer_list<Arg> args) override {
    @autoreleasepool {
      id<MTLComputePipelineState> pipeline = this->pipeline(name);
      id<MTLComputeCommandEncoder> enc = compute();
      [enc setComputePipelineState:pipeline];
      NSUInteger i = 0;
      for (const Arg& a : args) {
        switch (a.kind) {
          case Arg::Kind::Buffer:
            [enc setBuffer:buffer(a.buffer) offset:0 atIndex:i];
            break;
          case Arg::Kind::Int:
            [enc setBytes:&a.i length:sizeof(int) atIndex:i];
            break;
          case Arg::Kind::Float:
            [enc setBytes:&a.f length:sizeof(float) atIndex:i];
            break;
        }
        i++;
      }
      const NSUInteger simd = pipeline.threadExecutionWidth, maximum = pipeline.maxTotalThreadsPerThreadgroup;
      const MTLSize group = height > 1 ? MTLSizeMake(simd, std::max<NSUInteger>(1, maximum / simd), 1)
                                       : MTLSizeMake(std::min<NSUInteger>(maximum, 256), 1, 1);
      [enc dispatchThreads:MTLSizeMake(width, height, 1) threadsPerThreadgroup:group];
    }
  }

  void finish() override {
    @autoreleasepool {
      if (!commands_) return;
      endCompute();
      [commands_ commit];
      [commands_ waitUntilCompleted];
      NSError* error = commands_.error;
      commands_ = nil;
      if (error)
        throw std::runtime_error("Metal command buffer failed: " + std::string(error.localizedDescription.UTF8String));
    }
  }

 private:
  static id<MTLBuffer> buffer(Handle h) { return (__bridge id<MTLBuffer>)h; }

  id<MTLCommandBuffer> commandBuffer() {
    if (!commands_) commands_ = [queue_ commandBuffer];
    return commands_;
  }

  id<MTLComputeCommandEncoder> compute() {
    if (!encoder_) encoder_ = [commandBuffer() computeCommandEncoder];
    return encoder_;
  }

  void endCompute() {
    if (encoder_) {
      [encoder_ endEncoding];
      encoder_ = nil;
    }
  }

  id<MTLComputePipelineState> pipeline(const char* name) {
    auto it = pipelines_.find(name);
    if (it != pipelines_.end()) return it->second;
    id<MTLFunction> fn = [library_ newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) throw std::runtime_error(std::string("Metal kernel ") + name + " not found.");
    NSError* error = nil;
    id<MTLComputePipelineState> p = [device_ newComputePipelineStateWithFunction:fn error:&error];
    if (!p)
      throw std::runtime_error(std::string("Metal pipeline ") + name + ": " +
                               (error ? error.localizedDescription.UTF8String : "unknown error"));
    pipelines_.emplace(name, p);
    return p;
  }

  std::string name_;
  uint64_t memory_ = 0;
  id<MTLDevice> device_ = nil;
  id<MTLCommandQueue> queue_ = nil;
  id<MTLLibrary> library_ = nil;
  id<MTLCommandBuffer> commands_ = nil;
  id<MTLComputeCommandEncoder> encoder_ = nil;
  std::map<std::string, id<MTLComputePipelineState>> pipelines_;
};

}  // namespace

std::vector<std::string> metalDeviceNames() {
  @autoreleasepool {
    std::vector<std::string> names;
    for (id<MTLDevice> d in devices()) names.push_back(d.name.UTF8String);
    return names;
  }
}

std::unique_ptr<Backend> createMetal(int index) { return std::make_unique<MetalBackend>(index); }

}  // namespace gpu
}  // namespace fd
