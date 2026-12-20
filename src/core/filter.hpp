// SPDX-License-Identifier: MIT
// Host-independent part of the filter: shot window from the scene change properties, conversion of the samples to
// float planes and back, and the working planes and flow fields shared by neighbouring output frames.
#pragma once

#include <cstddef>
#include <cstdint>
#include <future>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

#include "core/engine.hpp"
#include "gpu/engine.hpp"

namespace fd {

struct Format {
  int width = 0, height = 0;
  int planes = 3;    // 1 or 3
  bool rgb = false;  // R, G, B planes; otherwise Y, U, V (4:4:4) or Y alone
  int bits = 8;      // 8-16 integer or 32 float
  bool fp = false;
};

struct ConstPlanes {
  const uint8_t* ptr[3] = {nullptr, nullptr, nullptr};
  ptrdiff_t stride[3] = {0, 0, 0};
};

struct Planes {
  uint8_t* ptr[3] = {nullptr, nullptr, nullptr};
  ptrdiff_t stride[3] = {0, 0, 0};
};

class FrameSource {
 public:
  virtual ~FrameSource() = default;
  virtual ConstPlanes planes(int t) = 0;
  // _SceneChangePrev / _SceneChangeNext of frame t: 1 set, 0 not set or missing.
  virtual bool sceneChangePrev(int t) = 0;
  virtual bool sceneChangeNext(int t) = 0;
};

// Values computed once per key and kept for the next output frames (least recently used dropped first). Threads that
// ask for a value another thread is computing wait for it.
template <class Key, class T>
class SharedCache {
 public:
  using Ptr = std::shared_ptr<const T>;
  explicit SharedCache(size_t capacity) : capacity_(capacity) {}
  template <class Compute>
  Ptr get(const Key& key, Compute&& compute);

 private:
  std::mutex mutex_;
  std::map<Key, std::shared_future<Ptr>> entries_;
  std::list<Key> order_;
  size_t capacity_;
};

class Filter {
 public:
  Filter(const Settings& s, const Format& f, int numFrames);
  // Frames the output frame n reads (inclusive).
  std::pair<int, int> requestRange(int n) const;
  // Shot window of frame n inside the requested range.
  std::pair<int, int> window(int n, FrameSource& src) const;
  void render(int n, FrameSource& src, Planes out);
  // Name of the GPU (OpenCL or Metal backend), empty on the CPU.
  std::string deviceName() const { return gpu_ ? gpu_->deviceName() : std::string(); }

 private:
  void load(const ConstPlanes& in, Frame& f) const;
  void store(const Frame& f, Planes out) const;

  Settings s_;
  Format f_;
  int numFrames_;
  const KernelTable* k_ = nullptr;
  SharedCache<int, Frame> frames_;                // working planes (Y, Cb, Cr) by frame number
  SharedCache<std::pair<int, int>, Flow> flows_;  // flow fields by (from, to)
  std::unique_ptr<gpu::Engine> gpu_;
};

template <class Key, class T>
template <class Compute>
typename SharedCache<Key, T>::Ptr SharedCache<Key, T>::get(const Key& key, Compute&& compute) {
  std::promise<Ptr> promise;
  std::shared_future<Ptr> future;
  bool owner = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = entries_.find(key);
    if (it != entries_.end()) {
      order_.remove(key);
      order_.push_back(key);
      future = it->second;
    } else {
      future = promise.get_future().share();
      entries_.emplace(key, future);
      order_.push_back(key);
      owner = true;
      while (order_.size() > capacity_) {
        entries_.erase(order_.front());
        order_.pop_front();
      }
    }
  }
  if (owner) {
    try {
      promise.set_value(compute());
    } catch (...) {
      promise.set_exception(std::current_exception());
      std::lock_guard<std::mutex> lock(mutex_);
      entries_.erase(key);
      order_.remove(key);
    }
  }
  return future.get();
}

}  // namespace fd
