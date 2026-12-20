// SPDX-License-Identifier: MIT
// Runtime instruction set selection.
#include "core/kernels.hpp"

#if defined(FD_X86)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace fd {

#if defined(FD_X86)
namespace {

void cpuid(int leaf, int sub, unsigned r[4]) {
#if defined(_MSC_VER)
  int t[4];
  __cpuidex(t, leaf, sub);
  for (int i = 0; i < 4; i++) r[i] = unsigned(t[i]);
#else
  __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
}

unsigned long long xgetbv0() {
#if defined(_MSC_VER)
  return _xgetbv(0);
#else
  unsigned lo, hi;
  __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
  return (static_cast<unsigned long long>(hi) << 32) | lo;
#endif
}

struct Features {
  bool sse41 = false, avx = false, avx2 = false;
};

Features detect() {
  Features f;
  unsigned r[4];
  cpuid(0, 0, r);
  const unsigned maxLeaf = r[0];
  cpuid(1, 0, r);
  f.sse41 = (r[2] >> 19) & 1;
  const bool osxsave = (r[2] >> 27) & 1, avx = (r[2] >> 28) & 1;
  const unsigned long long xcr0 = osxsave ? xgetbv0() : 0;
  f.avx = avx && (xcr0 & 0x06) == 0x06;  // the OS saves XMM and YMM state
  if (maxLeaf >= 7) {
    cpuid(7, 0, r);
    f.avx2 = f.avx && ((r[1] >> 5) & 1);
  }
  return f;
}

}  // namespace
#endif

namespace {

// Tiers without a gather instruction: the accumulation has 52 scattered loads per pixel and runs faster as the scalar
// C kernel (identical results by construction).
KernelTable scalarAccumulate(const KernelTable& t) {
  KernelTable r = t;
  r.accumulate = kernelsC().accumulate;
  return r;
}

}  // namespace

const char* isaName(Isa isa) {
  switch (isa) {
    case Isa::C: return "C";
    case Isa::SSE2: return "SSE2";
    case Isa::SSE41: return "SSE4.1";
    case Isa::AVX: return "AVX";
    case Isa::AVX2: return "AVX2";
    case Isa::NEON: return "NEON";
  }
  return "?";
}

bool selectKernels(int opt, const KernelTable** table, Isa* isa) {
  if (opt == 0) {
    *table = &kernelsC();
    *isa = Isa::C;
    return true;
  }
#if defined(FD_X86)
  static const Features f = detect();
  if (opt == -1) opt = f.avx2 ? 4 : (f.avx ? 3 : (f.sse41 ? 2 : 1));
  switch (opt) {
    case 1: {
      static const KernelTable sse2 = scalarAccumulate(kernelsSSE2());
      *table = &sse2;
      *isa = Isa::SSE2;
      return true;
    }
    case 2: {
      static const KernelTable sse41 = scalarAccumulate(kernelsSSE41());
      *table = &sse41;
      *isa = Isa::SSE41;
      return f.sse41;
    }
    case 3: {
      static const KernelTable avx = scalarAccumulate(kernelsAVX());
      *table = &avx;
      *isa = Isa::AVX;
      return f.avx;
    }
    case 4:
      *table = &kernelsAVX2();
      *isa = Isa::AVX2;
      return f.avx2;
    default:
      return false;
  }
#elif defined(FD_NEON)
  if (opt == -1 || opt == 5) {  // NEON is part of the AArch64 base set
    static const KernelTable neon = scalarAccumulate(kernelsNEON());
    *table = &neon;
    *isa = Isa::NEON;
    return true;
  }
  return false;
#else
  if (opt == -1) {
    *table = &kernelsC();
    *isa = Isa::C;
    return true;
  }
  return false;
#endif
}

}  // namespace fd
