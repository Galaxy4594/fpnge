// Copyright 2021 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef FPNGE_SELF_INCLUDE

#include "fpnge.h"
#include <algorithm>
#include <array>
#include <assert.h>
#include <cstddef>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <type_traits>
#include <utility>
#include <vector>
#ifndef FPNGE_NO_THREADS
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#endif

#ifndef FPNGE_NO_THREADS
namespace {
std::atomic<size_t> g_fpnge_num_threads{0};

class FpngeThreadPool {
public:
  static FpngeThreadPool &Instance() {
    static FpngeThreadPool pool;
    return pool;
  }
  size_t MaxThreads() const { return max_threads_; }

  void Run(size_t n_tasks, const std::function<void(size_t)> &fn) {
    if (n_tasks <= 1) {
      if (n_tasks == 1) fn(0);
      return;
    }
    std::lock_guard<std::mutex> call_lock(call_mtx_);
    EnsureWorkers(n_tasks - 1);
    {
      std::lock_guard<std::mutex> lk(mtx_);
      cur_fn_ = &fn;
      active_workers_ = n_tasks - 1;
      remaining_.store(n_tasks - 1, std::memory_order_release);
      gen_++;
    }
    cv_.notify_all();
    // Calling thread runs task 0 directly to avoid extra context switch.
    fn(0);
    if (remaining_.load(std::memory_order_acquire) != 0) {
      std::unique_lock<std::mutex> lk(done_mtx_);
      done_cv_.wait(lk, [&]() {
        return remaining_.load(std::memory_order_acquire) == 0;
      });
    }
  }

  ~FpngeThreadPool() {
    {
      std::lock_guard<std::mutex> lk(mtx_);
      stop_ = true;
      gen_++;
    }
    cv_.notify_all();
    for (auto &t : workers_) {
      if (t.joinable()) t.join();
    }
  }

private:
  FpngeThreadPool() {
    unsigned hc = std::thread::hardware_concurrency();
    if (hc == 0) hc = 1;
    max_threads_ = hc > 16 ? 16 : hc;
  }
  void EnsureWorkers(size_t needed) {
    while (workers_.size() < needed) {
      size_t id = workers_.size() + 1;
      workers_.emplace_back([this, id]() { WorkerLoop(id); });
    }
  }
  void WorkerLoop(size_t id) {
    uint64_t my_gen = 0;
    for (;;) {
      const std::function<void(size_t)> *fn = nullptr;
      bool run_me = false;
      {
        std::unique_lock<std::mutex> lk(mtx_);
        cv_.wait(lk, [&]() { return stop_ || gen_ != my_gen; });
        if (stop_) return;
        my_gen = gen_;
        if (id <= active_workers_) {
          fn = cur_fn_;
          run_me = true;
        }
      }
      if (run_me) {
        (*fn)(id);
        if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
          std::lock_guard<std::mutex> lk(done_mtx_);
          done_cv_.notify_one();
        }
      }
    }
  }

  size_t max_threads_ = 1;
  std::mutex call_mtx_;
  std::mutex mtx_;
  std::condition_variable cv_;
  std::mutex done_mtx_;
  std::condition_variable done_cv_;
  std::vector<std::thread> workers_;
  const std::function<void(size_t)> *cur_fn_ = nullptr;
  size_t active_workers_ = 0;
  std::atomic<size_t> remaining_{0};
  uint64_t gen_ = 0;
  bool stop_ = false;
};
} // namespace

extern "C" void FPNGESetNumThreads(size_t num_threads) {
  g_fpnge_num_threads.store(num_threads > 16 ? 16 : num_threads,
                            std::memory_order_relaxed);
}

extern "C" size_t FPNGEGetNumThreads(void) {
  size_t explicit_t = g_fpnge_num_threads.load(std::memory_order_relaxed);
  if (explicit_t > 0) return explicit_t;
  if (const char *env = getenv("FPNGE_THREADS")) {
    int v = atoi(env);
    if (v >= 1 && v <= 16) return static_cast<size_t>(v);
  }
  return FpngeThreadPool::Instance().MaxThreads();
}
#else
extern "C" void FPNGESetNumThreads(size_t) {}
extern "C" size_t FPNGEGetNumThreads(void) { return 1; }
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define FORCE_INLINE_LAMBDA
#define FORCE_INLINE __forceinline
#define NOINLINE __declspec(noinline)
#define __SSE4_1__ 1
#define __PCLMUL__ 1
#else
#define FORCE_INLINE_LAMBDA __attribute__((always_inline))
#define FORCE_INLINE __attribute__((always_inline)) inline
#define NOINLINE __attribute__((noinline))
#endif

#if defined(__x86_64__) || defined(__amd64__) || defined(__LP64) ||            \
    defined(_M_X64) || defined(_M_AMD64) ||                                    \
    (defined(_WIN64) && !defined(_M_ARM64))
#define PLATFORM_AMD64 1
#endif

#if defined(__AVX2__) || defined(__SSE4_1__)
#include <immintrin.h>
#else
#error Requires SSE4.1 support minimum
#endif

#ifdef __AVX2__
#define FPNGE_COMPILE_AVX2 1
#else
#define FPNGE_COMPILE_AVX2 0
#endif

#ifdef __PCLMUL__
#define FPNGE_COMPILE_PCLMUL 1
#else
#define FPNGE_COMPILE_PCLMUL 0
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) &&  \
    defined(__AVX2__)
#define FPNGE_COMPILE_AVX512 1
#else
#define FPNGE_COMPILE_AVX512 0
#endif

#ifdef __AVX512VBMI__
#define FPNGE_COMPILE_AVX512VBMI 1
#else
#define FPNGE_COMPILE_AVX512VBMI 0
#endif

#ifdef __VPCLMULQDQ__
#define FPNGE_COMPILE_VPCLMULQDQ 1
#else
#define FPNGE_COMPILE_VPCLMULQDQ 0
#endif

#if FPNGE_COMPILE_AVX512 && FPNGE_COMPILE_AVX2 && defined(__BMI2__) &&         \
    FPNGE_COMPILE_PCLMUL
#define FPNGE_NEED_AVX512_DISPATCH 0
#else
#define FPNGE_NEED_AVX512_DISPATCH 1
#endif

#if FPNGE_COMPILE_AVX512 ||                                                    \
    (FPNGE_COMPILE_AVX2 && defined(__BMI2__) && FPNGE_COMPILE_PCLMUL)
#define FPNGE_NEED_AVX2_DISPATCH 0
#else
#define FPNGE_NEED_AVX2_DISPATCH 1
#endif

#if (defined(__clang__) || defined(__GNUC__)) && !defined(_MSC_VER) &&         \
    defined(PLATFORM_AMD64) && (defined(__SSE4_1__) || FPNGE_COMPILE_AVX2) &&  \
    (FPNGE_NEED_AVX2_DISPATCH || FPNGE_NEED_AVX512_DISPATCH) &&                \
    !defined(FPNGE_DISABLE_DYNAMIC_DISPATCH)
#define FPNGE_ENABLE_DYNAMIC_DISPATCH 1
#else
#define FPNGE_ENABLE_DYNAMIC_DISPATCH 0
#endif

#if (FPNGE_COMPILE_PCLMUL || FPNGE_ENABLE_DYNAMIC_DISPATCH) &&                 \
    !(FPNGE_COMPILE_AVX512 && FPNGE_COMPILE_PCLMUL &&                          \
      FPNGE_COMPILE_VPCLMULQDQ && !FPNGE_ENABLE_DYNAMIC_DISPATCH) &&           \
    (defined(__clang__) || defined(__GNUC__)) && !defined(_MSC_VER) &&         \
    defined(PLATFORM_AMD64)
__attribute__((target("avx2,vpclmulqdq"), always_inline)) static inline __m256i
Crc32Fold256(__m256i src, __m256i d, __m256i k) {
  return _mm256_xor_si256(
      _mm256_xor_si256(_mm256_clmulepi64_epi128(src, k, 0x01),
                       _mm256_clmulepi64_epi128(src, k, 0x10)),
      d);
}
__attribute__((target("avx2,vpclmulqdq"))) static size_t
Crc32UpdateVpclmul(__m128i &x0, __m128i &x1, __m128i &x2, __m128i &x3,
                   const unsigned char *__restrict data, size_t len) {
  const __m256i k128 = _mm256_set_epi64x(
      static_cast<long long>(0x1e88ef372ULL),
      static_cast<long long>(0x14a7fe880ULL),
      static_cast<long long>(0x1e88ef372ULL),
      static_cast<long long>(0x14a7fe880ULL));
  const __m256i k64 = _mm256_set_epi64x(
      static_cast<long long>(0x154442bd4ULL),
      static_cast<long long>(0x1c6e41596ULL),
      static_cast<long long>(0x154442bd4ULL),
      static_cast<long long>(0x1c6e41596ULL));
  __m256i v0 = _mm256_set_m128i(x1, x0);
  __m256i v1 = _mm256_set_m128i(x3, x2);
  __m256i v2 = _mm256_loadu_si256((const __m256i *)(data + 0));
  __m256i v3 = _mm256_loadu_si256((const __m256i *)(data + 32));
  size_t i = 64;
  for (; i + 128 <= len; i += 128) {
    v0 = Crc32Fold256(v0, _mm256_loadu_si256((const __m256i *)(data + i + 0)),
                      k128);
    v1 = Crc32Fold256(v1, _mm256_loadu_si256((const __m256i *)(data + i + 32)),
                      k128);
    v2 = Crc32Fold256(v2, _mm256_loadu_si256((const __m256i *)(data + i + 64)),
                      k128);
    v3 = Crc32Fold256(v3, _mm256_loadu_si256((const __m256i *)(data + i + 96)),
                      k128);
  }
  v0 = Crc32Fold256(v0, v2, k64);
  v1 = Crc32Fold256(v1, v3, k64);
  for (; i + 64 <= len; i += 64) {
    v0 = Crc32Fold256(v0, _mm256_loadu_si256((const __m256i *)(data + i + 0)),
                      k64);
    v1 = Crc32Fold256(v1, _mm256_loadu_si256((const __m256i *)(data + i + 32)),
                      k64);
  }
  x0 = _mm256_castsi256_si128(v0);
  x1 = _mm256_extracti128_si256(v0, 1);
  x2 = _mm256_castsi256_si128(v1);
  x3 = _mm256_extracti128_si256(v1, 1);
  return i;
}
static bool HasVpclmul() {
  static const bool s_has = []() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") &&
           __builtin_cpu_supports("vpclmulqdq");
  }();
  return s_has;
}
#define FPNGE_HAS_RUNTIME_VPCLMUL 1
#else
#define FPNGE_HAS_RUNTIME_VPCLMUL 0
#endif

#if FPNGE_ENABLE_DYNAMIC_DISPATCH
#define FPNGE_SELF_INCLUDE

namespace {
namespace base {
#define FPNGE_AVX2 FPNGE_COMPILE_AVX2
#define FPNGE_PCLMUL FPNGE_COMPILE_PCLMUL
#define FPNGE_AVX512 FPNGE_COMPILE_AVX512
#define FPNGE_AVX512VBMI (FPNGE_COMPILE_AVX512 && FPNGE_COMPILE_AVX512VBMI)
#define FPNGE_VPCLMULQDQ                                                       \
  (FPNGE_COMPILE_AVX512 && FPNGE_COMPILE_PCLMUL && FPNGE_COMPILE_VPCLMULQDQ)
#include "fpnge.cc"
#undef FPNGE_AVX2
#undef FPNGE_PCLMUL
#undef FPNGE_AVX512
#undef FPNGE_AVX512VBMI
#undef FPNGE_VPCLMULQDQ
} // namespace base

#if FPNGE_NEED_AVX2_DISPATCH
#ifdef __clang__
#pragma clang attribute push(                                                  \
    __attribute__((target("avx,avx2,pclmul,bmi2"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpsabi"
#pragma GCC target("avx,avx2,pclmul,bmi2")
#endif
namespace avx2 {
#define FPNGE_AVX2 1
#define FPNGE_PCLMUL 1
#define FPNGE_AVX512 0
#define FPNGE_AVX512VBMI 0
#define FPNGE_VPCLMULQDQ 0
#include "fpnge.cc"
#undef FPNGE_AVX2
#undef FPNGE_PCLMUL
#undef FPNGE_AVX512
#undef FPNGE_AVX512VBMI
#undef FPNGE_VPCLMULQDQ
} // namespace avx2
#ifdef __clang__
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#pragma GCC pop_options
#endif
#endif // FPNGE_NEED_AVX2_DISPATCH

#if FPNGE_NEED_AVX512_DISPATCH
#ifdef __clang__
#pragma clang attribute push(                                                  \
    __attribute__((                                                            \
        target("avx,avx2,pclmul,bmi2,avx512f,avx512bw,avx512vl"))),            \
    apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpsabi"
#pragma GCC target("avx,avx2,pclmul,bmi2,avx512f,avx512bw,avx512vl")
#endif
namespace avx512 {
#define FPNGE_AVX2 1
#define FPNGE_PCLMUL 1
#define FPNGE_AVX512 1
#define FPNGE_AVX512VBMI (FPNGE_COMPILE_AVX512 && FPNGE_COMPILE_AVX512VBMI)
#define FPNGE_VPCLMULQDQ (FPNGE_COMPILE_AVX512 && FPNGE_COMPILE_VPCLMULQDQ)
#include "fpnge.cc"
#undef FPNGE_AVX2
#undef FPNGE_PCLMUL
#undef FPNGE_AVX512
#undef FPNGE_AVX512VBMI
#undef FPNGE_VPCLMULQDQ
} // namespace avx512
#ifdef __clang__
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#pragma GCC pop_options
#endif
#endif // FPNGE_NEED_AVX512_DISPATCH
} // namespace

using EncodeImplFn = size_t (*)(size_t, size_t, const void *, size_t, size_t,
                                size_t, void *, const struct FPNGEOptions *);

static NOINLINE EncodeImplFn SelectEncodeImpl() {
  __builtin_cpu_init();
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("pclmul") &&
      __builtin_cpu_supports("bmi2")) {
#if FPNGE_NEED_AVX512_DISPATCH
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl")) {
      return &avx512::FPNGEEncodeImpl;
    }
#endif
#if FPNGE_NEED_AVX2_DISPATCH
    return &avx2::FPNGEEncodeImpl;
#endif
  }
  return &base::FPNGEEncodeImpl;
}

extern "C" size_t FPNGEEncode(size_t bytes_per_channel, size_t num_channels,
                              const void *data, size_t width, size_t row_stride,
                              size_t height, void *output,
                              const struct FPNGEOptions *options) {
  static const EncodeImplFn impl = SelectEncodeImpl();
  return impl(bytes_per_channel, num_channels, data, width, row_stride, height,
              output, options);
}

#undef FPNGE_SELF_INCLUDE
#else // !FPNGE_ENABLE_DYNAMIC_DISPATCH
#define FPNGE_AVX2 FPNGE_COMPILE_AVX2
#define FPNGE_PCLMUL FPNGE_COMPILE_PCLMUL
#define FPNGE_AVX512 FPNGE_COMPILE_AVX512
#define FPNGE_AVX512VBMI (FPNGE_COMPILE_AVX512 && FPNGE_COMPILE_AVX512VBMI)
#define FPNGE_VPCLMULQDQ                                                       \
  (FPNGE_COMPILE_AVX512 && FPNGE_COMPILE_PCLMUL && FPNGE_COMPILE_VPCLMULQDQ)
#endif // FPNGE_ENABLE_DYNAMIC_DISPATCH

#endif // !FPNGE_SELF_INCLUDE

#if defined(FPNGE_SELF_INCLUDE) || !FPNGE_ENABLE_DYNAMIC_DISPATCH

namespace {

template <size_t W> struct Simd;

#define FPNGE_DEFINE_SIMD_COMMON(VEC, PFX, SI)                                 \
  using Vec = VEC;                                                             \
  static FORCE_INLINE Vec setzero() { return PFX##_setzero_##SI(); }           \
  static FORCE_INLINE Vec load(const void *p) {                                \
    return PFX##_load_##SI(reinterpret_cast<const VEC *>(p));                  \
  }                                                                            \
  static FORCE_INLINE Vec loadu(const void *p) {                               \
    return PFX##_loadu_##SI(reinterpret_cast<const VEC *>(p));                 \
  }                                                                            \
  static FORCE_INLINE void store(void *p, Vec v) {                             \
    PFX##_store_##SI(reinterpret_cast<VEC *>(p), v);                           \
  }                                                                            \
  static FORCE_INLINE void storeu(void *p, Vec v) {                            \
    PFX##_storeu_##SI(reinterpret_cast<VEC *>(p), v);                          \
  }                                                                            \
  static FORCE_INLINE Vec set1_epi8(char v) { return PFX##_set1_epi8(v); }     \
  static FORCE_INLINE Vec set1_epi16(short v) { return PFX##_set1_epi16(v); }  \
  static FORCE_INLINE Vec set1_epi32(int v) { return PFX##_set1_epi32(v); }    \
  static FORCE_INLINE Vec bit_and(Vec a, Vec b) {                              \
    return PFX##_and_##SI(a, b);                                               \
  }                                                                            \
  static FORCE_INLINE Vec bit_andnot(Vec a, Vec b) {                           \
    return PFX##_andnot_##SI(a, b);                                            \
  }                                                                            \
  static FORCE_INLINE Vec bit_or(Vec a, Vec b) { return PFX##_or_##SI(a, b); } \
  static FORCE_INLINE Vec bit_xor(Vec a, Vec b) {                              \
    return PFX##_xor_##SI(a, b);                                               \
  }                                                                            \
  static FORCE_INLINE Vec add_epi8(Vec a, Vec b) {                             \
    return PFX##_add_epi8(a, b);                                               \
  }                                                                            \
  static FORCE_INLINE Vec sub_epi8(Vec a, Vec b) {                             \
    return PFX##_sub_epi8(a, b);                                               \
  }                                                                            \
  static FORCE_INLINE Vec adds_epu8(Vec a, Vec b) {                            \
    return PFX##_adds_epu8(a, b);                                              \
  }                                                                            \
  static FORCE_INLINE Vec subs_epu8(Vec a, Vec b) {                            \
    return PFX##_subs_epu8(a, b);                                              \
  }                                                                            \
  static FORCE_INLINE Vec min_epu8(Vec a, Vec b) {                             \
    return PFX##_min_epu8(a, b);                                               \
  }                                                                            \
  static FORCE_INLINE Vec max_epu8(Vec a, Vec b) {                             \
    return PFX##_max_epu8(a, b);                                               \
  }                                                                            \
  static FORCE_INLINE Vec avg_epu8(Vec a, Vec b) {                             \
    return PFX##_avg_epu8(a, b);                                               \
  }                                                                            \
  static FORCE_INLINE Vec abs_epi8(Vec a) { return PFX##_abs_epi8(a); }        \
  static FORCE_INLINE Vec add_epi16(Vec a, Vec b) {                            \
    return PFX##_add_epi16(a, b);                                              \
  }                                                                            \
  static FORCE_INLINE Vec add_epi32(Vec a, Vec b) {                            \
    return PFX##_add_epi32(a, b);                                              \
  }                                                                            \
  static FORCE_INLINE Vec add_epi64(Vec a, Vec b) {                            \
    return PFX##_add_epi64(a, b);                                              \
  }                                                                            \
  static FORCE_INLINE Vec mul_epu32(Vec a, Vec b) {                            \
    return PFX##_mul_epu32(a, b);                                              \
  }                                                                            \
  static FORCE_INLINE Vec mulhi_epu16(Vec a, Vec b) {                          \
    return PFX##_mulhi_epu16(a, b);                                            \
  }                                                                            \
  static FORCE_INLINE Vec maddubs_epi16(Vec a, Vec b) {                        \
    return PFX##_maddubs_epi16(a, b);                                          \
  }                                                                            \
  static FORCE_INLINE Vec madd_epi16(Vec a, Vec b) {                           \
    return PFX##_madd_epi16(a, b);                                             \
  }                                                                            \
  static FORCE_INLINE Vec sad_epu8(Vec a, Vec b) {                             \
    return PFX##_sad_epu8(a, b);                                               \
  }                                                                            \
  template <int N> static FORCE_INLINE Vec slli_epi16(Vec a) {                 \
    return PFX##_slli_epi16(a, N);                                             \
  }                                                                            \
  template <int N> static FORCE_INLINE Vec srli_epi16(Vec a) {                 \
    return PFX##_srli_epi16(a, N);                                             \
  }                                                                            \
  template <int N> static FORCE_INLINE Vec slli_epi32(Vec a) {                 \
    return PFX##_slli_epi32(a, N);                                             \
  }                                                                            \
  template <int N> static FORCE_INLINE Vec srli_epi32(Vec a) {                 \
    return PFX##_srli_epi32(a, N);                                             \
  }                                                                            \
  template <int N> static FORCE_INLINE Vec srli_epi64(Vec a) {                 \
    return PFX##_srli_epi64(a, N);                                             \
  }                                                                            \
  static FORCE_INLINE Vec shuffle_epi8(Vec a, Vec b) {                         \
    return PFX##_shuffle_epi8(a, b);                                           \
  }                                                                            \
  static FORCE_INLINE Vec unpacklo_epi8(Vec a, Vec b) {                        \
    return PFX##_unpacklo_epi8(a, b);                                          \
  }                                                                            \
  static FORCE_INLINE Vec unpackhi_epi8(Vec a, Vec b) {                        \
    return PFX##_unpackhi_epi8(a, b);                                          \
  }

#define FPNGE_DEFINE_SIMD_VECMASK(VEC, PFX)                                    \
  using LaneMask = uint32_t;                                                   \
  static FORCE_INLINE Vec cmpeq_epi8(Vec a, Vec b) {                           \
    return PFX##_cmpeq_epi8(a, b);                                             \
  }                                                                            \
  static FORCE_INLINE uint32_t movemask_epi8(Vec a) {                          \
    return static_cast<uint32_t>(PFX##_movemask_epi8(a));                      \
  }                                                                            \
  static FORCE_INLINE LaneMask nonzero_mask(Vec v) {                           \
    return kMask & ~movemask_epi8(cmpeq_epi8(v, setzero()));                   \
  }                                                                            \
  static FORCE_INLINE Vec blendv_epi8(Vec a, Vec b, Vec mask) {                \
    return PFX##_blendv_epi8(a, b, mask);                                      \
  }

#define FPNGE_DEFINE_SIMD_VARSHIFT(VEC, PFX)                                   \
  static FORCE_INLINE Vec sllv_epi32(Vec a, Vec count) {                       \
    return PFX##_sllv_epi32(a, count);                                         \
  }                                                                            \
  static FORCE_INLINE Vec srlv_epi64(Vec a, Vec count) {                       \
    return PFX##_srlv_epi64(a, count);                                         \
  }

#define FPNGE_DEFINE_SIMD_KMASK(VEC, PFX, MASK, WIDTH)                         \
  using Mask = MASK;                                                           \
  enum : MASK { kAllMask = static_cast<MASK>(~0ULL) };                         \
  static FORCE_INLINE Mask active_mask(size_t n) {                             \
    return static_cast<Mask>(static_cast<MASK>(~0ULL) >> ((WIDTH) - n));       \
  }                                                                            \
  static FORCE_INLINE Vec mask_mov_epi8(Vec src, Mask k, Vec a) {              \
    return PFX##_mask_mov_epi8(src, k, a);                                     \
  }                                                                            \
  /* Use mask_mov_epi8 + shuffle_epi8 (folds to masked vpshufb) to avoid   */  \
  /* Clang 21 avx512vlbwintrin.h no-evex512 inline errors in _mm_mask_*_epi8.*/ \
  static FORCE_INLINE Vec maskz_shuffle_epi8(Mask k, Vec a, Vec b) {           \
    return mask_mov_epi8(setzero(), k, shuffle_epi8(a, b));                    \
  }                                                                            \
  static FORCE_INLINE Vec mask_shuffle_epi8(Vec src, Mask k, Vec a, Vec b) {   \
    return mask_mov_epi8(src, k, shuffle_epi8(a, b));                          \
  }                                                                            \
  static FORCE_INLINE Mask movepi8_mask(Vec a) {                               \
    return PFX##_movepi8_mask(a);                                              \
  }

template <> struct Simd<16> {
  enum : size_t { kWidth = 16 };
  enum : uint32_t { kMask = 0xffffU, kLaneLo = 0x0001u };
  FPNGE_DEFINE_SIMD_COMMON(__m128i, _mm, si128)
  FPNGE_DEFINE_SIMD_VECMASK(__m128i, _mm)
#if FPNGE_AVX2
  FPNGE_DEFINE_SIMD_VARSHIFT(__m128i, _mm)
#endif
#if FPNGE_AVX512
  FPNGE_DEFINE_SIMD_KMASK(__m128i, _mm, __mmask16, 16)
#endif
  static FORCE_INLINE Vec set1_epi64(long long v) {
    return _mm_set1_epi64x(v);
  }
  static FORCE_INLINE Vec bcast128(__m128i v) { return v; }
  static FORCE_INLINE Vec zext128(__m128i v) { return v; }
  static FORCE_INLINE Vec int2vec(int v) { return _mm_cvtsi32_si128(v); }
  static FORCE_INLINE __m128i extract128(Vec v, size_t) { return v; }
};

#if FPNGE_AVX2
template <> struct Simd<32> {
  enum : size_t { kWidth = 32 };
  enum : uint32_t { kMask = 0xffffffffU, kLaneLo = 0x00010001u };
  FPNGE_DEFINE_SIMD_COMMON(__m256i, _mm256, si256)
  FPNGE_DEFINE_SIMD_VECMASK(__m256i, _mm256)
  FPNGE_DEFINE_SIMD_VARSHIFT(__m256i, _mm256)
  static FORCE_INLINE Vec set1_epi64(long long v) {
    return _mm256_set1_epi64x(v);
  }
  static FORCE_INLINE Vec bcast128(__m128i v) {
    return _mm256_broadcastsi128_si256(v);
  }
  static FORCE_INLINE Vec zext128(__m128i v) {
    // workaround for compilers not supporting _mm256_zextsi128_si256
#if (defined(__clang__) && __clang_major__ >= 5 &&                             \
     (!defined(__APPLE__) || __clang_major__ >= 7)) ||                         \
    (defined(__GNUC__) && __GNUC__ >= 10) ||                                   \
    (defined(_MSC_VER) && _MSC_VER >= 1910)
    return _mm256_zextsi128_si256(v);
#elif defined(__OPTIMIZE__)
    // technically incorrect, but should work fine most of the time
    return _mm256_castsi128_si256(v);
#else
    // _mm256_insert_epi32 is unavailable on MSVC 19.0, so prefer the following
    return _mm256_inserti128_si256(_mm256_setzero_si256(), v, 0);
#endif
  }
  static FORCE_INLINE Vec int2vec(int v) {
    return zext128(_mm_cvtsi32_si128(v));
  }
  static FORCE_INLINE __m128i extract128(Vec v, size_t lane) {
    return lane == 0 ? _mm256_castsi256_si128(v)
                     : _mm256_extracti128_si256(v, 1);
  }
};
#endif

#if FPNGE_AVX512
template <> struct Simd<64> {
  using LaneMask = uint64_t;
  enum : size_t { kWidth = 64 };
  enum : uint64_t { kLaneLo = 0x0001000100010001ULL };
  FPNGE_DEFINE_SIMD_COMMON(__m512i, _mm512, si512)
  FPNGE_DEFINE_SIMD_VARSHIFT(__m512i, _mm512)
  FPNGE_DEFINE_SIMD_KMASK(__m512i, _mm512, __mmask64, 64)
  static FORCE_INLINE Vec set1_epi64(long long v) {
    return _mm512_set1_epi64(v);
  }
  static FORCE_INLINE Vec bcast128(__m128i v) {
    return _mm512_broadcast_i32x4(v);
  }
  static FORCE_INLINE Vec zext128(__m128i v) {
#if (defined(__clang__) && __clang_major__ >= 5 &&                             \
     (!defined(__APPLE__) || __clang_major__ >= 7)) ||                         \
    (defined(__GNUC__) && __GNUC__ >= 10) ||                                   \
    (defined(_MSC_VER) && _MSC_VER >= 1910)
    return _mm512_zextsi128_si512(v);
#else
    return _mm512_inserti32x4(_mm512_setzero_si512(), v, 0);
#endif
  }
  static FORCE_INLINE Vec int2vec(int v) {
    return zext128(_mm_cvtsi32_si128(v));
  }
  static FORCE_INLINE LaneMask nonzero_mask(Vec v) {
    return ~static_cast<uint64_t>(
        _mm512_cmpeq_epi8_mask(v, _mm512_setzero_si512()));
  }
  static FORCE_INLINE __m128i extract128(Vec v, size_t lane) {
    switch (lane) {
    case 0:
      return _mm512_castsi512_si128(v);
    case 1:
      return _mm512_extracti32x4_epi32(v, 1);
    case 2:
      return _mm512_extracti32x4_epi32(v, 2);
    default:
      return _mm512_extracti32x4_epi32(v, 3);
    }
  }
};
#endif

#undef FPNGE_DEFINE_SIMD_COMMON
#undef FPNGE_DEFINE_SIMD_VECMASK
#undef FPNGE_DEFINE_SIMD_VARSHIFT
#undef FPNGE_DEFINE_SIMD_KMASK

#if FPNGE_AVX512
constexpr size_t kSimdWidth = 64;
#elif FPNGE_AVX2
constexpr size_t kSimdWidth = 32;
#else
constexpr size_t kSimdWidth = 16;
#endif
using DefaultSimd = Simd<kSimdWidth>;
using Vec = DefaultSimd::Vec;

alignas(16) constexpr uint8_t kBitReverseNibbleLookup[16] = {
    0b0000, 0b1000, 0b0100, 0b1100, 0b0010, 0b1010, 0b0110, 0b1110,
    0b0001, 0b1001, 0b0101, 0b1101, 0b0011, 0b1011, 0b0111, 0b1111,
};

static constexpr uint8_t kLZ77NBits[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1,
                                           1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
                                           4, 4, 4, 4, 5, 5, 5, 5, 0};

static constexpr uint16_t kLZ77Base[29] = {
    3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
    31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};

static uint16_t BitReverse(size_t nbits, uint16_t bits) {
  uint16_t rev16 = (kBitReverseNibbleLookup[bits & 0xF] << 12) |
                   (kBitReverseNibbleLookup[(bits >> 4) & 0xF] << 8) |
                   (kBitReverseNibbleLookup[(bits >> 8) & 0xF] << 4) |
                   (kBitReverseNibbleLookup[bits >> 12]);
  return rev16 >> (16 - nbits);
}

struct HuffmanTable {
  uint8_t nbits[286];
  uint16_t end_bits;

  alignas(16) uint8_t approx_nbits[16];

  alignas(16) uint8_t first16_nbits[16];
  alignas(16) uint8_t first16_bits[16];

  alignas(16) uint8_t last16_nbits_rev[16];
  alignas(16) uint8_t last16_bits_rev[16];
  alignas(16) uint8_t first16_saved_nbits[16];
  alignas(16) uint8_t last16_saved_nbits_rev[16];

#if FPNGE_AVX512VBMI
  alignas(64) uint8_t short_nbits_lut[64] = {};
  alignas(64) uint8_t short_bits_lut[64] = {};
  alignas(64) uint8_t short_saved_lut[64] = {};
#endif

  static constexpr uint8_t kMidNBits = 12;

  alignas(16) uint8_t mid_lowbits[16];
  uint8_t mid_nbits;

  uint32_t lz77_length_nbits[259] = {};
  uint32_t lz77_length_bits[259] = {};
  uint32_t lz77_length_sym[259] = {};

  uint32_t dist_nbits, dist_bits;

  // Computes nbits[i] for i <= n, subject to min_limit[i] <= nbits[i] <=
  // max_limit[i], so to minimize sum(nbits[i] * freqs[i]).
  static void ComputeCodeLengths(const uint64_t *freqs, size_t n,
                                 uint8_t *min_limit, uint8_t *max_limit,
                                 uint8_t *nbits, size_t target_slots = 0) {
    size_t precision = 0;
    uint64_t freqsum = 0;
    for (size_t i = 0; i < n; i++) {
      assert(freqs[i] != 0);
      freqsum += freqs[i];
      if (min_limit[i] < 1)
        min_limit[i] = 1;
      assert(min_limit[i] <= max_limit[i]);
      precision = std::max<size_t>(max_limit[i], precision);
    }
    const size_t max_off =
        target_slots ? target_slots : (size_t(1) << precision);
    const size_t stride = max_off + 1;

    auto run_dp = [&](auto *dynp) {
      using T = typename std::remove_pointer<decltype(dynp)>::type;
      const T infty = static_cast<T>(freqsum * precision);
      std::fill(dynp, dynp + stride * (n + 1), infty);
      dynp[0] = 0;
      for (size_t sym = 0; sym < n; sym++) {
        const T *prev_row = dynp + sym * stride;
        T *cur_row = dynp + (sym + 1) * stride;
        const T f = static_cast<T>(freqs[sym]);
        for (size_t bits = min_limit[sym]; bits <= max_limit[sym]; bits++) {
          const size_t off_delta = size_t(1) << (precision - bits);
          const T add = f * static_cast<T>(bits);
          for (size_t off = 0; off + off_delta <= max_off; off++) {
            T cand = prev_row[off] + add;
            if (cand < cur_row[off + off_delta]) {
              cur_row[off + off_delta] = cand;
            }
          }
        }
      }

      size_t sym = n;
      size_t off = max_off;
      while (sym-- > 0) {
        assert(off > 0);
        const T *prev_row = dynp + sym * stride;
        const T cur_val = dynp[(sym + 1) * stride + off];
        const T f = static_cast<T>(freqs[sym]);
        for (size_t bits = min_limit[sym]; bits <= max_limit[sym]; bits++) {
          const size_t off_delta = size_t(1) << (precision - bits);
          if (off_delta <= off &&
              cur_val == prev_row[off - off_delta] + f * static_cast<T>(bits)) {
            off -= off_delta;
            nbits[sym] = bits;
            break;
          }
        }
      }
    };

    // Stack fast path (fits in L1/L2, zero heap allocs for all fpnge calls).
    constexpr size_t kMaxStackElems = 34 * 242;
    const size_t total_elems = stride * (n + 1);
    if (total_elems <= kMaxStackElems &&
        freqsum * precision < (uint64_t(1) << 31)) {
      uint32_t stack_dp[kMaxStackElems];
      run_dp(stack_dp);
    } else if (total_elems <= kMaxStackElems) {
      uint64_t stack_dp[kMaxStackElems];
      run_dp(stack_dp);
    } else {
      std::vector<uint64_t> heap_dp(total_elems);
      run_dp(heap_dp.data());
    }
  }

  void ComputeNBits(const uint64_t *collected_data) {
    constexpr uint64_t kBaselineData[286] = {
        113, 54, 28, 18, 12, 9, 7, 6, 5, 4, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1,
        1,   1,  1,  1,  1,  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1,   1,  1,  1,  1,  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1,   1,  1,  1,  1,  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1,   1,  1,  1,  1,  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1,   1,  1,  1,  1,  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1,   1,  1,  1,  1,  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1,   1,  1,  1,  1,  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1,   1,  1,  1,  1,  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1,   1,  1,  1,  1,  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1,   1,  1,  1,  1,  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1,   1,  1,  1,  1,  1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 4, 5, 6, 7, 9,
        12,  18, 29, 54, 1,  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1,   1,  1,  1,  1,  1, 1, 1, 1, 1, 1, 1, 1,
    };

    uint64_t data[286];

    for (size_t i = 0; i < 286; i++) {
      data[i] = collected_data[i] + kBaselineData[i];
    }

    // The 15 fake symbols (14 mid groups + 1 tail group) are fixed at length 8,
    // consuming 15 of the 256 Kraft slots. Solve DP only on the 33 free symbols
    // over the remaining 241 slots (mathematically identical to the 48-symbol DP).
    uint64_t free_data[33];
    uint8_t free_min[33] = {};
    uint8_t free_max[33];
    for (size_t i = 0; i < 33; i++) {
      free_max[i] = 8;
    }
    for (size_t i = 0; i < 16; i++) {
      free_data[i] = data[i];
    }
    for (size_t j = 0; j < 16; j++) {
      free_data[16 + j] = data[240 + j];
    }
    free_data[32] = data[285];

    uint8_t free_nbits[33] = {};
    ComputeCodeLengths(free_data, 33, free_min, free_max, free_nbits, 256 - 15);

    // Compute "extra" code lengths for symbols >= 256, except 285.
    uint8_t tail_nbits[29] = {};
    uint8_t tail_min_limit[29] = {};
    uint8_t tail_max_limit[29] = {};
    for (size_t i = 0; i < 29; i++) {
      tail_min_limit[i] = 4;
      tail_max_limit[i] = 7;
    }
    ComputeCodeLengths(data + 256, 29, tail_min_limit, tail_max_limit,
                       tail_nbits);

    for (size_t i = 0; i < 16; i++) {
      nbits[i] = free_nbits[i];
    }
    for (size_t i = 16; i < 240; i++) {
      nbits[i] = 12;
    }
    for (size_t i = 0; i < 16; i++) {
      nbits[240 + i] = free_nbits[16 + i];
    }
    for (size_t i = 0; i < 29; i++) {
      nbits[256 + i] = 8 + tail_nbits[i];
    }
    nbits[285] = free_nbits[32];
  }

  void ComputeCanonicalCode(const uint8_t *nbits, uint16_t *bits) {
    uint8_t code_length_counts[16] = {};
    for (size_t i = 0; i < 286; i++) {
      code_length_counts[nbits[i]]++;
    }
    uint16_t next_code[16] = {};
    uint16_t code = 0;
    for (size_t i = 1; i < 16; i++) {
      code = (code + code_length_counts[i - 1]) << 1;
      next_code[i] = code;
    }
    for (size_t i = 0; i < 286; i++) {
      bits[i] = BitReverse(nbits[i], next_code[nbits[i]]++);
    }
  }

  void FillNBits() {
    for (size_t i = 0; i < 16; i++) {
      first16_nbits[i] = nbits[i];
      last16_nbits_rev[i] = nbits[255 - i];
      first16_saved_nbits[i] = kMidNBits - nbits[i];
      last16_saved_nbits_rev[i] = kMidNBits - nbits[255 - i];
#if FPNGE_AVX512VBMI
      short_nbits_lut[i] = nbits[240 + i];
      short_nbits_lut[16 + i] = nbits[i];
      short_saved_lut[i] = kMidNBits - nbits[240 + i];
      short_saved_lut[16 + i] = first16_saved_nbits[i];
#endif
    }
    mid_nbits = nbits[16];
    assert(mid_nbits == kMidNBits);
    for (size_t i = 16; i < 240; i++) {
      assert(nbits[i] == kMidNBits);
    }
    // Construct lz77 lookup tables.
    for (size_t i = 0; i < 29; i++) {
      for (size_t j = 0; j < (1U << kLZ77NBits[i]); j++) {
        lz77_length_nbits[kLZ77Base[i] + j] = nbits[257 + i] + kLZ77NBits[i];
        lz77_length_sym[kLZ77Base[i] + j] = 257 + i;
      }
    }

    dist_nbits = 1;

    approx_nbits[0] =
        nbits[0] - 1; // subtract 1 as a fudge for catering for RLE
    for (size_t i = 1; i < 15; i++) {
      approx_nbits[i] = (nbits[i] + nbits[256 - i] + 1) / 2;
    }
    approx_nbits[15] = mid_nbits;
  }

  void FillBits() {
    uint16_t bits[286];
    ComputeCanonicalCode(nbits, bits);
    for (size_t i = 0; i < 16; i++) {
      first16_bits[i] = bits[i];
      last16_bits_rev[i] = bits[255 - i];
#if FPNGE_AVX512VBMI
      short_bits_lut[i] = bits[240 + i];
      short_bits_lut[16 + i] = bits[i];
#endif
    }
    mid_lowbits[0] = mid_lowbits[15] = 0;
    for (size_t i = 16; i < 240; i += 16) {
      mid_lowbits[i / 16] = bits[i] & ((1U << (mid_nbits - 4)) - 1);
    }
    for (size_t i = 16; i < 240; i++) {
      assert((uint32_t(mid_lowbits[i / 16]) |
              (kBitReverseNibbleLookup[i % 16] << (mid_nbits - 4))) == bits[i]);
    }
    end_bits = bits[256];
    // Construct lz77 lookup tables.
    for (size_t i = 0; i < 29; i++) {
      for (size_t j = 0; j < (1U << kLZ77NBits[i]); j++) {
        lz77_length_bits[kLZ77Base[i] + j] =
            bits[257 + i] | (j << nbits[257 + i]);
      }
    }

    dist_bits = 0;
  }

  HuffmanTable(const uint64_t *collected_data) {
    ComputeNBits(collected_data);
    FillNBits();
    FillBits();
  }

  // estimate for CollectSymbolCounts
  // only fills nbits; skips computing actual codes
  HuffmanTable() {
    // the following is similar to ComputeNBits(0, 0, 0 ...), but much faster
    constexpr uint8_t collapsed_nbits[] = {
        2,  3,  4,  5,  5,  6,  6,  6,  7,  7,  7,  7,  8,  8,  8,  8,
        8,  8,  8,  8,  8,  7,  7,  7,  7,  6,  6,  6,  5,  5,  4,  3,

        13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13,
        13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 12, 12, 12, 8};
    for (size_t i = 0; i < 16; i++) {
      nbits[i] = collapsed_nbits[i];
      nbits[240 + i] = collapsed_nbits[16 + i];
    }
    for (size_t i = 16; i < 240; i++) {
      nbits[i] = 12;
    }
    for (size_t i = 0; i < 30; i++) {
      nbits[256 + i] = collapsed_nbits[32 + i];
    }

    FillNBits();
  }
};

struct BitWriter {
  FORCE_INLINE void Write(uint32_t count, uint64_t bits) {
    buffer |= bits << bits_in_buffer;
    bits_in_buffer += count;
    memcpy(out, &buffer, 8);
    size_t bytes_in_buffer = bits_in_buffer >> 3;
    bits_in_buffer &= 7;
    buffer >>= bytes_in_buffer * 8;
    out += bytes_in_buffer;
  }

  void ZeroPadToByte() {
    if (bits_in_buffer != 0) {
      Write(8 - bits_in_buffer, 0);
    }
  }

  void WriteBytes(const char *data, size_t count) {
    if (count > 0) {
      memcpy(out, data, count);
      out += count;
    }
  }

  unsigned char *out;
  uint32_t bits_in_buffer = 0;
  uint64_t buffer = 0;
};

static void WriteHuffmanCode(const HuffmanTable &table,
                             BitWriter *__restrict writer) {
  constexpr uint8_t kCodeLengthNbits[] = {
      4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 0, 0, 0,
  };
  constexpr uint8_t kCodeLengthOrder[] = {
      16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
  };
  writer->Write(5, 29); // all lit/len codes
  writer->Write(5, 0);  // distance code up to dist, included
  writer->Write(4, 15); // all code length codes
  for (size_t i = 0; i < 19; i++) {
    writer->Write(3, kCodeLengthNbits[kCodeLengthOrder[i]]);
  }

  for (size_t i = 0; i < 286; i++) {
    writer->Write(4, kBitReverseNibbleLookup[table.nbits[i]]);
  }
  writer->Write(4, 0b1000);
}

#if FPNGE_PCLMUL
alignas(64) static const uint8_t pshufb_shf_table[] = {
    0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a,
    0x8b, 0x8c, 0x8d, 0x8e, 0x8f, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05,
    0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f};

class Crc32 {
  __m128i x0, x1, x2, x3;
#if !FPNGE_VPCLMULQDQ && FPNGE_HAS_RUNTIME_VPCLMUL
  bool has_vpclmul;
#endif

  static inline __m128i double_xor(__m128i a, __m128i b, __m128i c) {
#if FPNGE_AVX512 || defined(__AVX512VL__)
    return _mm_ternarylogic_epi32(a, b, c, 0x96);
#else
    return _mm_xor_si128(_mm_xor_si128(a, b), c);
#endif
  }
  static inline __m128i do_one_fold(__m128i src, __m128i data) {
    const auto k1k2 = _mm_set_epi32(1, 0x54442bd4, 1, 0xc6e41596);
    return double_xor(_mm_clmulepi64_si128(src, k1k2, 0x01),
                      _mm_clmulepi64_si128(src, k1k2, 0x10), data);
  }
#if !FPNGE_VPCLMULQDQ
  static inline __m128i do_one_fold128(__m128i src, __m128i data) {
    const auto k128 = _mm_set_epi32(1, 0xe88ef372, 1, 0x4a7fe880);
    return double_xor(_mm_clmulepi64_si128(src, k128, 0x01),
                      _mm_clmulepi64_si128(src, k128, 0x10), data);
  }
#endif

public:
  Crc32() {
    x0 = _mm_cvtsi32_si128(0x9db42487);
    x1 = _mm_setzero_si128();
    x2 = _mm_setzero_si128();
    x3 = _mm_setzero_si128();
#if !FPNGE_VPCLMULQDQ && FPNGE_HAS_RUNTIME_VPCLMUL
    has_vpclmul = HasVpclmul();
#endif
  }
  size_t update(const unsigned char *__restrict data, size_t len) {
#if FPNGE_VPCLMULQDQ
    auto amount = len & ~63;
    if (amount >= 64) {
      const auto k1k2 =
          _mm512_broadcast_i32x4(_mm_set_epi32(1, 0x54442bd4, 1, 0xc6e41596));
      __m512i x = _mm512_castsi128_si512(x0);
      x = _mm512_inserti32x4(x, x1, 1);
      x = _mm512_inserti32x4(x, x2, 2);
      x = _mm512_inserti32x4(x, x3, 3);
      for (size_t i = 0; i < amount; i += 64) {
        auto d =
            _mm512_loadu_si512(reinterpret_cast<const __m512i *>(data + i));
        x = _mm512_ternarylogic_epi32(_mm512_clmulepi64_epi128(x, k1k2, 0x01),
                                      _mm512_clmulepi64_epi128(x, k1k2, 0x10),
                                      d, 0x96);
      }
      x0 = _mm512_castsi512_si128(x);
      x1 = _mm512_extracti32x4_epi32(x, 1);
      x2 = _mm512_extracti32x4_epi32(x, 2);
      x3 = _mm512_extracti32x4_epi32(x, 3);
    }
    return amount;
#else
#if FPNGE_HAS_RUNTIME_VPCLMUL
    if (len >= 1024 && has_vpclmul) {
      return Crc32UpdateVpclmul(x0, x1, x2, x3, data, len);
    }
#endif
    size_t i = 0;
    if (len >= 128) {
      __m128i y0 = x0, y1 = x1, y2 = x2, y3 = x3;
      __m128i y4 = _mm_loadu_si128((const __m128i *)(data + 0x00));
      __m128i y5 = _mm_loadu_si128((const __m128i *)(data + 0x10));
      __m128i y6 = _mm_loadu_si128((const __m128i *)(data + 0x20));
      __m128i y7 = _mm_loadu_si128((const __m128i *)(data + 0x30));
      i = 64;
      for (; i + 128 <= len; i += 128) {
        y0 = do_one_fold128(y0, _mm_loadu_si128((const __m128i *)(data + i + 0x00)));
        y1 = do_one_fold128(y1, _mm_loadu_si128((const __m128i *)(data + i + 0x10)));
        y2 = do_one_fold128(y2, _mm_loadu_si128((const __m128i *)(data + i + 0x20)));
        y3 = do_one_fold128(y3, _mm_loadu_si128((const __m128i *)(data + i + 0x30)));
        y4 = do_one_fold128(y4, _mm_loadu_si128((const __m128i *)(data + i + 0x40)));
        y5 = do_one_fold128(y5, _mm_loadu_si128((const __m128i *)(data + i + 0x50)));
        y6 = do_one_fold128(y6, _mm_loadu_si128((const __m128i *)(data + i + 0x60)));
        y7 = do_one_fold128(y7, _mm_loadu_si128((const __m128i *)(data + i + 0x70)));
      }
      x0 = do_one_fold(y0, y4);
      x1 = do_one_fold(y1, y5);
      x2 = do_one_fold(y2, y6);
      x3 = do_one_fold(y3, y7);
    }
    for (; i + 64 <= len; i += 64) {
      x0 = do_one_fold(x0, _mm_loadu_si128((const __m128i *)(data + i)));
      x1 = do_one_fold(x1, _mm_loadu_si128((const __m128i *)(data + i + 0x10)));
      x2 = do_one_fold(x2, _mm_loadu_si128((const __m128i *)(data + i + 0x20)));
      x3 = do_one_fold(x3, _mm_loadu_si128((const __m128i *)(data + i + 0x30)));
    }
    return i;
#endif
  }
  uint32_t update_final(const unsigned char *__restrict data, size_t len) {
    if (len >= 64) {
      update(data, len);
      data += len & ~63;
      len &= 63;
    }

    if (len >= 48) {
      auto t3 = x3;
      x3 = do_one_fold(x2, _mm_loadu_si128((__m128i *)data + 2));
      x2 = do_one_fold(x1, _mm_loadu_si128((__m128i *)data + 1));
      x1 = do_one_fold(x0, _mm_loadu_si128((__m128i *)data));
      x0 = t3;
    } else if (len >= 32) {
      auto t2 = x2;
      auto t3 = x3;
      x3 = do_one_fold(x1, _mm_loadu_si128((__m128i *)data + 1));
      x2 = do_one_fold(x0, _mm_loadu_si128((__m128i *)data));
      x1 = t3;
      x0 = t2;
    } else if (len >= 16) {
      auto t3 = x3;
      x3 = do_one_fold(x0, _mm_loadu_si128((__m128i *)data));
      x0 = x1;
      x1 = x2;
      x2 = t3;
    }
    data += len & 48;
    len &= 15;

    if (len > 0) {
      auto xmm_shl = _mm_loadu_si128((__m128i *)(pshufb_shf_table + len));
      auto xmm_shr = _mm_xor_si128(xmm_shl, _mm_set1_epi8(-128));

      auto t0 = _mm_loadu_si128((__m128i *)data);
      auto t1 = _mm_shuffle_epi8(x0, xmm_shl);

      x0 = _mm_or_si128(_mm_shuffle_epi8(x0, xmm_shr),
                        _mm_shuffle_epi8(x1, xmm_shl));
      x1 = _mm_or_si128(_mm_shuffle_epi8(x1, xmm_shr),
                        _mm_shuffle_epi8(x2, xmm_shl));
      x2 = _mm_or_si128(_mm_shuffle_epi8(x2, xmm_shr),
                        _mm_shuffle_epi8(x3, xmm_shl));
      x3 = _mm_or_si128(_mm_shuffle_epi8(x3, xmm_shr),
                        _mm_shuffle_epi8(t0, xmm_shl));

      x3 = do_one_fold(t1, x3);
    }

    const auto k3k4 = _mm_set_epi32(1, 0x751997d0, 0, 0xccaa009e);

    x0 = double_xor(x1, _mm_clmulepi64_si128(x0, k3k4, 0x10),
                    _mm_clmulepi64_si128(x0, k3k4, 0x01));
    x0 = double_xor(x2, _mm_clmulepi64_si128(x0, k3k4, 0x10),
                    _mm_clmulepi64_si128(x0, k3k4, 0x01));
    x0 = double_xor(x3, _mm_clmulepi64_si128(x0, k3k4, 0x10),
                    _mm_clmulepi64_si128(x0, k3k4, 0x01));

    // 3-multiply 96-bit Barrett reduction (crc-turbo / crc32fast / libdeflate).
    x0 = _mm_xor_si128(_mm_clmulepi64_si128(x0, k3k4, 0x00),
                       _mm_srli_si128(x0, 8));
    const auto barrett = _mm_set_epi64x(
        static_cast<long long>(0x1db710641ULL),
        static_cast<long long>(0xb4e5b025f7011641ULL));
    x1 = _mm_clmulepi64_si128(x0, barrett, 0x00);
    x1 = _mm_clmulepi64_si128(x1, barrett, 0x10);
    return ~static_cast<uint32_t>(_mm_extract_epi32(_mm_xor_si128(x0, x1), 2));
  }
};
#else
// from https://joelfilho.com/blog/2020/compile_time_lookup_tables_in_cpp/
template <std::size_t Length, typename Generator, std::size_t... Indexes>
constexpr auto lut_impl(Generator &&f, std::index_sequence<Indexes...>) {
  using content_type = decltype(f(std::size_t{0}));
  return std::array<content_type, Length>{{f(Indexes)...}};
}
template <std::size_t Length, typename Generator>
constexpr auto lut(Generator &&f) {
  return lut_impl<Length>(std::forward<Generator>(f),
                          std::make_index_sequence<Length>{});
}

constexpr uint32_t crc32_slice8_gen(unsigned n) {
  uint32_t crc = n & 0xff;
  for (int i = n >> 8; i >= 0; i--) {
    for (int j = 0; j < 8; j++) {
      crc = (crc >> 1) ^
            ((crc & 1) * 0xEDB88320); // 0xEDB88320 = CRC32 polynomial
    }
  }
  return crc;
}
static constexpr auto kCrcSlice8LUT = lut<256 * 8>(crc32_slice8_gen);

class Crc32 {
  uint32_t state;

  // this is based off Fast CRC32 slice-by-8:
  // https://create.stephan-brumme.com/crc32/
  static inline uint32_t crc_process_iter(uint32_t crc, const void *current) {
    uint32_t one, two;
    memcpy(&one, current, sizeof(one));
    memcpy(&two, static_cast<const char *>(current) + sizeof(one), sizeof(two));
    one ^= crc;
    return kCrcSlice8LUT[(two >> 24) & 0xFF] ^
           kCrcSlice8LUT[0x100 + ((two >> 16) & 0xFF)] ^
           kCrcSlice8LUT[0x200 + ((two >> 8) & 0xFF)] ^
           kCrcSlice8LUT[0x300 + (two & 0xFF)] ^
           kCrcSlice8LUT[0x400 + ((one >> 24) & 0xFF)] ^
           kCrcSlice8LUT[0x500 + ((one >> 16) & 0xFF)] ^
           kCrcSlice8LUT[0x600 + ((one >> 8) & 0xFF)] ^
           kCrcSlice8LUT[0x700 + (one & 0xFF)];
  }

public:
  Crc32() : state(0xffffffff) {}
  size_t update(const unsigned char *__restrict data, size_t len) {
    auto amount = len & ~7;
    for (size_t i = 0; i < amount; i += 8) {
      state = crc_process_iter(state, data + i);
    }
    return amount;
  }
  uint32_t update_final(const unsigned char *__restrict data, size_t len) {
    auto i = update(data, len);
    for (; i < len; i++) {
      state = (state >> 8) ^ kCrcSlice8LUT[(state & 0xFF) ^ data[i]];
    }
    return ~state;
  }
};

#endif

constexpr unsigned kAdler32Mod = 65521;

static void UpdateAdler32(uint32_t &s1, uint32_t &s2, uint8_t byte) {
  s1 += byte;
  s2 += s1;
  s1 %= kAdler32Mod;
  s2 %= kAdler32Mod;
}

static uint32_t hadd(Vec v) {
#if FPNGE_AVX512
  auto sum256 = _mm256_add_epi32(_mm512_castsi512_si256(v),
                                 _mm512_extracti64x4_epi64(v, 1));
  auto sum = _mm_add_epi32(_mm256_castsi256_si128(sum256),
                           _mm256_extracti128_si256(sum256, 1));
#elif FPNGE_AVX2
  auto sum =
      _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
#else
  auto sum = v;
#endif
  sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
  sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 4));
  return _mm_cvtsi128_si32(sum);
}

// Partial horizontal sum for psadbw+paddd accumulators where odd 32-bit lanes
// are guaranteed zero (libdeflate reduce_to_32bits / zlib-ng partial_hsum256).
static FORCE_INLINE uint32_t hadd_s1(Vec v) {
#if FPNGE_AVX512
  __m256i sum256 = _mm256_add_epi32(_mm512_castsi512_si256(v),
                                    _mm512_extracti64x4_epi64(v, 1));
  __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(sum256),
                              _mm256_extracti128_si256(sum256, 1));
#elif FPNGE_AVX2
  __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(v),
                              _mm256_extracti128_si256(v, 1));
#else
  __m128i sum = v;
#endif
  sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, 0x02));
  return static_cast<uint32_t>(_mm_cvtsi128_si32(sum));
}

template <size_t predictor>
static FORCE_INLINE Vec PredictVec(const unsigned char *current_buf,
                                   const unsigned char *top_buf,
                                   const unsigned char *left_buf,
                                   const unsigned char *topleft_buf,
                                   size_t offset) {
  using S = DefaultSimd;
  auto data = S::loadu(current_buf + offset);
  if (predictor == 0) {
    return data;
  } else if (predictor == 1) {
    auto pred = S::loadu(left_buf + offset);
    return S::sub_epi8(data, pred);
  } else if (predictor == 2) {
    auto pred = S::loadu(top_buf + offset);
    return S::sub_epi8(data, pred);
  } else if (predictor == 3) {
    auto left = S::loadu(left_buf + offset);
    auto top = S::loadu(top_buf + offset);
    auto pred = S::sub_epi8(S::add_epi8(top, left), S::avg_epu8(top, left));
    return S::sub_epi8(data, pred);
  } else {
    auto left = S::loadu(left_buf + offset);
    auto top = S::loadu(top_buf + offset);
    auto c = S::loadu(topleft_buf + offset);

    auto a = S::min_epu8(left, top);
    auto b = S::max_epu8(left, top);

    auto pa = S::subs_epu8(b, c);
    auto pb = S::subs_epu8(c, a);

#if FPNGE_AVX512
    auto d_ba = S::subs_epu8(pb, pa);
    auto d_ab = S::subs_epu8(pa, pb);
    auto use_a = _mm512_cmple_epu8_mask(pa, d_ba);
    auto use_b = _mm512_cmple_epu8_mask(pb, d_ab);
    auto pred = S::mask_mov_epi8(S::mask_mov_epi8(c, use_b, b), use_a, a);
#else
    auto min_pab = S::min_epu8(pa, pb);
    auto pc = S::sub_epi8(S::max_epu8(pa, pb), min_pab);

    auto min_pabc = S::min_epu8(min_pab, pc);
    auto use_a = S::cmpeq_epi8(min_pabc, pa);
    auto use_b = S::cmpeq_epi8(min_pabc, pb);

    auto pred = S::blendv_epi8(S::blendv_epi8(c, b, use_b), a, use_a);
#endif
    return S::sub_epi8(data, pred);
  }
}

static FORCE_INLINE Vec ShiftLeftBytes(Vec v, size_t bpp) {
  using S = DefaultSimd;
  alignas(kSimdWidth) unsigned char tmp[kSimdWidth * 2];
  S::store(tmp, S::setzero());
  S::store(tmp + kSimdWidth, v);
  return S::loadu(tmp + kSimdWidth - bpp);
}

template <size_t predictor>
static FORCE_INLINE Vec PredictVecRaw(const unsigned char *cur,
                                      const unsigned char *top_row,
                                      size_t bpp) {
  using S = DefaultSimd;
  auto data = S::loadu(cur);
  if (predictor == 0) {
    return data;
  } else if (predictor == 1) {
    return S::sub_epi8(data, ShiftLeftBytes(data, bpp));
  } else if (predictor == 2) {
    return S::sub_epi8(data, S::loadu(top_row));
  } else if (predictor == 3) {
    auto top = S::loadu(top_row);
    auto left = ShiftLeftBytes(data, bpp);
    auto pred = S::sub_epi8(S::add_epi8(top, left), S::avg_epu8(top, left));
    return S::sub_epi8(data, pred);
  } else {
    auto top = S::loadu(top_row);
    auto left = ShiftLeftBytes(data, bpp);
    auto c = ShiftLeftBytes(top, bpp);

    auto a = S::min_epu8(left, top);
    auto b = S::max_epu8(left, top);

    auto pa = S::subs_epu8(b, c);
    auto pb = S::subs_epu8(c, a);

#if FPNGE_AVX512
    auto d_ba = S::subs_epu8(pb, pa);
    auto d_ab = S::subs_epu8(pa, pb);
    auto use_a = _mm512_cmple_epu8_mask(pa, d_ba);
    auto use_b = _mm512_cmple_epu8_mask(pb, d_ab);
    auto pred = S::mask_mov_epi8(S::mask_mov_epi8(c, use_b, b), use_a, a);
#else
    auto min_pab = S::min_epu8(pa, pb);
    auto pc = S::sub_epi8(S::max_epu8(pa, pb), min_pab);

    auto min_pabc = S::min_epu8(min_pab, pc);
    auto use_a = S::cmpeq_epi8(min_pabc, pa);
    auto use_b = S::cmpeq_epi8(min_pabc, pb);

    auto pred = S::blendv_epi8(S::blendv_epi8(c, b, use_b), a, use_a);
#endif
    return S::sub_epi8(data, pred);
  }
}

alignas(kSimdWidth) constexpr int32_t _kMaskVec[] = {0,  0,  0,  0,
#if FPNGE_AVX2
                                                     0,  0,  0,  0,
#endif
#if FPNGE_AVX512
                                                     0,  0,  0,  0,
                                                     0,  0,  0,  0,
                                                     -1, -1, -1, -1,
                                                     -1, -1, -1, -1,
#endif
#if FPNGE_AVX2
                                                     -1, -1, -1, -1,
#endif
                                                     -1, -1, -1, -1};
static const uint8_t *kMaskVec =
    reinterpret_cast<const uint8_t *>(_kMaskVec) + kSimdWidth;

template <size_t predictor, typename CB_FULL, typename CB_PARTIAL,
          typename CB_ADL, typename CB_ADL_ZERO, typename CB_RLE,
          typename CB_MIXED>
static FORCE_INLINE void
ProcessRow(size_t bytes_per_line, const unsigned char *current_row_buf,
           const unsigned char *top_buf, const unsigned char *left_buf,
           const unsigned char *topleft_buf, CB_FULL &&cb_full,
           CB_PARTIAL &&cb_partial, CB_ADL &&cb_adl, CB_ADL_ZERO &&cb_adl_zero,
           CB_RLE &&cb_rle, CB_MIXED &&cb_mixed, size_t raw_bpp) {
  using S = DefaultSimd;
  using LaneMask = typename S::LaneMask;
  constexpr LaneMask kLaneLo = S::kLaneLo;
  constexpr LaneMask kLaneHi = kLaneLo << 15;
  size_t run = 0;
  size_t i = 0;
  auto handle_full = [&](Vec pdata, size_t off) FORCE_INLINE_LAMBDA {
    LaneMask nz = S::nonzero_mask(pdata);
    if (nz == 0) {
      run += S::kWidth;
      cb_adl_zero();
      return;
    } else if ((((nz - kLaneLo) & ~nz) & kLaneHi) == 0) {
      if (run != 0) {
        cb_rle(run);
        run = 0;
      }
      cb_full(pdata);
    } else {
      cb_mixed(pdata, nz, run);
    }
    cb_adl(pdata, S::kWidth, off);
  };
  if (raw_bpp != 0 && S::kWidth <= bytes_per_line) {
    handle_full(PredictVecRaw<predictor>(current_row_buf, top_buf, raw_bpp), 0);
    i = S::kWidth;
  }
  for (; i + S::kWidth <= bytes_per_line; i += S::kWidth) {
    handle_full(PredictVec<predictor>(current_row_buf, top_buf, left_buf,
                                      topleft_buf, i),
                i);
  }
  size_t bytes_remaining = bytes_per_line - i;
  if (bytes_remaining) {
    auto pdata = PredictVec<predictor>(current_row_buf, top_buf, left_buf,
                                       topleft_buf, i);
    LaneMask nz = S::nonzero_mask(pdata);
    for (size_t off = 0; off < bytes_remaining; off += 16) {
      size_t len = std::min<size_t>(16, bytes_remaining - off);
      uint32_t mask = (1u << len) - 1;
      if ((static_cast<uint32_t>(nz >> off) & mask) == 0 && run + len >= 16) {
        run += len;
      } else {
        if (run != 0) {
          cb_rle(run);
          run = 0;
        }
        cb_partial(S::zext128(S::extract128(pdata, off / 16)), len);
      }
    }
    cb_adl(pdata, bytes_remaining, i);
  }
  if (run != 0) {
    cb_rle(run);
  }
}

template <size_t predictor, typename CB_FULL, typename CB_PARTIAL,
          typename CB_ADL, typename CB_ADL_ZERO, typename CB_RLE>
static FORCE_INLINE void
ProcessRow(size_t bytes_per_line, const unsigned char *current_row_buf,
           const unsigned char *top_buf, const unsigned char *left_buf,
           const unsigned char *topleft_buf, CB_FULL &&cb_full,
           CB_PARTIAL &&cb_partial, CB_ADL &&cb_adl, CB_ADL_ZERO &&cb_adl_zero,
           CB_RLE &&cb_rle, size_t raw_bpp = 0) {
  using S = DefaultSimd;
  ProcessRow<predictor>(
      bytes_per_line, current_row_buf, top_buf, left_buf, topleft_buf,
      cb_full, cb_partial, cb_adl, cb_adl_zero, cb_rle,
      [&](const Vec pdata, typename S::LaneMask nz,
          size_t &run) FORCE_INLINE_LAMBDA {
#if FPNGE_AVX512
        for (size_t lane = 0; lane < 4; ++lane) {
          if (uint16_t(nz >> (lane * 16)) == 0) {
            run += 16;
          } else {
            if (run != 0) {
              cb_rle(run);
              run = 0;
            }
            cb_partial(S::zext128(S::extract128(pdata, lane)), 16);
          }
        }
#elif FPNGE_AVX2
        if ((nz & 0xFFFFu) == 0) {
          cb_rle(run + 16);
          run = 0;
          cb_partial(S::zext128(_mm256_extracti128_si256(pdata, 1)), 16);
        } else {
          if (run != 0) {
            cb_rle(run);
          }
          cb_partial(pdata, 16);
          run = 16;
        }
#else
        (void)pdata;
        (void)nz;
        (void)run;
#endif
      },
      raw_bpp);
}

template <typename CB_FULL, typename CB_PARTIAL, typename CB_ADL,
          typename CB_ADL_ZERO, typename CB_RLE>
static void
ProcessRow(uint8_t predictor, size_t bytes_per_line,
           const unsigned char *current_row_buf, const unsigned char *top_buf,
           const unsigned char *left_buf, const unsigned char *topleft_buf,
           CB_FULL &&cb_full, CB_PARTIAL &&cb_partial, CB_ADL &&cb_adl,
           CB_ADL_ZERO &&cb_adl_zero, CB_RLE &&cb_rle, size_t raw_bpp = 0) {
  if (predictor == 1) {
    ProcessRow<1>(bytes_per_line, current_row_buf, top_buf, left_buf,
                  topleft_buf, cb_full, cb_partial, cb_adl, cb_adl_zero, cb_rle,
                  raw_bpp);
  } else if (predictor == 2) {
    ProcessRow<2>(bytes_per_line, current_row_buf, top_buf, left_buf,
                  topleft_buf, cb_full, cb_partial, cb_adl, cb_adl_zero, cb_rle,
                  raw_bpp);
  } else if (predictor == 3) {
    ProcessRow<3>(bytes_per_line, current_row_buf, top_buf, left_buf,
                  topleft_buf, cb_full, cb_partial, cb_adl, cb_adl_zero, cb_rle,
                  raw_bpp);
  } else if (predictor == 4) {
    ProcessRow<4>(bytes_per_line, current_row_buf, top_buf, left_buf,
                  topleft_buf, cb_full, cb_partial, cb_adl, cb_adl_zero, cb_rle,
                  raw_bpp);
  } else {
    assert(predictor == 0);
    ProcessRow<0>(bytes_per_line, current_row_buf, top_buf, left_buf,
                  topleft_buf, cb_full, cb_partial, cb_adl, cb_adl_zero, cb_rle,
                  raw_bpp);
  }
}

template <typename CB>
static FORCE_INLINE void ForAllRLESymbols(size_t length, CB &&cb) {
  assert(length >= 4);
  length -= 1;

  if (length < 258) {
    // fast path if long sequences are rare in the image
    cb(length, 1);
  } else {
    auto runs = length / 258;
    auto remain = length % 258;
    if (remain == 1 || remain == 2) {
      remain += 258 - 3;
      runs--;
      cb(3, 1);
    }
    if (runs) {
      cb(258, runs);
    }
    if (remain) {
      cb(remain, 1);
    }
  }
}

// Fused 4-predictor evaluation is handled inside SelectPredictor below.

template <size_t W = kSimdWidth>
static FORCE_INLINE void
PackBitsLong(typename Simd<W>::Vec nbits, typename Simd<W>::Vec bits_lo,
             typename Simd<W>::Vec bits_hi, uint32_t *nbits_a,
             uint64_t *bits_a) {
  using S = Simd<W>;
  auto nbits0 = S::unpacklo_epi8(nbits, S::setzero());
  auto nbits1 = S::unpackhi_epi8(nbits, S::setzero());
  typename S::Vec bits0 = S::unpacklo_epi8(bits_lo, bits_hi);
  typename S::Vec bits1 = S::unpackhi_epi8(bits_lo, bits_hi);

  // 16 -> 32
  auto nbits0_32_lo = S::bit_and(nbits0, S::set1_epi32(0xFFFF));
  auto nbits1_32_lo = S::bit_and(nbits1, S::set1_epi32(0xFFFF));

  auto bits0_32_lo = S::bit_and(bits0, S::set1_epi32(0xFFFF));
  auto bits1_32_lo = S::bit_and(bits1, S::set1_epi32(0xFFFF));
#if FPNGE_AVX2
  auto bits0_32_hi =
      S::sllv_epi32(S::template srli_epi32<16>(bits0), nbits0_32_lo);
  auto bits1_32_hi =
      S::sllv_epi32(S::template srli_epi32<16>(bits1), nbits1_32_lo);
#else
  // emulate variable shift by abusing float exponents
  // this works because Huffman symbols are not allowed to exceed 15 bits, so
  // will fit within a float's mantissa and (number << 15) won't overflow when
  // converted back to a signed int
  auto bits0_32_hi =
      _mm_castps_si128(_mm_cvtepi32_ps(_mm_srli_epi32(bits0, 16)));
  auto bits1_32_hi =
      _mm_castps_si128(_mm_cvtepi32_ps(_mm_srli_epi32(bits1, 16)));

  // add shift amount to the exponent
  bits0_32_hi = _mm_add_epi32(bits0_32_hi, _mm_slli_epi32(nbits0_32_lo, 23));
  bits1_32_hi = _mm_add_epi32(bits1_32_hi, _mm_slli_epi32(nbits1_32_lo, 23));

  bits0_32_hi = _mm_cvtps_epi32(_mm_castsi128_ps(bits0_32_hi));
  bits1_32_hi = _mm_cvtps_epi32(_mm_castsi128_ps(bits1_32_hi));
#endif

  nbits0 = S::madd_epi16(nbits0, S::set1_epi16(1));
  nbits1 = S::madd_epi16(nbits1, S::set1_epi16(1));
  auto bits0_32 = S::bit_or(bits0_32_lo, bits0_32_hi);
  auto bits1_32 = S::bit_or(bits1_32_lo, bits1_32_hi);

  // 32 -> 64
#if FPNGE_AVX2
  auto nbits_inv0_64_lo = S::subs_epu8(S::set1_epi64(32), nbits0);
  auto nbits_inv1_64_lo = S::subs_epu8(S::set1_epi64(32), nbits1);
  bits0 = S::sllv_epi32(bits0_32, nbits_inv0_64_lo);
  bits1 = S::sllv_epi32(bits1_32, nbits_inv1_64_lo);
  bits0 = S::srlv_epi64(bits0, nbits_inv0_64_lo);
  bits1 = S::srlv_epi64(bits1, nbits_inv1_64_lo);
#else
  auto nbits0_64_lo = _mm_and_si128(nbits0, _mm_set1_epi64x(0xFFFFFFFF));
  auto nbits1_64_lo = _mm_and_si128(nbits1, _mm_set1_epi64x(0xFFFFFFFF));
  // just do two shifts for SSE variant
  auto bits0_64_lo = _mm_and_si128(bits0_32, _mm_set1_epi64x(0xFFFFFFFF));
  auto bits1_64_lo = _mm_and_si128(bits1_32, _mm_set1_epi64x(0xFFFFFFFF));
  auto bits0_64_hi = _mm_srli_epi64(bits0_32, 32);
  auto bits1_64_hi = _mm_srli_epi64(bits1_32, 32);

  bits0_64_hi = _mm_blend_epi16(
      _mm_sll_epi64(bits0_64_hi, nbits0_64_lo),
      _mm_sll_epi64(bits0_64_hi,
                    _mm_unpackhi_epi64(nbits0_64_lo, nbits0_64_lo)),
      0xf0);
  bits1_64_hi = _mm_blend_epi16(
      _mm_sll_epi64(bits1_64_hi, nbits1_64_lo),
      _mm_sll_epi64(bits1_64_hi,
                    _mm_unpackhi_epi64(nbits1_64_lo, nbits1_64_lo)),
      0xf0);

  bits0 = _mm_or_si128(bits0_64_lo, bits0_64_hi);
  bits1 = _mm_or_si128(bits1_64_lo, bits1_64_hi);
#endif

  auto bit_count = S::maddubs_epi16(nbits, S::set1_epi8(1));
  auto nbits01 = S::madd_epi16(bit_count, S::set1_epi16(1));

  // nbits_a <= 48 as we have at most 12 bits per symbol, so the call to the
  // writer is safe.
  S::store(nbits_a, nbits01);
  S::store(bits_a, bits0);
  S::store(reinterpret_cast<typename S::Vec *>(bits_a) + 1, bits1);
}

template <size_t W = kSimdWidth>
static FORCE_INLINE void
WriteBitsLong(typename Simd<W>::Vec nbits, typename Simd<W>::Vec bits_lo,
              typename Simd<W>::Vec bits_hi, size_t bytes_in_vec,
              BitWriter &writer) {
  alignas(W) uint32_t nbits_a[W / 4];
  alignas(W) uint64_t bits_a[W / 4];
  PackBitsLong<W>(nbits, bits_lo, bits_hi, nbits_a, bits_a);

  static constexpr uint8_t kPerm16[] = {0, 1, 2, 3};
  static constexpr uint8_t kPerm32[] = {0, 1, 4, 5, 2, 3, 6, 7};
  static constexpr uint8_t kPerm64[] = {0, 1, 8,  9,  2, 3, 10, 11,
                                        4, 5, 12, 13, 6, 7, 14, 15};
  const uint8_t *perm = W == 64 ? kPerm64 : (W == 32 ? kPerm32 : kPerm16);

  const size_t nchunks = (bytes_in_vec + 3) >> 2;
  for (size_t ii = 0; ii < nchunks; ii++) {
    writer.Write(nbits_a[ii], bits_a[perm[ii]]);
  }
}

// as above, but where nbits <= 8, so we can ignore bits_hi
template <size_t W = kSimdWidth>
static FORCE_INLINE void PackBitsShort(typename Simd<W>::Vec nbits,
                                       typename Simd<W>::Vec bits,
                                       uint64_t *nbits_a, uint64_t *bits_a) {
  using S = Simd<W>;
  auto bit_count = S::sad_epu8(nbits, S::setzero());
  S::store(nbits_a, bit_count);

  // 8 -> 16
  auto prod = S::template slli_epi16<8>(S::shuffle_epi8(
      S::bcast128(_mm_set_epi32(
          //  since we can't handle 8 bits, we'll under-shift
          //  it and do an extra shift later on
          -1, 0xffffff80, 0x40201008, 0x040201ff)),
      nbits));
  auto bits_hi =
      S::mulhi_epu16(S::bit_andnot(S::set1_epi16(0xff), bits), prod);
  bits_hi = S::add_epi16(bits_hi, bits_hi); // fix under-shifting
  bits = S::bit_or(S::bit_and(bits, S::set1_epi16(0xff)), bits_hi);
  nbits = S::maddubs_epi16(nbits, S::set1_epi8(1));

  // 16 -> 32
  auto nbits_32_lo = S::bit_and(nbits, S::set1_epi32(0xFFFF));
  auto bits_32_lo = S::bit_and(bits, S::set1_epi32(0xFFFF));
  auto bits_32_hi = S::template srli_epi32<16>(bits);
#if FPNGE_AVX2
  bits_32_hi = S::sllv_epi32(bits_32_hi, nbits_32_lo);
#else
  // need to avoid overflow when converting float -> int, because it converts to
  // a signed int; do this by offsetting the shift by 1
  nbits_32_lo = _mm_add_epi16(nbits_32_lo, _mm_set1_epi32(0xFFFF));
  bits_32_hi = _mm_castps_si128(_mm_cvtepi32_ps(bits_32_hi));
  bits_32_hi = _mm_add_epi32(bits_32_hi, _mm_slli_epi32(nbits_32_lo, 23));
  bits_32_hi = _mm_cvtps_epi32(_mm_castsi128_ps(bits_32_hi));
  bits_32_hi = _mm_add_epi32(bits_32_hi, bits_32_hi); // fix under-shifting
#endif
  nbits = S::madd_epi16(nbits, S::set1_epi16(1));
  bits = S::bit_or(bits_32_lo, bits_32_hi);

  // 32 -> 64
#if FPNGE_AVX2
  auto nbits_inv_64_lo = S::subs_epu8(S::set1_epi64(32), nbits);
  bits = S::sllv_epi32(bits, nbits_inv_64_lo);
  bits = S::srlv_epi64(bits, nbits_inv_64_lo);
#else
  auto nbits_64_lo = _mm_and_si128(nbits, _mm_set1_epi64x(0xFFFFFFFF));
  auto bits_64_lo = _mm_and_si128(bits, _mm_set1_epi64x(0xFFFFFFFF));
  auto bits_64_hi = _mm_srli_epi64(bits, 32);
  bits_64_hi = _mm_blend_epi16(
      _mm_sll_epi64(bits_64_hi, nbits_64_lo),
      _mm_sll_epi64(bits_64_hi, _mm_unpackhi_epi64(nbits_64_lo, nbits_64_lo)),
      0xf0);
  bits = _mm_or_si128(bits_64_lo, bits_64_hi);
#endif

  S::store(bits_a, bits);
}

static FORCE_INLINE void EmitShortChunk(uint32_t count, uint64_t bits64,
                                        BitWriter &writer) {
  if (count + writer.bits_in_buffer > 63) {
    // hope this case rarely occurs
    writer.Write(16, bits64 & 0xffff);
    bits64 >>= 16;
    count -= 16;
  }
  writer.Write(count, bits64);
}

template <size_t W = kSimdWidth>
static FORCE_INLINE void WriteBitsShort(typename Simd<W>::Vec nbits,
                                        typename Simd<W>::Vec bits,
                                        size_t bytes_in_vec,
                                        BitWriter &writer) {
  alignas(W) uint64_t nbits_a[W / 8];
  alignas(W) uint64_t bits_a[W / 8];
  PackBitsShort<W>(nbits, bits, nbits_a, bits_a);

  const size_t nchunks = (bytes_in_vec + 7) >> 3;
  for (size_t ii = 0; ii < nchunks; ii++) {
    EmitShortChunk(static_cast<uint32_t>(nbits_a[ii]), bits_a[ii], writer);
  }
}

static FORCE_INLINE void AddApproxCost(Vec &total, Vec pdata, Vec bit_costs,
                                       Vec maskv) {
  using S = DefaultSimd;
  auto approx_sym = S::min_epu8(S::abs_epi8(pdata), S::set1_epi8(15));
  auto cost = S::shuffle_epi8(bit_costs, approx_sym);
  auto cost_mask = S::bit_and(maskv, cost);
  total = S::add_epi64(total, S::sad_epu8(cost, cost_mask));
}

static uint8_t
SelectPredictor(size_t bytes_per_line,
                const unsigned char *__restrict current_row_buf,
                const unsigned char *__restrict top_buf,
                const unsigned char *__restrict left_buf,
                const unsigned char *__restrict topleft_buf,
                unsigned char *__restrict paeth_data, const HuffmanTable &table,
                const struct FPNGEOptions *options, size_t raw_bpp = 0) {
  using S = DefaultSimd;
  if (options->predictor <= 4) {
    return options->predictor;
  }
  const auto vzero = S::setzero();
  if (options->predictor == FPNGE_PREDICTOR_APPROX) {
    const auto bit_costs =
        S::bcast128(_mm_load_si128((const __m128i *)(table.approx_nbits)));
    const auto v15 = S::set1_epi8(15);
    size_t i = 0;
    auto cost1 = vzero;
    auto cost2 = vzero;
    auto cost3 = vzero;
    auto cost4 = vzero;
    Vec pdata;

    if (raw_bpp != 0 && S::kWidth <= bytes_per_line) {
      pdata = PredictVecRaw<1>(current_row_buf, top_buf, raw_bpp);
      cost1 = S::sad_epu8(
          S::shuffle_epi8(bit_costs, S::min_epu8(S::abs_epi8(pdata), v15)),
          vzero);
      pdata = PredictVecRaw<2>(current_row_buf, top_buf, raw_bpp);
      cost2 = S::sad_epu8(
          S::shuffle_epi8(bit_costs, S::min_epu8(S::abs_epi8(pdata), v15)),
          vzero);
      pdata = PredictVecRaw<3>(current_row_buf, top_buf, raw_bpp);
      cost3 = S::sad_epu8(
          S::shuffle_epi8(bit_costs, S::min_epu8(S::abs_epi8(pdata), v15)),
          vzero);
      pdata = PredictVecRaw<4>(current_row_buf, top_buf, raw_bpp);
      cost4 = S::sad_epu8(
          S::shuffle_epi8(bit_costs, S::min_epu8(S::abs_epi8(pdata), v15)),
          vzero);
      S::store(paeth_data, pdata);
      i = S::kWidth;
    }

    // Batch 16 vectors in uint8_t accumulators (16 * 12 = 192 <= 255) to cut
    // sad_epu8 calls by 16x while hoisting shared row loads across predictors.
    const size_t full_end = bytes_per_line & ~(S::kWidth - 1);
    while (i < full_end) {
      auto acc1 = vzero, acc2 = vzero, acc3 = vzero, acc4 = vzero;
      size_t blk_end = std::min(full_end, i + 16 * S::kWidth);
      for (; i < blk_end; i += S::kWidth) {
        auto cur = S::loadu(current_row_buf + i);
        auto top = S::loadu(top_buf + i);
        auto left = S::loadu(left_buf + i);
        auto tl = S::loadu(topleft_buf + i);

        pdata = S::sub_epi8(cur, left);
        acc1 = S::add_epi8(
            acc1,
            S::shuffle_epi8(bit_costs, S::min_epu8(S::abs_epi8(pdata), v15)));

        pdata = S::sub_epi8(cur, top);
        acc2 = S::add_epi8(
            acc2,
            S::shuffle_epi8(bit_costs, S::min_epu8(S::abs_epi8(pdata), v15)));

        auto avg_pred =
            S::sub_epi8(S::add_epi8(top, left), S::avg_epu8(top, left));
        pdata = S::sub_epi8(cur, avg_pred);
        acc3 = S::add_epi8(
            acc3,
            S::shuffle_epi8(bit_costs, S::min_epu8(S::abs_epi8(pdata), v15)));

        auto mn = S::min_epu8(left, top);
        auto mx = S::max_epu8(left, top);
        auto pa = S::subs_epu8(mx, tl);
        auto pb = S::subs_epu8(tl, mn);
#if FPNGE_AVX512
        auto d_ba = S::subs_epu8(pb, pa);
        auto d_ab = S::subs_epu8(pa, pb);
        auto use_a = _mm512_cmple_epu8_mask(pa, d_ba);
        auto use_b = _mm512_cmple_epu8_mask(pb, d_ab);
        pdata = S::sub_epi8(
            cur, S::mask_mov_epi8(S::mask_mov_epi8(tl, use_b, mx), use_a, mn));
#else
        auto min_pab = S::min_epu8(pa, pb);
        auto pc = S::sub_epi8(S::max_epu8(pa, pb), min_pab);
        auto min_pabc = S::min_epu8(min_pab, pc);
        auto use_a = S::cmpeq_epi8(min_pabc, pa);
        auto use_b = S::cmpeq_epi8(min_pabc, pb);
        pdata = S::sub_epi8(
            cur, S::blendv_epi8(S::blendv_epi8(tl, mx, use_b), mn, use_a));
#endif
        acc4 = S::add_epi8(
            acc4,
            S::shuffle_epi8(bit_costs, S::min_epu8(S::abs_epi8(pdata), v15)));
        S::store(paeth_data + i, pdata);
      }
      cost1 = S::add_epi64(cost1, S::sad_epu8(acc1, vzero));
      cost2 = S::add_epi64(cost2, S::sad_epu8(acc2, vzero));
      cost3 = S::add_epi64(cost3, S::sad_epu8(acc3, vzero));
      cost4 = S::add_epi64(cost4, S::sad_epu8(acc4, vzero));
    }

    size_t bytes_remaining = bytes_per_line ^ i;
    if (bytes_remaining) {
      auto maskv = S::loadu(kMaskVec - bytes_remaining);

      pdata =
          PredictVec<1>(current_row_buf, top_buf, left_buf, topleft_buf, i);
      AddApproxCost(cost1, pdata, bit_costs, maskv);

      pdata =
          PredictVec<2>(current_row_buf, top_buf, left_buf, topleft_buf, i);
      AddApproxCost(cost2, pdata, bit_costs, maskv);

      pdata =
          PredictVec<3>(current_row_buf, top_buf, left_buf, topleft_buf, i);
      AddApproxCost(cost3, pdata, bit_costs, maskv);

      pdata =
          PredictVec<4>(current_row_buf, top_buf, left_buf, topleft_buf, i);
      AddApproxCost(cost4, pdata, bit_costs, maskv);
      S::store(paeth_data + i, pdata);
    }

    uint8_t predictor = 1;
    size_t best_cost = hadd(cost1);
    auto test_cost = [&](Vec costv, uint8_t pred) {
      size_t cost = hadd(costv);
      if (cost < best_cost) {
        best_cost = cost;
        predictor = pred;
      }
    };
    test_cost(cost2, 2);
    test_cost(cost3, 3);
    test_cost(cost4, 4);
    return predictor;
  }

  // Fused single-pass 4-predictor exact evaluation using saved-bits LUTs,
  // 16-byte aligned RLE (identical to ProcessRow), and 16-vector uint8_t
  // batching (max saved <= 11 -> 16 * 11 = 176 <= 255).
  assert(options->predictor == FPNGE_PREDICTOR_BEST);
#if FPNGE_AVX512VBMI
  const __m512i short_saved_v = S::load(table.short_saved_lut);
  const auto v_16 = S::set1_epi8(16);
  const auto v_32 = S::set1_epi8(32);
#else
  const auto first16_saved_v =
      S::bcast128(_mm_load_si128((const __m128i *)table.first16_saved_nbits));
  const auto last16_saved_rev_v = S::bcast128(
      _mm_load_si128((const __m128i *)table.last16_saved_nbits_rev));
  const auto v_70 = S::set1_epi8(0x70);
  const auto v_ff = S::set1_epi8(-1);
#endif
  using LaneMask = typename S::LaneMask;
  constexpr LaneMask kLaneLo = S::kLaneLo;
  constexpr LaneMask kLaneHi = kLaneLo << 15;

  size_t run1 = 0, run2 = 0, run3 = 0, run4 = 0;
  size_t rle1 = 0, rle2 = 0, rle3 = 0, rle4 = 0;
  size_t nrle1 = 0, nrle2 = 0, nrle3 = 0, nrle4 = 0;
  Vec s1 = vzero, s2 = vzero, s3 = vzero, s4 = vzero;

  auto flush_rle = [&](size_t run, size_t &cost_rle) FORCE_INLINE_LAMBDA {
    cost_rle += table.first16_nbits[0];
    ForAllRLESymbols(run, [&](size_t len, size_t count) {
      cost_rle += (table.dist_nbits + table.lz77_length_nbits[len]) * count;
    });
  };

  auto add_saved_full = [&](Vec bytes, Vec &acc,
                            size_t &nrle) FORCE_INLINE_LAMBDA {
#if FPNGE_AVX512VBMI
    auto shifted = S::add_epi8(bytes, v_16);
    __mmask64 is_short = _mm512_cmplt_epu8_mask(shifted, v_32);
    auto saved =
        _mm512_maskz_permutexvar_epi8(is_short, shifted, short_saved_v);
#else
    auto idx_lo = S::adds_epu8(bytes, v_70);
    auto idx_hi = S::adds_epu8(S::bit_xor(bytes, v_ff), v_70);
    auto saved = S::bit_or(S::shuffle_epi8(first16_saved_v, idx_lo),
                           S::shuffle_epi8(last16_saved_rev_v, idx_hi));
#endif
    acc = S::add_epi8(acc, saved);
    nrle += S::kWidth;
  };

  auto add_saved_masked = [&](Vec bytes, size_t len, Vec &acc,
                              size_t &nrle) FORCE_INLINE_LAMBDA {
#if FPNGE_AVX512VBMI
    auto shifted = S::add_epi8(bytes, v_16);
    __mmask64 is_short =
        _mm512_cmplt_epu8_mask(shifted, v_32) & S::active_mask(len);
    auto saved =
        _mm512_maskz_permutexvar_epi8(is_short, shifted, short_saved_v);
#elif FPNGE_AVX512
    auto idx_lo = S::adds_epu8(bytes, v_70);
    auto idx_hi = S::adds_epu8(S::bit_xor(bytes, v_ff), v_70);
    typename S::Mask active = S::active_mask(len);
    auto saved =
        S::bit_or(S::maskz_shuffle_epi8(active, first16_saved_v, idx_lo),
                  S::maskz_shuffle_epi8(active, last16_saved_rev_v, idx_hi));
#else
    auto idx_lo = S::adds_epu8(bytes, v_70);
    auto idx_hi = S::adds_epu8(S::bit_xor(bytes, v_ff), v_70);
    auto maskv = S::loadu(kMaskVec - len);
    idx_lo = S::bit_or(idx_lo, maskv);
    idx_hi = S::bit_or(idx_hi, maskv);
    auto saved = S::bit_or(S::shuffle_epi8(first16_saved_v, idx_lo),
                           S::shuffle_epi8(last16_saved_rev_v, idx_hi));
#endif
    acc = S::add_epi8(acc, saved);
    nrle += len;
  };

  auto eval_full_vec = [&](Vec bytes, Vec &acc, size_t &run, size_t &cost_rle,
                           size_t &nrle) FORCE_INLINE_LAMBDA {
    LaneMask nz = S::nonzero_mask(bytes);
    if (nz == 0) {
      run += S::kWidth;
      return;
    } else if ((((nz - kLaneLo) & ~nz) & kLaneHi) != 0) {
#if FPNGE_AVX512
      typename S::Mask active = 0;
      for (size_t lane = 0; lane < 4; ++lane) {
        if (uint16_t(nz >> (lane * 16)) == 0) {
          run += 16;
        } else {
          if (run != 0) {
            flush_rle(run, cost_rle);
            run = 0;
          }
          active |= (typename S::Mask(0xFFFFu) << (lane * 16));
          nrle += 16;
        }
      }
#if FPNGE_AVX512VBMI
      auto shifted = S::add_epi8(bytes, v_16);
      __mmask64 is_short = _mm512_cmplt_epu8_mask(shifted, v_32) & active;
      auto saved =
          _mm512_maskz_permutexvar_epi8(is_short, shifted, short_saved_v);
#else
      auto idx_lo = S::adds_epu8(bytes, v_70);
      auto idx_hi = S::adds_epu8(S::bit_xor(bytes, v_ff), v_70);
      auto saved =
          S::bit_or(S::maskz_shuffle_epi8(active, first16_saved_v, idx_lo),
                    S::maskz_shuffle_epi8(active, last16_saved_rev_v, idx_hi));
#endif
      acc = S::add_epi8(acc, saved);
#elif FPNGE_AVX2
      if ((nz & 0xFFFFu) == 0) {
        flush_rle(run + 16, cost_rle);
        run = 0;
        add_saved_masked(S::zext128(_mm256_extracti128_si256(bytes, 1)), 16,
                         acc, nrle);
      } else {
        if (run != 0)
          flush_rle(run, cost_rle);
        add_saved_masked(bytes, 16, acc, nrle);
        run = 16;
      }
#endif
      return;
    }
    if (run != 0) {
      flush_rle(run, cost_rle);
      run = 0;
    }
    add_saved_full(bytes, acc, nrle);
  };

  auto eval_tail_vec = [&](Vec bytes, size_t bytes_rem, Vec &saved_direct,
                           size_t &run, size_t &cost_rle,
                           size_t &nrle) FORCE_INLINE_LAMBDA {
    LaneMask nz = S::nonzero_mask(bytes);
    Vec acc = vzero;
    for (size_t off = 0; off < bytes_rem; off += 16) {
      size_t len = std::min<size_t>(16, bytes_rem - off);
      uint32_t mask = (1u << len) - 1;
      if ((static_cast<uint32_t>(nz >> off) & mask) == 0 && run + len >= 16) {
        run += len;
      } else {
        if (run != 0) {
          flush_rle(run, cost_rle);
          run = 0;
        }
        add_saved_masked(S::zext128(S::extract128(bytes, off / 16)), len, acc,
                         nrle);
      }
    }
    saved_direct = S::add_epi32(saved_direct, S::sad_epu8(acc, vzero));
  };

  size_t i = 0;
  if (raw_bpp != 0 && S::kWidth <= bytes_per_line) {
    Vec a1 = vzero, a2 = vzero, a3 = vzero, a4 = vzero;
    eval_full_vec(PredictVecRaw<1>(current_row_buf, top_buf, raw_bpp), a1, run1,
                  rle1, nrle1);
    eval_full_vec(PredictVecRaw<2>(current_row_buf, top_buf, raw_bpp), a2, run2,
                  rle2, nrle2);
    eval_full_vec(PredictVecRaw<3>(current_row_buf, top_buf, raw_bpp), a3, run3,
                  rle3, nrle3);
    auto p4 = PredictVecRaw<4>(current_row_buf, top_buf, raw_bpp);
    S::store(paeth_data, p4);
    eval_full_vec(p4, a4, run4, rle4, nrle4);
    s1 = S::add_epi32(s1, S::sad_epu8(a1, vzero));
    s2 = S::add_epi32(s2, S::sad_epu8(a2, vzero));
    s3 = S::add_epi32(s3, S::sad_epu8(a3, vzero));
    s4 = S::add_epi32(s4, S::sad_epu8(a4, vzero));
    i = S::kWidth;
  }

  const size_t full_end_best = bytes_per_line & ~(S::kWidth - 1);
  while (i < full_end_best) {
    Vec a1 = vzero, a2 = vzero, a3 = vzero, a4 = vzero;
    size_t blk_end = std::min(full_end_best, i + 16 * S::kWidth);
    for (; i < blk_end; i += S::kWidth) {
      auto cur = S::loadu(current_row_buf + i);
      auto top = S::loadu(top_buf + i);
      auto left = S::loadu(left_buf + i);
      auto tl = S::loadu(topleft_buf + i);
      eval_full_vec(S::sub_epi8(cur, left), a1, run1, rle1, nrle1);
      eval_full_vec(S::sub_epi8(cur, top), a2, run2, rle2, nrle2);
      auto avg_pred =
          S::sub_epi8(S::add_epi8(top, left), S::avg_epu8(top, left));
      eval_full_vec(S::sub_epi8(cur, avg_pred), a3, run3, rle3, nrle3);
      auto mn = S::min_epu8(left, top);
      auto mx = S::max_epu8(left, top);
      auto pa = S::subs_epu8(mx, tl);
      auto pb = S::subs_epu8(tl, mn);
#if FPNGE_AVX512
      auto d_ba = S::subs_epu8(pb, pa);
      auto d_ab = S::subs_epu8(pa, pb);
      auto use_a = _mm512_cmple_epu8_mask(pa, d_ba);
      auto use_b = _mm512_cmple_epu8_mask(pb, d_ab);
      auto p4 = S::sub_epi8(
          cur, S::mask_mov_epi8(S::mask_mov_epi8(tl, use_b, mx), use_a, mn));
#else
      auto min_pab = S::min_epu8(pa, pb);
      auto pc = S::sub_epi8(S::max_epu8(pa, pb), min_pab);
      auto min_pabc = S::min_epu8(min_pab, pc);
      auto use_a = S::cmpeq_epi8(min_pabc, pa);
      auto use_b = S::cmpeq_epi8(min_pabc, pb);
      auto p4 = S::sub_epi8(
          cur, S::blendv_epi8(S::blendv_epi8(tl, mx, use_b), mn, use_a));
#endif
      S::store(paeth_data + i, p4);
      eval_full_vec(p4, a4, run4, rle4, nrle4);
    }
    s1 = S::add_epi32(s1, S::sad_epu8(a1, vzero));
    s2 = S::add_epi32(s2, S::sad_epu8(a2, vzero));
    s3 = S::add_epi32(s3, S::sad_epu8(a3, vzero));
    s4 = S::add_epi32(s4, S::sad_epu8(a4, vzero));
  }

  size_t bytes_rem = bytes_per_line - i;
  if (bytes_rem) {
    eval_tail_vec(
        PredictVec<1>(current_row_buf, top_buf, left_buf, topleft_buf, i),
        bytes_rem, s1, run1, rle1, nrle1);
    eval_tail_vec(
        PredictVec<2>(current_row_buf, top_buf, left_buf, topleft_buf, i),
        bytes_rem, s2, run2, rle2, nrle2);
    eval_tail_vec(
        PredictVec<3>(current_row_buf, top_buf, left_buf, topleft_buf, i),
        bytes_rem, s3, run3, rle3, nrle3);
    auto p4 =
        PredictVec<4>(current_row_buf, top_buf, left_buf, topleft_buf, i);
    S::store(paeth_data + i, p4);
    eval_tail_vec(p4, bytes_rem, s4, run4, rle4, nrle4);
  }
  if (run1)
    flush_rle(run1, rle1);
  if (run2)
    flush_rle(run2, rle2);
  if (run3)
    flush_rle(run3, rle3);
  if (run4)
    flush_rle(run4, rle4);

  uint8_t predictor = 1;
  size_t best_cost = rle1 + nrle1 * HuffmanTable::kMidNBits - hadd(s1);
  auto upd = [&](size_t cost, uint8_t pred) {
    if (cost < best_cost) {
      best_cost = cost;
      predictor = pred;
    }
  };
  upd(rle2 + nrle2 * HuffmanTable::kMidNBits - hadd(s2), 2);
  upd(rle3 + nrle3 * HuffmanTable::kMidNBits - hadd(s3), 3);
  upd(rle4 + nrle4 * HuffmanTable::kMidNBits - hadd(s4), 4);
  return predictor;
}

template <size_t W = kSimdWidth> struct EncodeLuts {
  using S = Simd<W>;
  using V = typename S::Vec;
  V first16_nbits, last16_nbits_rev;
  V first16_bits, last16_bits_rev;
  V mid_lowbits, bitrev;

  explicit FORCE_INLINE EncodeLuts(const HuffmanTable &table)
      : first16_nbits(
            S::bcast128(_mm_load_si128((const __m128i *)table.first16_nbits))),
        last16_nbits_rev(S::bcast128(
            _mm_load_si128((const __m128i *)table.last16_nbits_rev))),
        first16_bits(
            S::bcast128(_mm_load_si128((const __m128i *)table.first16_bits))),
        last16_bits_rev(S::bcast128(
            _mm_load_si128((const __m128i *)table.last16_bits_rev))),
        mid_lowbits(
            S::bcast128(_mm_load_si128((const __m128i *)table.mid_lowbits))),
        bitrev(S::bcast128(
            _mm_load_si128((const __m128i *)kBitReverseNibbleLookup))) {}

  template <bool is_partial>
  FORCE_INLINE bool Lookup(V bytes, size_t bytes_in_vec, V &nbits, V &bits_lo,
                           V &bits_hi) const {
#if FPNGE_AVX512
    auto idx_lo = S::adds_epu8(bytes, S::set1_epi8(0x70));
    auto idx_hi =
        S::adds_epu8(S::bit_xor(bytes, S::set1_epi8(-1)), S::set1_epi8(0x70));
    typename S::Mask active = S::kAllMask;
    if (is_partial) {
      assert(bytes_in_vec >= 1 && bytes_in_vec <= W);
      active = S::active_mask(bytes_in_vec);
      nbits = S::bit_or(S::maskz_shuffle_epi8(active, first16_nbits, idx_lo),
                        S::maskz_shuffle_epi8(active, last16_nbits_rev, idx_hi));
      bits_lo =
          S::bit_or(S::maskz_shuffle_epi8(active, first16_bits, idx_lo),
                    S::maskz_shuffle_epi8(active, last16_bits_rev, idx_hi));
    } else {
      nbits = S::bit_or(S::shuffle_epi8(first16_nbits, idx_lo),
                        S::shuffle_epi8(last16_nbits_rev, idx_hi));
      bits_lo = S::bit_or(S::shuffle_epi8(first16_bits, idx_lo),
                          S::shuffle_epi8(last16_bits_rev, idx_hi));
    }
    typename S::Mask is_mid_mask = S::movepi8_mask(S::bit_and(idx_lo, idx_hi));
    if (is_partial) {
      is_mid_mask &= active;
    }
    if (is_mid_mask != 0) {
      auto idx_mid_lo =
          S::bit_and(S::template srli_epi16<4>(bytes), S::set1_epi8(0x0F));
      auto idx_mid_hi = S::bit_and(bytes, S::set1_epi8(0x0F));
      bits_lo =
          S::mask_shuffle_epi8(bits_lo, is_mid_mask, mid_lowbits, idx_mid_lo);
      bits_hi = S::maskz_shuffle_epi8(is_mid_mask, bitrev, idx_mid_hi);
      nbits = S::mask_mov_epi8(nbits, is_mid_mask,
                               S::set1_epi8(HuffmanTable::kMidNBits));
      return true;
    }
    return false;
#else
    V maskv = is_partial ? S::loadu(kMaskVec - bytes_in_vec) : S::setzero();
    auto idx_lo = S::adds_epu8(bytes, S::set1_epi8(0x70));
    auto idx_hi =
        S::adds_epu8(S::bit_xor(bytes, S::set1_epi8(-1)), S::set1_epi8(0x70));
    if (is_partial) {
      idx_lo = S::bit_or(idx_lo, maskv);
      idx_hi = S::bit_or(idx_hi, maskv);
    }

    nbits = S::bit_or(S::shuffle_epi8(first16_nbits, idx_lo),
                      S::shuffle_epi8(last16_nbits_rev, idx_hi));
    bits_lo = S::bit_or(S::shuffle_epi8(first16_bits, idx_lo),
                        S::shuffle_epi8(last16_bits_rev, idx_hi));
    auto is_mid = S::bit_and(idx_lo, idx_hi);
    if (is_partial) {
      is_mid = S::bit_andnot(maskv, is_mid);
    }
    if (S::movemask_epi8(is_mid) != 0) {
      auto not_mid_bit7 = S::bit_andnot(is_mid, S::set1_epi8(-128));
      auto idx_mid_lo = S::bit_or(
          S::bit_and(S::template srli_epi16<4>(bytes), S::set1_epi8(0x0F)),
          not_mid_bit7);
      auto idx_mid_hi =
          S::bit_or(S::bit_and(bytes, S::set1_epi8(0x0F)), not_mid_bit7);

      bits_lo = S::bit_or(bits_lo, S::shuffle_epi8(mid_lowbits, idx_mid_lo));
      bits_hi = S::shuffle_epi8(bitrev, idx_mid_hi);
      nbits =
          S::blendv_epi8(nbits, S::set1_epi8(HuffmanTable::kMidNBits), is_mid);
      return true;
    }
    return false;
#endif
  }
};

#if FPNGE_AVX512VBMI
template <> struct EncodeLuts<64> {
  using S = Simd<64>;
  using V = __m512i;
  V short_nbits, short_bits;
  V mid_lowbits, bitrev;

  explicit FORCE_INLINE EncodeLuts(const HuffmanTable &table)
      : short_nbits(S::load(table.short_nbits_lut)),
        short_bits(S::load(table.short_bits_lut)),
        mid_lowbits(
            S::bcast128(_mm_load_si128((const __m128i *)table.mid_lowbits))),
        bitrev(S::bcast128(
            _mm_load_si128((const __m128i *)kBitReverseNibbleLookup))) {}

  template <bool is_partial>
  FORCE_INLINE bool Lookup(V bytes, size_t bytes_in_vec, V &nbits, V &bits_lo,
                           V &bits_hi) const {
    auto shifted = S::add_epi8(bytes, S::set1_epi8(16));
    __mmask64 is_short = _mm512_cmplt_epu8_mask(shifted, S::set1_epi8(32));
    __mmask64 active = S::kAllMask;
    if (is_partial) {
      assert(bytes_in_vec >= 1 && bytes_in_vec <= 64);
      active = S::active_mask(bytes_in_vec);
      is_short &= active;
    }
    bits_lo = _mm512_maskz_permutexvar_epi8(is_short, shifted, short_bits);
    __mmask64 is_mid_mask = active & ~is_short;
    if (is_mid_mask != 0) {
      if (is_partial) {
        nbits = _mm512_maskz_permutexvar_epi8(is_short, shifted, short_nbits);
        nbits = S::mask_mov_epi8(nbits, is_mid_mask,
                                 S::set1_epi8(HuffmanTable::kMidNBits));
      } else {
        nbits = _mm512_mask_permutexvar_epi8(
            S::set1_epi8(HuffmanTable::kMidNBits), is_short, shifted,
            short_nbits);
      }
      auto idx_mid_lo =
          S::bit_and(S::srli_epi16<4>(bytes), S::set1_epi8(0x0F));
      auto idx_mid_hi = S::bit_and(bytes, S::set1_epi8(0x0F));
      bits_lo =
          S::mask_shuffle_epi8(bits_lo, is_mid_mask, mid_lowbits, idx_mid_lo);
      bits_hi = S::maskz_shuffle_epi8(is_mid_mask, bitrev, idx_mid_hi);
      return true;
    }
    nbits = is_partial
                ? _mm512_maskz_permutexvar_epi8(is_short, shifted, short_nbits)
                : _mm512_permutexvar_epi8(shifted, short_nbits);
    return false;
  }
};
#endif

template <bool is_partial, size_t W = kSimdWidth>
static FORCE_INLINE void
EncodeVec(typename Simd<W>::Vec bytes, size_t bytes_in_vec,
          const EncodeLuts<W> &luts, BitWriter &lw) {
  typename Simd<W>::Vec nbits, bits_lo, bits_hi;
  if (luts.template Lookup<is_partial>(bytes, bytes_in_vec, nbits, bits_lo,
                                       bits_hi)) {
    WriteBitsLong<W>(nbits, bits_lo, bits_hi, bytes_in_vec, lw);
  } else {
    WriteBitsShort<W>(nbits, bits_lo, bytes_in_vec, lw);
  }
}

#if FPNGE_AVX512
static NOINLINE void EncodePartialChunk(const Vec bytes,
                                          const size_t bytes_in_vec,
                                          const HuffmanTable &table,
                                          BitWriter *__restrict writer) {
  BitWriter lw = *writer;
  assert(bytes_in_vec >= 1 && bytes_in_vec <= 16);
  EncodeLuts<16> luts(table);
  EncodeVec<true, 16>(_mm512_castsi512_si128(bytes), bytes_in_vec, luts, lw);
  *writer = lw;
}
#endif

static FORCE_INLINE void EncodeRLELocal(size_t run, const HuffmanTable &table,
                                        BitWriter &lw) {
  lw.Write(table.first16_nbits[0], table.first16_bits[0]);
  ForAllRLESymbols(run, [&](size_t len, size_t count) {
    uint32_t bits = (table.dist_bits << table.lz77_length_nbits[len]) |
                    table.lz77_length_bits[len];
    auto nbits = table.lz77_length_nbits[len] + table.dist_nbits;
    while (count--) {
      lw.Write(nbits, bits);
    }
  });
}

static NOINLINE void EncodeRLE(size_t run, const HuffmanTable &table,
                               BitWriter *__restrict writer) {
  BitWriter lw = *writer;
  EncodeRLELocal(run, table, lw);
  *writer = lw;
}

#if FPNGE_AVX512
static NOINLINE void EncodeMixed64(const Vec pdata, uint64_t nz, size_t &run,
                                   const HuffmanTable &table,
                                   BitWriter *__restrict writer) {
  BitWriter lw = *writer;
  EncodeLuts<16> luts(table);
  for (size_t lane = 0; lane < 4; ++lane) {
    if (uint16_t(nz >> (lane * 16)) == 0) {
      run += 16;
    } else {
      if (run != 0) {
        EncodeRLELocal(run, table, lw);
        run = 0;
      }
      EncodeVec<false, 16>(Simd<64>::extract128(pdata, lane), 16, luts, lw);
    }
  }
  *writer = lw;
}
#endif

template <size_t predictor>
static NOINLINE void
EncodeRowImpl(size_t bytes_per_line,
              const unsigned char *__restrict current_row_buf,
              const unsigned char *__restrict top_buf,
              const unsigned char *__restrict left_buf,
              const unsigned char *__restrict topleft_buf,
              const HuffmanTable &table, uint32_t &s1, uint32_t &s2,
              BitWriter *__restrict writer, size_t raw_bpp = 0) {
  using S = DefaultSimd;
  auto adler_accum_s1 = S::int2vec(s1);
  auto adler_accum_s2 = S::int2vec(s2);
  auto adler_s1_sum = S::setzero();

  uint16_t bytes_since_flush = 1;

  auto flush_adler = [&]() FORCE_INLINE_LAMBDA {
    adler_accum_s2 = S::add_epi32(
        adler_accum_s2,
        S::slli_epi32<kSimdWidth == 64 ? 6 : (kSimdWidth == 32 ? 5 : 4)>(
            adler_s1_sum));
    adler_s1_sum = S::setzero();

    uint32_t ls1 = hadd_s1(adler_accum_s1);
    uint32_t ls2 = hadd(adler_accum_s2);
    ls1 %= kAdler32Mod;
    ls2 %= kAdler32Mod;
    s1 = ls1;
    s2 = ls2;
    adler_accum_s1 = S::int2vec(s1);
    adler_accum_s2 = S::int2vec(s2);
    bytes_since_flush = 0;
  };

  BitWriter lw = *writer;
  EncodeLuts<> luts(table);

  auto encode_full_cb = [&](const Vec bytes) FORCE_INLINE_LAMBDA {
    EncodeVec<false>(bytes, S::kWidth, luts, lw);
  };

  auto encode_partial_cb = [&](const Vec bytes,
                               const size_t bytes_in_vec) FORCE_INLINE_LAMBDA {
#if FPNGE_AVX512
    *writer = lw;
    EncodePartialChunk(bytes, bytes_in_vec, table, writer);
    lw = *writer;
#else
    EncodeVec<true>(bytes, bytes_in_vec, luts, lw);
#endif
  };

  auto adler_chunk_cb = [&](const Vec pdata, size_t bytes_in_vec,
                            size_t) FORCE_INLINE_LAMBDA {
    bytes_since_flush += bytes_in_vec;
    auto bytes = pdata;

    alignas(S::kWidth) static constexpr int8_t kAdlerMuls[S::kWidth] = {
#if FPNGE_AVX512
        64, 63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49,
        48, 47, 46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33,
#endif
#if FPNGE_AVX2
        32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17,
#endif
        16, 15, 14, 13, 12, 11, 10, 9,  8,  7,  6,  5,  4,  3,  2,  1};
    auto muls = S::load(kAdlerMuls);

    if (bytes_in_vec < S::kWidth) {
      adler_accum_s2 = S::add_epi32(
          S::mul_epu32(S::set1_epi32(bytes_in_vec), adler_accum_s1),
          adler_accum_s2);
      bytes = S::bit_andnot(S::loadu(kMaskVec - bytes_in_vec), bytes);
      muls = S::add_epi8(muls, S::set1_epi8(bytes_in_vec - S::kWidth));
    } else {
      adler_s1_sum = S::add_epi32(adler_s1_sum, adler_accum_s1);
    }

    adler_accum_s1 = S::add_epi32(adler_accum_s1, S::sad_epu8(bytes, S::setzero()));

    auto bytesmuls = S::maddubs_epi16(bytes, muls);
    adler_accum_s2 =
        S::add_epi32(adler_accum_s2, S::madd_epi16(bytesmuls, S::set1_epi16(1)));

    if (bytes_since_flush >= 5552 - S::kWidth) {
      flush_adler();
    }
  };

  // O(1) Adler32 fast path for all-zero SIMD vectors (RLE runs): skips sad+maddubs+madd.
  auto adler_zero_cb = [&]() FORCE_INLINE_LAMBDA {
    bytes_since_flush += S::kWidth;
    adler_s1_sum = S::add_epi32(adler_s1_sum, adler_accum_s1);
    if (bytes_since_flush >= 5552 - S::kWidth) {
      flush_adler();
    }
  };

  auto encode_rle_cb = [&](size_t run) FORCE_INLINE_LAMBDA {
    *writer = lw;
    EncodeRLE(run, table, writer);
    lw = *writer;
  };

#if FPNGE_AVX512
  auto encode_mixed_cb = [&](const Vec pdata, uint64_t nz,
                             size_t &run) FORCE_INLINE_LAMBDA {
    *writer = lw;
    EncodeMixed64(pdata, nz, run, table, writer);
    lw = *writer;
  };
  ProcessRow<predictor>(bytes_per_line, current_row_buf, top_buf, left_buf,
                        topleft_buf, encode_full_cb, encode_partial_cb,
                        adler_chunk_cb, adler_zero_cb, encode_rle_cb,
                        encode_mixed_cb, raw_bpp);
#else
  ProcessRow<predictor>(bytes_per_line, current_row_buf, top_buf, left_buf,
                        topleft_buf, encode_full_cb, encode_partial_cb,
                        adler_chunk_cb, adler_zero_cb, encode_rle_cb, raw_bpp);
#endif

  flush_adler();
  *writer = lw;
}

static void
EncodeOneRow(size_t bytes_per_line, const unsigned char *current_row_buf,
             const unsigned char *top_buf, const unsigned char *left_buf,
             const unsigned char *topleft_buf, unsigned char *paeth_data,
             const HuffmanTable &table, uint32_t &s1, uint32_t &s2,
             BitWriter *__restrict writer, const struct FPNGEOptions *options,
             size_t raw_bpp, uint8_t &cached_pred, bool reuse_pred) {
  uint8_t predictor;
  bool have_paeth = false;
  if (reuse_pred && options->predictor > 4) {
    predictor = cached_pred;
  } else {
    predictor = SelectPredictor(bytes_per_line, current_row_buf, top_buf,
                                left_buf, topleft_buf, paeth_data, table,
                                options, raw_bpp);
    cached_pred = predictor;
    have_paeth = (options->predictor > 4 && predictor == 4);
  }

  writer->Write(table.first16_nbits[predictor], table.first16_bits[predictor]);
  UpdateAdler32(s1, s2, predictor);

  if (have_paeth) {
    // re-use Paeth data
    EncodeRowImpl<0>(bytes_per_line, paeth_data, nullptr, nullptr, nullptr,
                     table, s1, s2, writer, 0);
  } else if (predictor == 1) {
    EncodeRowImpl<1>(bytes_per_line, current_row_buf, top_buf, left_buf,
                     topleft_buf, table, s1, s2, writer, raw_bpp);
  } else if (predictor == 2) {
    EncodeRowImpl<2>(bytes_per_line, current_row_buf, top_buf, left_buf,
                     topleft_buf, table, s1, s2, writer, raw_bpp);
  } else if (predictor == 3) {
    EncodeRowImpl<3>(bytes_per_line, current_row_buf, top_buf, left_buf,
                     topleft_buf, table, s1, s2, writer, raw_bpp);
  } else if (predictor == 4) {
    EncodeRowImpl<4>(bytes_per_line, current_row_buf, top_buf, left_buf,
                     topleft_buf, table, s1, s2, writer, raw_bpp);
  } else {
    assert(predictor == 0);
    EncodeRowImpl<0>(bytes_per_line, current_row_buf, top_buf, left_buf,
                     topleft_buf, table, s1, s2, writer, raw_bpp);
  }
}

static void
CollectSymbolCounts(size_t bytes_per_line, const unsigned char *current_row_buf,
                    const unsigned char *top_buf, const unsigned char *left_buf,
                    const unsigned char *topleft_buf, unsigned char *paeth_data,
                    uint64_t *__restrict symbol_counts,
                    const struct FPNGEOptions *options, size_t raw_bpp = 0) {

  using S = DefaultSimd;
  uint32_t c0[256] = {}, c1[256] = {}, c2[256] = {}, c3[256] = {};
  auto encode_chunk_cb = [&](const Vec pdata,
                             const size_t bytes_in_vec) FORCE_INLINE_LAMBDA {
    alignas(S::kWidth) uint8_t predicted_data[S::kWidth];
    S::store(predicted_data, pdata);
    size_t k = 0;
    for (; k + 4 <= bytes_in_vec; k += 4) {
      c0[predicted_data[k]]++;
      c1[predicted_data[k + 1]]++;
      c2[predicted_data[k + 2]]++;
      c3[predicted_data[k + 3]]++;
    }
    for (; k < bytes_in_vec; k++) {
      c0[predicted_data[k]]++;
    }
  };

  auto adler_chunk_cb = [&](const Vec, size_t, size_t) {};
  auto adler_zero_cb = [&]() {};

  auto encode_rle_cb = [&](size_t run) {
    symbol_counts[0] += 1;
    constexpr size_t kLZ77Sym[] = {
        0,   0,   0,   257, 258, 259, 260, 261, 262, 263, 264, 265, 265, 266,
        266, 267, 267, 268, 268, 269, 269, 269, 269, 270, 270, 270, 270, 271,
        271, 271, 271, 272, 272, 272, 272, 273, 273, 273, 273, 273, 273, 273,
        273, 274, 274, 274, 274, 274, 274, 274, 274, 275, 275, 275, 275, 275,
        275, 275, 275, 276, 276, 276, 276, 276, 276, 276, 276, 277, 277, 277,
        277, 277, 277, 277, 277, 277, 277, 277, 277, 277, 277, 277, 277, 278,
        278, 278, 278, 278, 278, 278, 278, 278, 278, 278, 278, 278, 278, 278,
        278, 279, 279, 279, 279, 279, 279, 279, 279, 279, 279, 279, 279, 279,
        279, 279, 279, 280, 280, 280, 280, 280, 280, 280, 280, 280, 280, 280,
        280, 280, 280, 280, 280, 281, 281, 281, 281, 281, 281, 281, 281, 281,
        281, 281, 281, 281, 281, 281, 281, 281, 281, 281, 281, 281, 281, 281,
        281, 281, 281, 281, 281, 281, 281, 281, 281, 282, 282, 282, 282, 282,
        282, 282, 282, 282, 282, 282, 282, 282, 282, 282, 282, 282, 282, 282,
        282, 282, 282, 282, 282, 282, 282, 282, 282, 282, 282, 282, 282, 283,
        283, 283, 283, 283, 283, 283, 283, 283, 283, 283, 283, 283, 283, 283,
        283, 283, 283, 283, 283, 283, 283, 283, 283, 283, 283, 283, 283, 283,
        283, 283, 283, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284,
        284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284,
        284, 284, 284, 284, 284, 284, 285,
    };
    ForAllRLESymbols(run, [&](size_t len, size_t count) {
      symbol_counts[kLZ77Sym[len]] += count;
    });
  };

  auto encode_full_cb = [&](const Vec pdata) FORCE_INLINE_LAMBDA {
    encode_chunk_cb(pdata, S::kWidth);
  };

  if (options->predictor == FPNGE_PREDICTOR_APPROX) {
    // filter selection here seems to be slightly more effective when using the
    // approximate selector; more investigation is probably warranted
    static const HuffmanTable dummy_table;
    uint8_t predictor =
        SelectPredictor(bytes_per_line, current_row_buf, top_buf, left_buf,
                        topleft_buf, paeth_data, dummy_table, options, raw_bpp);
    if (predictor == 4) {
      ProcessRow<0>(bytes_per_line, paeth_data, nullptr, nullptr, nullptr,
                    encode_full_cb, encode_chunk_cb, adler_chunk_cb,
                    adler_zero_cb, encode_rle_cb, 0);
    } else {
      ProcessRow(predictor, bytes_per_line, current_row_buf, top_buf, left_buf,
                 topleft_buf, encode_full_cb, encode_chunk_cb, adler_chunk_cb,
                 adler_zero_cb, encode_rle_cb, raw_bpp);
    }
  } else {
    uint8_t predictor = options->predictor > 4 ? 4 : options->predictor;
    ProcessRow(predictor, bytes_per_line, current_row_buf, top_buf, left_buf,
               topleft_buf, encode_full_cb, encode_chunk_cb, adler_chunk_cb,
               adler_zero_cb, encode_rle_cb, raw_bpp);
  }
  for (size_t s = 0; s < 256; s++) {
    symbol_counts[s] += static_cast<uint64_t>(c0[s]) + c1[s] + c2[s] + c3[s];
  }
}

static void AppendBE32(size_t value, BitWriter *__restrict writer) {
  writer->Write(8, value >> 24);
  writer->Write(8, (value >> 16) & 0xFF);
  writer->Write(8, (value >> 8) & 0xFF);
  writer->Write(8, value & 0xFF);
}

static void WriteHeader(size_t width, size_t height, size_t bytes_per_channel,
                        size_t num_channels, char cicp_colorspace,
                        const FPNGEAdditionalChunk *additional_chunks,
                        int num_additional_chunks,
                        BitWriter *__restrict writer) {
  constexpr uint8_t kPNGHeader[8] = {137, 80, 78, 71, 13, 10, 26, 10};
  for (size_t i = 0; i < 8; i++) {
    writer->Write(8, kPNGHeader[i]);
  }
  // Length
  writer->Write(32, 0x0d000000);
  assert(writer->bits_in_buffer == 0);
  unsigned char *crc_start = writer->out;
  // IHDR
  writer->Write(32, 0x52444849);
  AppendBE32(width, writer);
  AppendBE32(height, writer);
  // Bit depth
  writer->Write(8, bytes_per_channel * 8);
  // Colour type
  constexpr uint8_t numc_to_colour_type[] = {0, 0, 4, 2, 6};
  writer->Write(8, numc_to_colour_type[num_channels]);
  // Compression, filter and interlace methods.
  writer->Write(24, 0);
  assert(writer->bits_in_buffer == 0);
  uint32_t crc = Crc32().update_final(crc_start, writer->out - crc_start);
  AppendBE32(crc, writer);

  if (cicp_colorspace == FPNGE_CICP_PQ) {
    writer->Write(32, 0x04000000);
    writer->Write(32, 0x50434963); // cICP
    writer->Write(32, 0x01001009); // PQ, Rec2020
    writer->Write(32, 0xfe23234d); // CRC
  }
  for (int i = 0; i < num_additional_chunks; i++) {
    AppendBE32(additional_chunks[i].data_size, writer);
    unsigned char *crc_start = writer->out;
    uint32_t name = 0;
    memcpy(&name, additional_chunks[i].name, 4);
    writer->Write(32, name);
    writer->WriteBytes(additional_chunks[i].data,
                       additional_chunks[i].data_size);
    uint32_t crc = Crc32().update_final(crc_start, writer->out - crc_start);
    AppendBE32(crc, writer);
  }
}

void CopyRow(unsigned char *dst, const unsigned char *src, size_t nb_channels,
             size_t bytes_per_channel, FPNGEColorChannelOrder order,
             size_t width) {
  if (order == FPNGE_ORDER_RGB || nb_channels <= 2) {
    memcpy(dst, src, nb_channels * bytes_per_channel * width);
    return;
  }
  using S = DefaultSimd;
  size_t x = 0;
  if (nb_channels == 4 && bytes_per_channel == 1) {
    for (; x + S::kWidth / 4 <= width; x += S::kWidth / 4) {
      auto vec = S::loadu(src + x * 4);
      auto shuf = S::shuffle_epi8(
          vec, S::bcast128(_mm_setr_epi8(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11,
                                         14, 13, 12, 15)));
      S::storeu(dst + x * 4, shuf);
    }
  } else if (nb_channels == 4 && bytes_per_channel == 2) {
    for (; x + S::kWidth / 8 <= width; x += S::kWidth / 8) {
      auto vec = S::loadu(src + x * 8);
      auto shuf = S::shuffle_epi8(
          vec, S::bcast128(_mm_setr_epi8(4, 5, 2, 3, 0, 1, 6, 7, 12, 13, 10, 11,
                                         8, 9, 14, 15)));
      S::storeu(dst + x * 8, shuf);
    }
  } else if (nb_channels == 3 && bytes_per_channel == 1) {
    for (; x + 16 <= width; x += 16) {
      auto vec1 = _mm_loadu_si128((__m128i *)(src + x * 3));
      auto vec2 = _mm_loadu_si128((__m128i *)(src + x * 3 + 16));
      auto vec3 = _mm_loadu_si128((__m128i *)(src + x * 3 + 32));
      auto s1a =
          _mm_setr_epi8(2, 1, 0, 5, 4, 3, 8, 7, 6, 11, 10, 9, 14, 13, 12, -1);
      auto s1b = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                               -1, -1, -1, 1);
      auto shuf1 = _mm_or_si128(_mm_shuffle_epi8(vec1, s1a),
                                _mm_shuffle_epi8(vec2, s1b));
      auto s2a = _mm_setr_epi8(-1, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                               -1, -1, -1, -1);
      auto s2b =
          _mm_setr_epi8(0, -1, 4, 3, 2, 7, 6, 5, 10, 9, 8, 13, 12, 11, -1, 15);
      auto s2c = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                               -1, -1, 0, -1);
      auto shuf2 = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(vec1, s2a),
                                             _mm_shuffle_epi8(vec2, s2b)),
                                _mm_shuffle_epi8(vec3, s2c));
      auto s3b = _mm_setr_epi8(14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                               -1, -1, -1, -1);
      auto s3c =
          _mm_setr_epi8(-1, 3, 2, 1, 6, 5, 4, 9, 8, 7, 12, 11, 10, 15, 14, 13);
      auto shuf3 = _mm_or_si128(_mm_shuffle_epi8(vec2, s3b),
                                _mm_shuffle_epi8(vec3, s3c));

      _mm_storeu_si128((__m128i *)(dst + x * 3), shuf1);
      _mm_storeu_si128((__m128i *)(dst + x * 3 + 16), shuf2);
      _mm_storeu_si128((__m128i *)(dst + x * 3 + 32), shuf3);
    }
  } else if (nb_channels == 3 && bytes_per_channel == 2) {
    for (; x + 8 <= width; x += 8) {
      auto vec1 = _mm_loadu_si128((__m128i *)(src + x * 6));
      auto vec2 = _mm_loadu_si128((__m128i *)(src + x * 6 + 16));
      auto vec3 = _mm_loadu_si128((__m128i *)(src + x * 6 + 32));
      auto s1a =
          _mm_setr_epi8(4, 5, 2, 3, 0, 1, 10, 11, 8, 9, 6, 7, -1, -1, 14, 15);
      auto s1b = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                               0, 1, -1, -1);
      auto shuf1 = _mm_or_si128(_mm_shuffle_epi8(vec1, s1a),
                                _mm_shuffle_epi8(vec2, s1b));
      auto s2a = _mm_setr_epi8(12, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                               -1, -1, -1, -1);
      auto s2b =
          _mm_setr_epi8(-1, -1, 6, 7, 4, 5, 2, 3, 12, 13, 10, 11, 8, 9, -1, -1);
      auto s2c = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                               -1, -1, 2, 3);
      auto shuf2 = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(vec1, s2a),
                                             _mm_shuffle_epi8(vec2, s2b)),
                                _mm_shuffle_epi8(vec3, s2c));
      auto s3b = _mm_setr_epi8(-1, -1, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1,
                               -1, -1, -1, -1);
      auto s3c =
          _mm_setr_epi8(0, 1, -1, -1, 8, 9, 6, 7, 4, 5, 14, 15, 12, 13, 10, 11);
      auto shuf3 = _mm_or_si128(_mm_shuffle_epi8(vec2, s3b),
                                _mm_shuffle_epi8(vec3, s3c));

      _mm_storeu_si128((__m128i *)(dst + x * 6), shuf1);
      _mm_storeu_si128((__m128i *)(dst + x * 6 + 16), shuf2);
      _mm_storeu_si128((__m128i *)(dst + x * 6 + 32), shuf3);
    }
  }
  for (; x < width; x++) {
    if (nb_channels == 3 && bytes_per_channel == 1) {
      dst[x * 3] = src[x * 3 + 2];
      dst[x * 3 + 1] = src[x * 3 + 1];
      dst[x * 3 + 2] = src[x * 3];
    }
    if (nb_channels == 3 && bytes_per_channel == 2) {
      dst[x * 6] = src[x * 6 + 4];
      dst[x * 6 + 1] = src[x * 6 + 5];
      dst[x * 6 + 2] = src[x * 6 + 2];
      dst[x * 6 + 3] = src[x * 6 + 3];
      dst[x * 6 + 4] = src[x * 6];
      dst[x * 6 + 5] = src[x * 6 + 1];
    }
    if (nb_channels == 4 && bytes_per_channel == 1) {
      dst[x * 4] = src[x * 4 + 2];
      dst[x * 4 + 1] = src[x * 4 + 1];
      dst[x * 4 + 2] = src[x * 4];
      dst[x * 4 + 3] = src[x * 4 + 3];
    }
    if (nb_channels == 4 && bytes_per_channel == 2) {
      dst[x * 8] = src[x * 8 + 4];
      dst[x * 8 + 1] = src[x * 8 + 5];
      dst[x * 8 + 2] = src[x * 8 + 2];
      dst[x * 8 + 3] = src[x * 8 + 3];
      dst[x * 8 + 4] = src[x * 8];
      dst[x * 8 + 5] = src[x * 8 + 1];
      dst[x * 8 + 6] = src[x * 8 + 6];
      dst[x * 8 + 7] = src[x * 8 + 7];
    }
  }
}

// ==================== SIMD None-Predictor (-0) Mode ====================

static FORCE_INLINE unsigned Ctz32(uint32_t v) {
#if defined(_MSC_VER) && !defined(__clang__)
  unsigned long idx = 0;
  _BitScanForward(&idx, v);
  return static_cast<unsigned>(idx);
#else
  return static_cast<unsigned>(__builtin_ctz(v));
#endif
}

static FORCE_INLINE unsigned ClzSimd(uint32_t inv_mask) {
#if FPNGE_AVX2
#if defined(_MSC_VER) && !defined(__clang__)
  unsigned long idx = 0;
  _BitScanReverse(&idx, inv_mask);
  return static_cast<unsigned>(31 - idx);
#else
  return static_cast<unsigned>(__builtin_clz(inv_mask));
#endif
#else
  uint32_t m16 = inv_mask & 0xFFFFu;
#if defined(_MSC_VER) && !defined(__clang__)
  unsigned long idx = 0;
  _BitScanReverse(&idx, m16);
  return static_cast<unsigned>(15 - idx);
#else
  return static_cast<unsigned>(__builtin_clz(m16) - 16);
#endif
#endif
}

struct NoopDistCode {
  uint8_t sym;
  uint8_t extra_bits;
  uint16_t extra_val;
  uint32_t bits; // 1-bit huffman code | (extra_val << 1)
  uint8_t nbits; // 1 + extra_bits
};

static NoopDistCode MakeNoopDist(size_t dist, uint32_t huff_bit) {
  static constexpr uint16_t kDistBase[30] = {
      1,    2,    3,    4,    5,    7,    9,    13,   17,   25,
      33,   49,   65,   97,   129,  193,  257,  385,  513,  769,
      1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
  static constexpr uint8_t kDistExtra[30] = {
      0, 0, 0, 0, 1, 1, 2, 2,  3,  3,  4,  4,  5,  5,  6,
      6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
  uint8_t sym = 0;
  for (uint8_t s = 0; s < 30; s++) {
    if (dist >= kDistBase[s])
      sym = s;
    else
      break;
  }
  uint16_t ev = static_cast<uint16_t>(dist - kDistBase[sym]);
  uint8_t eb = kDistExtra[sym];
  NoopDistCode dc;
  dc.sym = sym;
  dc.extra_bits = eb;
  dc.extra_val = ev;
  dc.bits = huff_bit | (static_cast<uint32_t>(ev) << 1);
  dc.nbits = static_cast<uint8_t>(1 + eb);
  return dc;
}

struct NoopHuffmanTable {
  static constexpr int kMaxBits = 14;
  uint16_t code[286] = {};
  uint8_t nbits[286] = {};
  uint32_t len_bits[259] = {};
  uint8_t len_nbits[259] = {};

  void Build(const uint64_t freqs_in[286]) {
    struct SymFreq {
      uint64_t freq;
      uint16_t sym;
    };
    SymFreq sf[286];
    for (uint16_t i = 0; i < 286; i++) {
      sf[i] = {freqs_in[i] ? freqs_in[i] : 1, i};
    }
    std::sort(sf, sf + 286, [](const SymFreq &a, const SymFreq &b) {
      return a.freq < b.freq || (a.freq == b.freq && a.sym < b.sym);
    });

    // Two-queue O(N) Huffman tree construction (leaves in sf[0..285]).
    uint64_t node_freq[285];
    uint16_t parent[571];
    size_t l = 0, r_head = 0, r_tail = 0;
    for (size_t k = 0; k < 285; k++) {
      uint64_t f1, f2;
      size_t id1, id2;
      if (l < 286 && (r_head == r_tail || sf[l].freq <= node_freq[r_head])) {
        f1 = sf[l].freq;
        id1 = l++;
      } else {
        f1 = node_freq[r_head];
        id1 = 286 + r_head++;
      }
      if (l < 286 && (r_head == r_tail || sf[l].freq <= node_freq[r_head])) {
        f2 = sf[l].freq;
        id2 = l++;
      } else {
        f2 = node_freq[r_head];
        id2 = 286 + r_head++;
      }
      node_freq[r_tail] = f1 + f2;
      parent[id1] = static_cast<uint16_t>(286 + r_tail);
      parent[id2] = static_cast<uint16_t>(286 + r_tail);
      r_tail++;
    }
    uint16_t depth[571];
    depth[570] = 0;
    for (int i = 569; i >= 0; i--) {
      depth[i] = static_cast<uint16_t>(depth[parent[i]] + 1);
    }

    int bl_count[kMaxBits + 1] = {};
    uint32_t kraft = 0;
    for (size_t i = 0; i < 286; i++) {
      int d = depth[i] > kMaxBits ? kMaxBits : depth[i];
      bl_count[d]++;
      kraft += 1u << (kMaxBits - d);
    }
    const uint32_t target = 1u << kMaxBits;
    while (kraft > target) {
      int b = kMaxBits - 1;
      while (bl_count[b] == 0)
        b--;
      bl_count[b]--;
      bl_count[b + 1] += 2;
      bl_count[kMaxBits]--;
      kraft--;
    }

    // Assign shortest lengths to most frequent symbols (sf is sorted ascending).
    size_t idx = 286;
    for (int b = 1; b <= kMaxBits; b++) {
      for (int c = 0; c < bl_count[b]; c++) {
        idx--;
        nbits[sf[idx].sym] = static_cast<uint8_t>(b);
      }
    }

    // Canonical RFC 1951 bit-reversed codes.
    uint16_t next_code[kMaxBits + 1] = {};
    uint16_t cur = 0;
    for (int b = 1; b <= kMaxBits; b++) {
      cur = static_cast<uint16_t>((cur + bl_count[b - 1]) << 1);
      next_code[b] = cur;
    }
    for (size_t i = 0; i < 286; i++) {
      uint8_t len = nbits[i];
      code[i] = BitReverse(len, next_code[len]++);
    }

    // Precompute combined length symbol + extra bits for lengths 3..258.
    for (size_t j = 0; j < 29; j++) {
      size_t sym = 257 + j;
      size_t base = kLZ77Base[j];
      uint8_t eb = kLZ77NBits[j];
      size_t count = (j == 28) ? 1 : (size_t(1) << eb);
      for (size_t k = 0; k < count; k++) {
        size_t len = base + k;
        len_bits[len] = static_cast<uint32_t>(code[sym]) |
                        (static_cast<uint32_t>(k) << nbits[sym]);
        len_nbits[len] = static_cast<uint8_t>(nbits[sym] + eb);
      }
    }
  }
};

static void WriteNoopHuffmanCode(const NoopHuffmanTable &table,
                                 const NoopDistCode &dist_left,
                                 const NoopDistCode &dist_up, bool can_use_up,
                                 BitWriter *__restrict writer) {
  constexpr uint8_t kCodeLengthNbits[19] = {
      4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 0, 0, 0,
  };
  constexpr uint8_t kCodeLengthOrder[19] = {
      16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
  };
  uint8_t max_dist_sym = can_use_up ? dist_up.sym : dist_left.sym;
  writer->Write(5, 29);           // HLIT: 286 lit/len codes
  writer->Write(5, max_dist_sym); // HDIST: max_dist_sym + 1 dist codes
  writer->Write(4, 15);           // HCLEN: all 19 code length codes
  for (size_t i = 0; i < 19; i++) {
    writer->Write(3, kCodeLengthNbits[kCodeLengthOrder[i]]);
  }
  for (size_t i = 0; i < 286; i++) {
    writer->Write(4, kBitReverseNibbleLookup[table.nbits[i]]);
  }
  for (uint8_t d = 0; d <= max_dist_sym; d++) {
    uint8_t l = (d == dist_left.sym || (can_use_up && d == dist_up.sym)) ? 1 : 0;
    writer->Write(4, kBitReverseNibbleLookup[l]);
  }
}

using NoopSimd = Simd<FPNGE_AVX2 ? 32 : 16>;

static FORCE_INLINE uint32_t NoopHadd(NoopSimd::Vec v) {
#if FPNGE_AVX2
  __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(v),
                              _mm256_extracti128_si256(v, 1));
#else
  __m128i sum = v;
#endif
  sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
  sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 4));
  return static_cast<uint32_t>(_mm_cvtsi128_si32(sum));
}

static FORCE_INLINE uint32_t NoopHaddS1(NoopSimd::Vec v) {
#if FPNGE_AVX2
  __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(v),
                              _mm256_extracti128_si256(v, 1));
#else
  __m128i sum = v;
#endif
  sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, 0x02));
  return static_cast<uint32_t>(_mm_cvtsi128_si32(sum));
}

// zlib-ng adler32_avx2 / SSSE3 dual-accumulator pattern: processes 2*VL bytes
// per iteration with [2*VL..1] weights, two independent vs2 accumulators, a
// single vs1_sum update per 2*VL shifted once at chunk end, and libdeflate /
// zlib-ng partial_hsum (NoopHaddS1) for psadbw-only vs1 lanes.
static FORCE_INLINE void Adler32RowZeroInit(const unsigned char *__restrict row,
                                            size_t len, uint32_t &r1_out,
                                            uint32_t &r2_out) {
  using S = NoopSimd;
  uint32_t s1 = 0;
  uint32_t s2 = 0;
  const auto vzero = S::setzero();
  const auto vones = S::set1_epi16(1);
#if FPNGE_AVX2
  const auto dot2v_hi = _mm256_setr_epi8(
      64, 63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49,
      48, 47, 46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33);
  const auto dot2v_lo = _mm256_setr_epi8(
      32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17,
      16, 15, 14, 13, 12, 11, 10,  9,  8,  7,  6,  5,  4,  3,  2,  1);
  constexpr int kShift2VL = 6;
  constexpr int kShift1VL = 5;
#else
  const auto dot2v_hi = _mm_setr_epi8(
      32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17);
  const auto dot2v_lo = _mm_setr_epi8(
      16, 15, 14, 13, 12, 11, 10,  9,  8,  7,  6,  5,  4,  3,  2,  1);
  constexpr int kShift2VL = 5;
  constexpr int kShift1VL = 4;
#endif
  size_t i = 0;
  while (i + S::kWidth <= len) {
    size_t blk_end = std::min(len & ~(S::kWidth - 1), i + 5504);
    auto vs1 = S::int2vec(s1);
    auto vs2 = S::int2vec(s2);
    auto vs2_0 = vzero;
    auto vs1_sum = vzero;
    for (; i + 2 * S::kWidth <= blk_end; i += 2 * S::kWidth) {
      auto v0 = S::loadu(row + i);
      auto v1 = S::loadu(row + i + S::kWidth);
      auto sad0 = S::sad_epu8(v0, vzero);
      auto sad1 = S::sad_epu8(v1, vzero);
      vs1_sum = S::add_epi32(vs1_sum, vs1);
      vs1 = S::add_epi32(vs1, S::add_epi32(sad0, sad1));
      vs2 = S::add_epi32(vs2, S::madd_epi16(S::maddubs_epi16(v0, dot2v_hi), vones));
      vs2_0 = S::add_epi32(vs2_0, S::madd_epi16(S::maddubs_epi16(v1, dot2v_lo), vones));
    }
    vs2 = S::add_epi32(S::add_epi32(vs2, vs2_0),
                       S::template slli_epi32<kShift2VL>(vs1_sum));
    if (i < blk_end) {
      auto v = S::loadu(row + i);
      vs2 = S::add_epi32(vs2, S::template slli_epi32<kShift1VL>(vs1));
      vs1 = S::add_epi32(vs1, S::sad_epu8(v, vzero));
      vs2 = S::add_epi32(vs2, S::madd_epi16(S::maddubs_epi16(v, dot2v_lo), vones));
      i += S::kWidth;
    }
    s1 = NoopHaddS1(vs1) % kAdler32Mod;
    s2 = NoopHadd(vs2) % kAdler32Mod;
  }
  for (; i < len; i++) {
    s1 += row[i];
    s2 += s1;
  }
  r1_out = s1 % kAdler32Mod;
  r2_out = s2 % kAdler32Mod;
}

#ifndef FPNGE_NO_THREADS
static void EncodeNoopStrip(size_t bytes_per_channel, size_t num_channels,
                            const void *data, size_t width, size_t row_stride,
                            size_t by0, size_t by1, unsigned char *strip_dst,
                            const struct FPNGEOptions *options, bool is_first,
                            bool is_last, size_t &out_len, uint32_t &out_s1,
                            uint32_t &out_s2, uint64_t &out_raw_len,
                            Crc32 &out_crc, size_t &out_crc_tail_off) {
  using S = NoopSimd;
  const size_t bpp = bytes_per_channel * num_channels;
  const size_t bytes_per_line = bpp * width;
  const size_t bh = by1 - by0;
  out_raw_len = static_cast<uint64_t>(bh) * (bytes_per_line + 1);
  const bool need_swap =
      ((FPNGEColorChannelOrder)options->channel_order == FPNGE_ORDER_BGR &&
       num_channels > 2);
  const bool can_use_up = (bh > 1 && bytes_per_line + 1 <= 32768);
  const size_t dist_up_val = bytes_per_line + 1;
  const NoopDistCode dist_left = MakeNoopDist(bpp, 0);
  const NoopDistCode dist_up =
      can_use_up ? MakeNoopDist(dist_up_val, 1) : dist_left;
  const size_t min_up_tail = (dist_up.nbits <= 6) ? 3 : 4;

  std::vector<unsigned char> swap_buf;
  if (need_swap) {
    swap_buf.resize(bytes_per_line * 2 + S::kWidth);
  }
  auto get_row = [&](size_t y, size_t slot) -> const unsigned char * {
    const unsigned char *in_row =
        static_cast<const unsigned char *>(data) + row_stride * y;
    if (!need_swap) return in_row;
    unsigned char *dst = swap_buf.data() + slot * bytes_per_line;
    CopyRow(dst, in_row, num_channels, bytes_per_channel,
            (FPNGEColorChannelOrder)options->channel_order, width);
    return dst;
  };
  auto count_run_syms = [](size_t run, uint64_t counts[286]) {
    while (run >= 261) { counts[285]++; run -= 258; }
    if (run > 258) { counts[284]++; counts[257]++; }
    else if (run >= 3) {
      for (size_t j = 28;; j--) {
        if (run >= kLZ77Base[j]) { counts[257 + j]++; break; }
        if (j == 0) break;
      }
    }
  };

  uint64_t counts[286];
  for (size_t i = 0; i < 286; i++) counts[i] = 1;
  if (bh > 0) {
    size_t step = std::max<size_t>(1, bh / 32);
    for (size_t y = by0; y < by1; y += step) {
      const unsigned char *row = get_row(y, 0);
      const unsigned char *prev =
          (y > by0 && can_use_up) ? get_row(y - 1, 1) : nullptr;
      counts[0]++;
      size_t up_run = 0, left_run = 0, i = 0;
      const size_t full_end = bytes_per_line & ~(S::kWidth - 1);
      for (; i < full_end; i += S::kWidth) {
        auto v = S::loadu(row + i);
        uint32_t eq_up = 0;
        if (prev) {
          eq_up = S::movemask_epi8(S::cmpeq_epi8(v, S::loadu(prev + i)));
          if (eq_up == S::kMask) {
            if (left_run) { count_run_syms(left_run, counts); left_run = 0; }
            up_run += S::kWidth;
            continue;
          }
        }
        uint32_t eq_left = 0;
        if (i >= bpp) {
          eq_left = S::movemask_epi8(S::cmpeq_epi8(v, S::loadu(row + i - bpp)));
          if (eq_left == S::kMask) {
            if (up_run) { count_run_syms(up_run, counts); up_run = 0; }
            left_run += S::kWidth;
            continue;
          }
        }
        size_t start = 0;
        if (up_run) {
          size_t lead = (eq_up & 1u) ? Ctz32((~eq_up) & S::kMask) : 0;
          count_run_syms(up_run + lead, counts);
          up_run = 0;
          start = lead;
        } else if (left_run) {
          size_t lead = (i >= bpp && (eq_left & 1u)) ? Ctz32((~eq_left) & S::kMask) : 0;
          count_run_syms(left_run + lead, counts);
          left_run = 0;
          start = lead;
        }
        size_t avail = S::kWidth - start;
        size_t t_up = prev ? std::min<size_t>(avail, ClzSimd(~eq_up)) : 0;
        size_t t_left = (i >= bpp) ? std::min<size_t>(avail, ClzSimd(~eq_left)) : 0;
        size_t lit_end = S::kWidth;
        if (t_up >= min_up_tail && t_up >= t_left) {
          lit_end = S::kWidth - t_up; up_run = t_up;
        } else if (t_left >= 3) {
          lit_end = S::kWidth - t_left; left_run = t_left;
        }
        for (size_t k = start; k < lit_end; k++) counts[row[i + k]]++;
      }
      if (up_run) count_run_syms(up_run, counts);
      if (left_run) count_run_syms(left_run, counts);
      for (; i < bytes_per_line; i++) counts[row[i]]++;
    }
  }

  NoopHuffmanTable table;
  table.Build(counts);

  uint64_t est_bits = 0, sampled_bytes = 0, match_syms = 0;
  for (size_t s = 0; s < 256; s++) {
    uint64_t c = counts[s] - 1;
    sampled_bytes += c;
    est_bits += c * table.nbits[s];
  }
  for (size_t s = 257; s < 286; s++) match_syms += (counts[s] - 1);

  BitWriter writer;
  writer.out = strip_dst;
  unsigned char *chunk_length_pos = writer.out;
  writer.out += 4;
  unsigned char *crc_pos = writer.out;
  writer.Write(32, 0x54414449); // IDAT
  if (is_first) {
    writer.Write(8, 0x78);
    writer.Write(8, 0x01);
  }

  Crc32 crc;
  uint32_t s1 = is_first ? 1 : 0;
  uint32_t s2 = 0;

  if (bh > 0 && sampled_bytes > 0 && match_syms * 64 < sampled_bytes &&
      est_bits * 100 >= sampled_bytes * 790) {
    unsigned char *dst = writer.out;
    uint64_t rem_total = out_raw_len;
    uint32_t blk_rem = 0;
    auto start_block = [&]() {
      uint32_t blen = rem_total > 65535 ? 65535u : static_cast<uint32_t>(rem_total);
      uint8_t bfinal = (is_last && rem_total <= 65535) ? 1u : 0u;
      dst[0] = bfinal;
      dst[1] = static_cast<uint8_t>(blen & 0xFF);
      dst[2] = static_cast<uint8_t>(blen >> 8);
      uint16_t nlen = static_cast<uint16_t>(~blen);
      dst[3] = static_cast<uint8_t>(nlen & 0xFF);
      dst[4] = static_cast<uint8_t>(nlen >> 8);
      dst += 5;
      blk_rem = blen;
      rem_total -= blen;
    };
    auto emit_raw = [&](const unsigned char *p, size_t n) {
      while (n > 0) {
        if (blk_rem == 0) start_block();
        size_t take = n < blk_rem ? n : blk_rem;
        memcpy(dst, p, take);
        dst += take; p += take; n -= take;
        blk_rem -= static_cast<uint32_t>(take);
      }
    };
    const unsigned char zero_byte = 0;
    for (size_t y = by0; y < by1; y++) {
      const unsigned char *row = get_row(y, 0);
      emit_raw(&zero_byte, 1);
      emit_raw(row, bytes_per_line);
      uint32_t r1, r2;
      Adler32RowZeroInit(row, bytes_per_line, r1, r2);
      s2 = static_cast<uint32_t>(
          (s2 + static_cast<uint64_t>(bytes_per_line + 1) * s1 + r2) % kAdler32Mod);
      s1 = (s1 + r1) % kAdler32Mod;
      if (dst - crc_pos >= 8192) {
        crc_pos += crc.update(crc_pos, static_cast<size_t>(dst - crc_pos));
      }
    }
    writer.out = dst;
  } else {
    writer.Write(3, is_last ? 0b101 : 0b100);
    WriteNoopHuffmanCode(table, dist_left, dist_up, can_use_up, &writer);
    unsigned char *__restrict dst = writer.out;
    uint64_t bitbuf = writer.buffer;
    size_t bitcnt = writer.bits_in_buffer;
    {
      memcpy(dst, &bitbuf, 8);
      dst += (bitcnt >> 3);
      bitbuf >>= (bitcnt & ~size_t(7));
      bitcnt &= 7;
    }
    const uint16_t *__restrict code_tbl = table.code;
    const uint8_t *__restrict nbits_tbl = table.nbits;
    const uint32_t *__restrict len_bits_tbl = table.len_bits;
    const uint8_t *__restrict len_nbits_tbl = table.len_nbits;
    auto flush_bytes = [&]() FORCE_INLINE_LAMBDA {
      memcpy(dst, &bitbuf, 8);
      dst += (bitcnt >> 3);
      bitbuf >>= (bitcnt & ~size_t(7));
      bitcnt &= 7;
    };
    auto emit_lit1 = [&](uint8_t sym) FORCE_INLINE_LAMBDA {
      bitbuf |= static_cast<uint64_t>(code_tbl[sym]) << bitcnt;
      bitcnt += nbits_tbl[sym];
      flush_bytes();
    };
    auto emit_lits = [&](const unsigned char *__restrict p,
                         size_t n) FORCE_INLINE_LAMBDA {
      size_t k = 0;
      for (; k + 4 <= n; k += 4) {
        uint32_t n0 = nbits_tbl[p[k]], n1 = nbits_tbl[p[k + 1]];
        uint32_t n2 = nbits_tbl[p[k + 2]], n3 = nbits_tbl[p[k + 3]];
        size_t s0 = bitcnt, s1b = s0 + n0, s2b = s1b + n1, s3b = s2b + n2;
        bitbuf |= (static_cast<uint64_t>(code_tbl[p[k]]) << s0) |
                  (static_cast<uint64_t>(code_tbl[p[k + 1]]) << s1b) |
                  (static_cast<uint64_t>(code_tbl[p[k + 2]]) << s2b) |
                  (static_cast<uint64_t>(code_tbl[p[k + 3]]) << s3b);
        bitcnt = s3b + n3;
        flush_bytes();
      }
      for (; k < n; k++) {
        bitbuf |= static_cast<uint64_t>(code_tbl[p[k]]) << bitcnt;
        bitcnt += nbits_tbl[p[k]];
      }
      flush_bytes();
    };
    auto emit_match = [&](size_t len, const NoopDistCode &dc) FORCE_INLINE_LAMBDA {
      uint64_t m = static_cast<uint64_t>(len_bits_tbl[len]) |
                   (static_cast<uint64_t>(dc.bits) << len_nbits_tbl[len]);
      bitbuf |= m << bitcnt;
      bitcnt += static_cast<size_t>(len_nbits_tbl[len]) + dc.nbits;
      flush_bytes();
    };
    auto flush_run = [&](size_t &run, const NoopDistCode &dc) FORCE_INLINE_LAMBDA {
      uint64_t m258 = static_cast<uint64_t>(len_bits_tbl[258]) |
                      (static_cast<uint64_t>(dc.bits) << len_nbits_tbl[258]);
      size_t n258 = static_cast<size_t>(len_nbits_tbl[258]) + dc.nbits;
      while (run >= 261) {
        bitbuf |= m258 << bitcnt;
        bitcnt += n258;
        flush_bytes();
        run -= 258;
      }
      if (run > 258) { emit_match(run - 3, dc); emit_match(3, dc); }
      else if (run >= 3) { emit_match(run, dc); }
      run = 0;
    };

    uint32_t prev_r1 = 0, prev_r2 = 0;
    size_t up_run = 0;
    const size_t full_end = bytes_per_line & ~(S::kWidth - 1);
    for (size_t y = by0; y < by1; y++) {
      const unsigned char *row = get_row(y, y & 1);
      const unsigned char *prev =
          (y > by0 && can_use_up)
              ? (need_swap ? (swap_buf.data() + ((y - 1) & 1) * bytes_per_line)
                           : (row - row_stride))
              : nullptr;
      if (prev && up_run > 0) { up_run += 1; } else { emit_lit1(0); }
      size_t left_run = 0;
      bool all_up = (prev != nullptr);
      size_t i = 0;
      for (; i < full_end; i += S::kWidth) {
        if (prev && up_run >= S::kWidth) {
          while (i + 2 * S::kWidth <= full_end) {
            auto c0 = S::cmpeq_epi8(S::loadu(row + i), S::loadu(prev + i));
            auto c1 = S::cmpeq_epi8(S::loadu(row + i + S::kWidth),
                                    S::loadu(prev + i + S::kWidth));
            if (S::movemask_epi8(S::bit_and(c0, c1)) == S::kMask) {
              up_run += 2 * S::kWidth; i += 2 * S::kWidth;
            } else break;
          }
          if (i >= full_end) break;
        }
        auto v = S::loadu(row + i);
        uint32_t eq_up = 0;
        if (prev) {
          eq_up = S::movemask_epi8(S::cmpeq_epi8(v, S::loadu(prev + i)));
          if (eq_up == S::kMask) {
            if (left_run) flush_run(left_run, dist_left);
            up_run += S::kWidth;
            continue;
          }
          all_up = false;
        }
        uint32_t eq_left = 0;
        if (i >= bpp) {
          eq_left = S::movemask_epi8(S::cmpeq_epi8(v, S::loadu(row + i - bpp)));
          if (eq_left == S::kMask) {
            if (up_run) flush_run(up_run, dist_up);
            left_run += S::kWidth;
            continue;
          }
        }
        size_t start = 0;
        if (up_run) {
          size_t lead = (eq_up & 1u) ? Ctz32((~eq_up) & S::kMask) : 0;
          up_run += lead; flush_run(up_run, dist_up); start = lead;
        } else if (left_run) {
          size_t lead = (i >= bpp && (eq_left & 1u)) ? Ctz32((~eq_left) & S::kMask) : 0;
          left_run += lead; flush_run(left_run, dist_left); start = lead;
        }
        constexpr uint32_t kTop3Mask = S::kWidth == 32 ? 0xE0000000u : 0xE000u;
        size_t avail = S::kWidth - start;
        size_t t_up = (prev && (eq_up & kTop3Mask) == kTop3Mask)
                          ? std::min<size_t>(avail, ClzSimd(~eq_up)) : 0;
        size_t t_left = (i >= bpp && (eq_left & kTop3Mask) == kTop3Mask)
                            ? std::min<size_t>(avail, ClzSimd(~eq_left)) : 0;
        size_t lit_end = S::kWidth;
        if (t_up >= min_up_tail && t_up >= t_left) {
          lit_end = S::kWidth - t_up; up_run = t_up;
        } else if (t_left >= 3) {
          lit_end = S::kWidth - t_left; left_run = t_left;
        }
        if (lit_end > start) emit_lits(row + i + start, lit_end - start);
      }
      if (i < bytes_per_line) {
        if (up_run && prev) {
          while (i < bytes_per_line && row[i] == prev[i]) { up_run++; i++; }
          if (i < bytes_per_line) { all_up = false; flush_run(up_run, dist_up); }
        } else if (left_run) {
          while (i < bytes_per_line && i >= bpp && row[i] == row[i - bpp]) { left_run++; i++; }
          flush_run(left_run, dist_left);
        }
        if (i < bytes_per_line) {
          if (prev && memcmp(row + i, prev + i, bytes_per_line - i) != 0) all_up = false;
          emit_lits(row + i, bytes_per_line - i);
        }
      }
      if (left_run) flush_run(left_run, dist_left);
      uint32_t r1, r2;
      if (all_up) { r1 = prev_r1; r2 = prev_r2; }
      else { Adler32RowZeroInit(row, bytes_per_line, r1, r2); prev_r1 = r1; prev_r2 = r2; }
      s2 = static_cast<uint32_t>(
          (s2 + static_cast<uint64_t>(bytes_per_line + 1) * s1 + r2) % kAdler32Mod);
      s1 = (s1 + r1) % kAdler32Mod;
      if (dst - crc_pos >= 8192) {
        crc_pos += crc.update(crc_pos, static_cast<size_t>(dst - crc_pos));
      }
    }
    if (up_run) flush_run(up_run, dist_up);
    bitbuf |= static_cast<uint64_t>(code_tbl[256]) << bitcnt;
    bitcnt += nbits_tbl[256];
    flush_bytes();
    writer.out = dst;
    writer.buffer = bitbuf;
    writer.bits_in_buffer = static_cast<uint32_t>(bitcnt);
    if (!is_last) {
      writer.Write(3, 0b000); // Z_SYNC_FLUSH empty stored block
      writer.ZeroPadToByte();
      writer.Write(32, 0xFFFF0000u);
    } else {
      writer.ZeroPadToByte();
    }
  }

  out_s1 = s1 % kAdler32Mod;
  out_s2 = s2 % kAdler32Mod;
  if (!is_last) {
    size_t data_len = static_cast<size_t>(writer.out - chunk_length_pos - 8);
    chunk_length_pos[0] = data_len >> 24;
    chunk_length_pos[1] = (data_len >> 16) & 0xFF;
    chunk_length_pos[2] = (data_len >> 8) & 0xFF;
    chunk_length_pos[3] = data_len & 0xFF;
    uint32_t fcrc = crc.update_final(crc_pos, static_cast<size_t>(writer.out - crc_pos));
    AppendBE32(fcrc, &writer);
    out_len = static_cast<size_t>(writer.out - strip_dst);
    out_crc_tail_off = 0;
  } else {
    crc_pos += crc.update(crc_pos, static_cast<size_t>(writer.out - crc_pos));
    out_crc = crc;
    out_crc_tail_off = static_cast<size_t>(crc_pos - strip_dst);
    out_len = static_cast<size_t>(writer.out - strip_dst);
  }
}
#endif // !FPNGE_NO_THREADS

static size_t EncodeNoopSIMD(size_t bytes_per_channel, size_t num_channels,
                             const void *data, size_t width, size_t row_stride,
                             size_t height, void *output,
                             const struct FPNGEOptions *options) {
  using S = NoopSimd;
  const size_t bpp = bytes_per_channel * num_channels;
  const size_t bytes_per_line = bpp * width;
  const bool need_swap =
      ((FPNGEColorChannelOrder)options->channel_order == FPNGE_ORDER_BGR &&
       num_channels > 2);
  const bool can_use_up = (height > 1 && bytes_per_line + 1 <= 32768);
  const size_t dist_up_val = bytes_per_line + 1;
  const NoopDistCode dist_left = MakeNoopDist(bpp, 0);
  const NoopDistCode dist_up =
      can_use_up ? MakeNoopDist(dist_up_val, 1) : dist_left;
  // Minimum trailing match length worth starting an LZ77 run.
  const size_t min_up_tail = (dist_up.nbits <= 6) ? 3 : 4;

  std::vector<unsigned char> swap_buf;
  if (need_swap) {
    swap_buf.resize(bytes_per_line * 2 + S::kWidth);
  }
  auto get_row = [&](size_t y, size_t slot) -> const unsigned char * {
    const unsigned char *in_row =
        static_cast<const unsigned char *>(data) + row_stride * y;
    if (!need_swap) return in_row;
    unsigned char *dst = swap_buf.data() + slot * bytes_per_line;
    CopyRow(dst, in_row, num_channels, bytes_per_channel,
            (FPNGEColorChannelOrder)options->channel_order, width);
    return dst;
  };

  // Helper to scan a row for dual-distance RLE matches + literal spans.
  auto count_run_syms = [](size_t run, uint64_t counts[286]) {
    while (run >= 261) {
      counts[285]++;
      run -= 258;
    }
    if (run > 258) {
      counts[284]++; // 256 or 257
      counts[257]++; // 3
    } else if (run >= 3) {
      for (size_t j = 28;; j--) {
        if (run >= kLZ77Base[j]) {
          counts[257 + j]++;
          break;
        }
        if (j == 0) break;
      }
    }
  };

#ifndef FPNGE_NO_THREADS
  const uint64_t raw_bytes_noop = static_cast<uint64_t>(bytes_per_line) * height;
  const size_t max_t_noop = FPNGEGetNumThreads();
  if (max_t_noop > 1 && height >= 64 && raw_bytes_noop >= 256 * 1024 &&
      options->num_additional_chunks == 0) {
    size_t T = std::min<size_t>(
        max_t_noop,
        std::min<size_t>(height / 32,
                         static_cast<size_t>(raw_bytes_noop / (128 * 1024))));
    if (T >= 2) {
      unsigned char *out_start = static_cast<unsigned char *>(output);
      BitWriter hdr;
      hdr.out = out_start;
      WriteHeader(width, height, bytes_per_channel, num_channels,
                  options->cicp_colorspace, options->additional_chunks,
                  options->num_additional_chunks, &hdr);
      unsigned char *header_end = hdr.out;
      const size_t slice_row = 2 * bytes_per_line + 1;
      unsigned char *strip_ptrs[16];
      size_t strip_lens[16] = {};
      uint32_t strip_s1[16] = {}, strip_s2[16] = {};
      uint64_t strip_raw[16] = {};
      Crc32 strip_crc[16];
      size_t strip_crc_tail[16] = {};
      for (size_t t = 0; t < T; t++) {
        size_t by0 = height * t / T;
        strip_ptrs[t] = header_end + by0 * slice_row;
      }
      FpngeThreadPool::Instance().Run(T, [&](size_t t) {
        size_t by0 = height * t / T;
        size_t by1 = height * (t + 1) / T;
        EncodeNoopStrip(bytes_per_channel, num_channels, data, width, row_stride,
                        by0, by1, strip_ptrs[t], options, t == 0, t + 1 == T,
                        strip_lens[t], strip_s1[t], strip_s2[t], strip_raw[t],
                        strip_crc[t], strip_crc_tail[t]);
      });
      uint32_t s1 = strip_s1[0], s2 = strip_s2[0];
      for (size_t t = 1; t < T; t++) {
        uint32_t rem = static_cast<uint32_t>(strip_raw[t] % kAdler32Mod);
        s2 = static_cast<uint32_t>(
            (s2 + static_cast<uint64_t>(rem) * s1 + strip_s2[t]) % kAdler32Mod);
        s1 = (s1 + strip_s1[t]) % kAdler32Mod;
      }
      unsigned char *last_p = strip_ptrs[T - 1];
      BitWriter lw;
      lw.out = last_p + strip_lens[T - 1];
      AppendBE32((s2 << 16) | s1, &lw);
      size_t last_data_len = static_cast<size_t>(lw.out - last_p - 8);
      last_p[0] = last_data_len >> 24;
      last_p[1] = (last_data_len >> 16) & 0xFF;
      last_p[2] = (last_data_len >> 8) & 0xFF;
      last_p[3] = last_data_len & 0xFF;
      unsigned char *last_cpos = last_p + strip_crc_tail[T - 1];
      uint32_t fcrc = strip_crc[T - 1].update_final(
          last_cpos, static_cast<size_t>(lw.out - last_cpos));
      AppendBE32(fcrc, &lw);
      strip_lens[T - 1] = static_cast<size_t>(lw.out - last_p);
      unsigned char *dst = header_end + strip_lens[0];
      for (size_t t = 1; t < T; t++) {
        memmove(dst, strip_ptrs[t], strip_lens[t]);
        dst += strip_lens[t];
      }
      BitWriter endw;
      endw.out = dst;
      endw.Write(32, 0);
      endw.Write(32, 0x444e4549);
      endw.Write(32, 0x826042ae);
      return static_cast<size_t>(endw.out - out_start);
    }
  }
#endif // !FPNGE_NO_THREADS

  // Pass 1: Sample up to 64 evenly-spaced rows to build unrestricted Huffman.
  uint64_t counts[286];
  for (size_t i = 0; i < 286; i++) counts[i] = 1;
  if (height > 0) {
    size_t step = std::max<size_t>(1, height / 64);
    for (size_t y = 0; y < height; y += step) {
      const unsigned char *row = get_row(y, 0);
      const unsigned char *prev =
          (y > 0 && can_use_up) ? get_row(y - 1, 1) : nullptr;
      counts[0]++; // filter byte
      size_t up_run = 0;
      size_t left_run = 0;
      size_t i = 0;
      const size_t full_end = bytes_per_line & ~(S::kWidth - 1);
      for (; i < full_end; i += S::kWidth) {
        auto v = S::loadu(row + i);
        uint32_t eq_up = 0;
        if (prev) {
          eq_up = S::movemask_epi8(S::cmpeq_epi8(v, S::loadu(prev + i)));
          if (eq_up == S::kMask) {
            if (left_run) {
              count_run_syms(left_run, counts);
              left_run = 0;
            }
            up_run += S::kWidth;
            continue;
          }
        }
        uint32_t eq_left = 0;
        if (i >= bpp) {
          eq_left = S::movemask_epi8(S::cmpeq_epi8(v, S::loadu(row + i - bpp)));
          if (eq_left == S::kMask) {
            if (up_run) {
              count_run_syms(up_run, counts);
              up_run = 0;
            }
            left_run += S::kWidth;
            continue;
          }
        }
        size_t start = 0;
        if (up_run) {
          size_t lead = (eq_up & 1u) ? Ctz32((~eq_up) & S::kMask) : 0;
          count_run_syms(up_run + lead, counts);
          up_run = 0;
          start = lead;
        } else if (left_run) {
          size_t lead =
              (i >= bpp && (eq_left & 1u)) ? Ctz32((~eq_left) & S::kMask) : 0;
          count_run_syms(left_run + lead, counts);
          left_run = 0;
          start = lead;
        }
        size_t avail = S::kWidth - start;
        size_t t_up = prev ? std::min<size_t>(avail, ClzSimd(~eq_up)) : 0;
        size_t t_left =
            (i >= bpp) ? std::min<size_t>(avail, ClzSimd(~eq_left)) : 0;
        size_t lit_end = S::kWidth;
        if (t_up >= min_up_tail && t_up >= t_left) {
          lit_end = S::kWidth - t_up;
          up_run = t_up;
        } else if (t_left >= 3) {
          lit_end = S::kWidth - t_left;
          left_run = t_left;
        }
        for (size_t k = start; k < lit_end; k++) {
          counts[row[i + k]]++;
        }
      }
      if (up_run) {
        count_run_syms(up_run, counts);
        up_run = 0;
      }
      if (left_run) {
        count_run_syms(left_run, counts);
        left_run = 0;
      }
      for (; i < bytes_per_line; i++) counts[row[i]]++;
    }
  }

  NoopHuffmanTable table;
  table.Build(counts);

  // Auto-fallback to uncompressed stored DEFLATE blocks (BTYPE=00) when Pass-1
  // sampling indicates incompressible high-entropy data (>= 7.90 bits/byte).
  uint64_t est_bits = 0;
  uint64_t sampled_bytes = 0;
  for (size_t s = 0; s < 256; s++) {
    uint64_t c = counts[s] - 1;
    sampled_bytes += c;
    est_bits += c * table.nbits[s];
  }
  uint64_t match_syms = 0;
  for (size_t s = 257; s < 286; s++) {
    match_syms += (counts[s] - 1);
  }
  if (height > 0 && sampled_bytes > 0 && match_syms * 64 < sampled_bytes &&
      est_bits * 100 >= sampled_bytes * 790) {
    unsigned char *out_start = static_cast<unsigned char *>(output);
    BitWriter writer;
    writer.out = out_start;
    WriteHeader(width, height, bytes_per_channel, num_channels,
                options->cicp_colorspace, options->additional_chunks,
                options->num_additional_chunks, &writer);
    unsigned char *chunk_length_pos = writer.out;
    writer.out += 4;
    unsigned char *crc_pos = writer.out;
    writer.Write(32, 0x54414449); // IDAT
    writer.Write(8, 0x78);
    writer.Write(8, 0x01);

    unsigned char *dst = writer.out;
    Crc32 crc;
    uint32_t s1 = 1, s2 = 0;
    const uint64_t total_raw =
        static_cast<uint64_t>(height) * (bytes_per_line + 1);
    uint64_t rem_total = total_raw;
    uint32_t blk_rem = 0;

    auto start_block = [&]() {
      uint32_t blen =
          rem_total > 65535 ? 65535u : static_cast<uint32_t>(rem_total);
      uint8_t bfinal = (rem_total <= 65535) ? 1u : 0u;
      dst[0] = bfinal;
      dst[1] = static_cast<uint8_t>(blen & 0xFF);
      dst[2] = static_cast<uint8_t>(blen >> 8);
      uint16_t nlen = static_cast<uint16_t>(~blen);
      dst[3] = static_cast<uint8_t>(nlen & 0xFF);
      dst[4] = static_cast<uint8_t>(nlen >> 8);
      dst += 5;
      blk_rem = blen;
      rem_total -= blen;
    };
    auto emit_raw = [&](const unsigned char *p, size_t n) {
      while (n > 0) {
        if (blk_rem == 0) start_block();
        size_t take = n < blk_rem ? n : blk_rem;
        memcpy(dst, p, take);
        dst += take;
        p += take;
        n -= take;
        blk_rem -= static_cast<uint32_t>(take);
      }
    };

    const unsigned char zero_byte = 0;
    for (size_t y = 0; y < height; y++) {
      const unsigned char *row = get_row(y, 0);
      emit_raw(&zero_byte, 1);
      emit_raw(row, bytes_per_line);
      uint32_t r1, r2;
      Adler32RowZeroInit(row, bytes_per_line, r1, r2);
      s2 = static_cast<uint32_t>(
          (s2 + static_cast<uint64_t>(bytes_per_line + 1) * s1 + r2) %
          kAdler32Mod);
      s1 = (s1 + r1) % kAdler32Mod;
      if (dst - crc_pos >= 8192) {
        crc_pos += crc.update(crc_pos, static_cast<size_t>(dst - crc_pos));
      }
    }
    writer.out = dst;
    uint32_t adler32 = (s2 << 16) | s1;
    AppendBE32(adler32, &writer);
    size_t data_len = static_cast<size_t>(writer.out - chunk_length_pos - 8);
    chunk_length_pos[0] = data_len >> 24;
    chunk_length_pos[1] = (data_len >> 16) & 0xFF;
    chunk_length_pos[2] = (data_len >> 8) & 0xFF;
    chunk_length_pos[3] = data_len & 0xFF;
    auto final_crc =
        crc.update_final(crc_pos, static_cast<size_t>(writer.out - crc_pos));
    AppendBE32(final_crc, &writer);
    writer.Write(32, 0);
    writer.Write(32, 0x444e4549);
    writer.Write(32, 0x826042ae);
    return static_cast<size_t>(writer.out - out_start);
  }

  unsigned char *out_start = static_cast<unsigned char *>(output);
  BitWriter writer;
  writer.out = out_start;

  WriteHeader(width, height, bytes_per_channel, num_channels,
              options->cicp_colorspace, options->additional_chunks,
              options->num_additional_chunks, &writer);

  assert(writer.bits_in_buffer == 0);
  unsigned char *chunk_length_pos = writer.out;
  writer.out += 4;
  unsigned char *crc_pos = writer.out;
  writer.Write(32, 0x54414449); // IDAT
  // Standard 32 KiB window zlib header (CMF=0x78, FLG=0x01; 0x7801 % 31 == 0)
  writer.Write(8, 0x78);
  writer.Write(8, 0x01);

  // Single dynamic Huffman block
  writer.Write(3, 0b101);
  WriteNoopHuffmanCode(table, dist_left, dist_up, can_use_up, &writer);

  // Pull BitWriter state into local registers for branchless 64-bit flushing.
  unsigned char *__restrict dst = writer.out;
  uint64_t bitbuf = writer.buffer;
  size_t bitcnt = writer.bits_in_buffer;
  {
    memcpy(dst, &bitbuf, 8);
    dst += (bitcnt >> 3);
    bitbuf >>= (bitcnt & ~size_t(7));
    bitcnt &= 7;
  }

  const uint16_t *__restrict code_tbl = table.code;
  const uint8_t *__restrict nbits_tbl = table.nbits;
  const uint32_t *__restrict len_bits_tbl = table.len_bits;
  const uint8_t *__restrict len_nbits_tbl = table.len_nbits;

  auto flush_bytes = [&]() FORCE_INLINE_LAMBDA {
    memcpy(dst, &bitbuf, 8);
    dst += (bitcnt >> 3);
    bitbuf >>= (bitcnt & ~size_t(7));
    bitcnt &= 7;
  };

  auto emit_lit1 = [&](uint8_t sym) FORCE_INLINE_LAMBDA {
    bitbuf |= static_cast<uint64_t>(code_tbl[sym]) << bitcnt;
    bitcnt += nbits_tbl[sym];
    flush_bytes();
  };

  // Branchless 4-byte literal emitter: bitcnt <= 7 + 4*14 = 63 < 64 always!
  auto emit_lits = [&](const unsigned char *__restrict p,
                       size_t n) FORCE_INLINE_LAMBDA {
    size_t k = 0;
    for (; k + 4 <= n; k += 4) {
      uint32_t n0 = nbits_tbl[p[k]];
      uint32_t n1 = nbits_tbl[p[k + 1]];
      uint32_t n2 = nbits_tbl[p[k + 2]];
      uint32_t n3 = nbits_tbl[p[k + 3]];
      size_t s0 = bitcnt;
      size_t s1 = s0 + n0;
      size_t s2 = s1 + n1;
      size_t s3 = s2 + n2;
      bitbuf |= (static_cast<uint64_t>(code_tbl[p[k]]) << s0) |
                (static_cast<uint64_t>(code_tbl[p[k + 1]]) << s1) |
                (static_cast<uint64_t>(code_tbl[p[k + 2]]) << s2) |
                (static_cast<uint64_t>(code_tbl[p[k + 3]]) << s3);
      bitcnt = s3 + n3;
      flush_bytes();
    }
    for (; k < n; k++) {
      bitbuf |= static_cast<uint64_t>(code_tbl[p[k]]) << bitcnt;
      bitcnt += nbits_tbl[p[k]];
    }
    flush_bytes();
  };

  auto emit_match = [&](size_t len,
                        const NoopDistCode &dc) FORCE_INLINE_LAMBDA {
    uint64_t m = static_cast<uint64_t>(len_bits_tbl[len]) |
                 (static_cast<uint64_t>(dc.bits) << len_nbits_tbl[len]);
    bitbuf |= m << bitcnt;
    bitcnt += static_cast<size_t>(len_nbits_tbl[len]) + dc.nbits;
    flush_bytes();
  };

  auto flush_run = [&](size_t &run,
                       const NoopDistCode &dc) FORCE_INLINE_LAMBDA {
    uint64_t m258 = static_cast<uint64_t>(len_bits_tbl[258]) |
                    (static_cast<uint64_t>(dc.bits) << len_nbits_tbl[258]);
    size_t n258 = static_cast<size_t>(len_nbits_tbl[258]) + dc.nbits;
    while (run >= 261) {
      bitbuf |= m258 << bitcnt;
      bitcnt += n258;
      flush_bytes();
      run -= 258;
    }
    if (run > 258) {
      emit_match(run - 3, dc);
      emit_match(3, dc);
    } else if (run >= 3) {
      emit_match(run, dc);
    }
    run = 0;
  };

  Crc32 crc;
  uint32_t s1 = 1;
  uint32_t s2 = 0;
  uint32_t prev_r1 = 0;
  uint32_t prev_r2 = 0;
  size_t up_run = 0;

  const size_t full_end = bytes_per_line & ~(S::kWidth - 1);

  for (size_t y = 0; y < height; y++) {
    const unsigned char *row = get_row(y, y & 1);
    const unsigned char *prev =
        (y > 0 && can_use_up)
            ? (need_swap ? (swap_buf.data() + ((y - 1) & 1) * bytes_per_line)
                         : (row - row_stride))
            : nullptr;

    // Filter byte 0x00 at start of row.
    if (prev && up_run > 0) {
      up_run += 1;
    } else {
      emit_lit1(0);
    }

    size_t left_run = 0;
    bool all_up = (prev != nullptr);
    size_t i = 0;

    for (; i < full_end; i += S::kWidth) {
      if (prev && up_run >= S::kWidth) {
        while (i + 2 * S::kWidth <= full_end) {
          auto c0 = S::cmpeq_epi8(S::loadu(row + i), S::loadu(prev + i));
          auto c1 = S::cmpeq_epi8(S::loadu(row + i + S::kWidth),
                                  S::loadu(prev + i + S::kWidth));
          if (S::movemask_epi8(S::bit_and(c0, c1)) == S::kMask) {
            up_run += 2 * S::kWidth;
            i += 2 * S::kWidth;
          } else {
            break;
          }
        }
        if (i >= full_end) break;
      }
      auto v = S::loadu(row + i);
      uint32_t eq_up = 0;
      if (prev) {
        eq_up = S::movemask_epi8(S::cmpeq_epi8(v, S::loadu(prev + i)));
        if (eq_up == S::kMask) {
          if (left_run) flush_run(left_run, dist_left);
          up_run += S::kWidth;
          continue;
        }
        all_up = false;
      }
      uint32_t eq_left = 0;
      if (i >= bpp) {
        eq_left = S::movemask_epi8(S::cmpeq_epi8(v, S::loadu(row + i - bpp)));
        if (eq_left == S::kMask) {
          if (up_run) flush_run(up_run, dist_up);
          left_run += S::kWidth;
          continue;
        }
      }

      size_t start = 0;
      if (up_run) {
        size_t lead = (eq_up & 1u) ? Ctz32((~eq_up) & S::kMask) : 0;
        up_run += lead;
        flush_run(up_run, dist_up);
        start = lead;
      } else if (left_run) {
        size_t lead =
            (i >= bpp && (eq_left & 1u)) ? Ctz32((~eq_left) & S::kMask) : 0;
        left_run += lead;
        flush_run(left_run, dist_left);
        start = lead;
      }

      constexpr uint32_t kTop3Mask = S::kWidth == 32 ? 0xE0000000u : 0xE000u;
      size_t avail = S::kWidth - start;
      size_t t_up = (prev && (eq_up & kTop3Mask) == kTop3Mask)
                        ? std::min<size_t>(avail, ClzSimd(~eq_up))
                        : 0;
      size_t t_left = (i >= bpp && (eq_left & kTop3Mask) == kTop3Mask)
                          ? std::min<size_t>(avail, ClzSimd(~eq_left))
                          : 0;
      size_t lit_end = S::kWidth;
      if (t_up >= min_up_tail && t_up >= t_left) {
        lit_end = S::kWidth - t_up;
        up_run = t_up;
      } else if (t_left >= 3) {
        lit_end = S::kWidth - t_left;
        left_run = t_left;
      }
      if (lit_end > start) {
        emit_lits(row + i + start, lit_end - start);
      }
    }

    // Scalar tail of row (bytes_per_line % S::kWidth)
    if (i < bytes_per_line) {
      if (up_run && prev) {
        while (i < bytes_per_line && row[i] == prev[i]) {
          up_run++;
          i++;
        }
        if (i < bytes_per_line) {
          all_up = false;
          flush_run(up_run, dist_up);
        }
      } else if (left_run) {
        while (i < bytes_per_line && i >= bpp && row[i] == row[i - bpp]) {
          left_run++;
          i++;
        }
        flush_run(left_run, dist_left);
      }
      if (i < bytes_per_line) {
        if (prev && memcmp(row + i, prev + i, bytes_per_line - i) != 0) {
          all_up = false;
        }
        emit_lits(row + i, bytes_per_line - i);
      }
    }
    if (left_run) flush_run(left_run, dist_left);

    // O(1) Adler32 when entire row matched prev, else vectorized AVX2/SSE Adler32.
    uint32_t r1, r2;
    if (all_up) {
      r1 = prev_r1;
      r2 = prev_r2;
    } else {
      Adler32RowZeroInit(row, bytes_per_line, r1, r2);
      prev_r1 = r1;
      prev_r2 = r2;
    }
    s2 = static_cast<uint32_t>(
        (s2 + static_cast<uint64_t>(bytes_per_line + 1) * s1 + r2) % kAdler32Mod);
    s1 = (s1 + r1) % kAdler32Mod;

    if (dst - crc_pos >= 8192) {
      crc_pos += crc.update(crc_pos, static_cast<size_t>(dst - crc_pos));
    }
  }

  if (up_run) flush_run(up_run, dist_up);

  // EOB (symbol 256)
  bitbuf |= static_cast<uint64_t>(code_tbl[256]) << bitcnt;
  bitcnt += nbits_tbl[256];
  flush_bytes();

  writer.out = dst;
  writer.buffer = bitbuf;
  writer.bits_in_buffer = static_cast<uint32_t>(bitcnt);
  writer.ZeroPadToByte();

  assert(writer.bits_in_buffer == 0);
  uint32_t adler32 = (s2 << 16) | s1;
  AppendBE32(adler32, &writer);

  size_t data_len = static_cast<size_t>(writer.out - chunk_length_pos - 8);
  chunk_length_pos[0] = data_len >> 24;
  chunk_length_pos[1] = (data_len >> 16) & 0xFF;
  chunk_length_pos[2] = (data_len >> 8) & 0xFF;
  chunk_length_pos[3] = data_len & 0xFF;

  auto final_crc = crc.update_final(crc_pos, static_cast<size_t>(writer.out - crc_pos));
  AppendBE32(final_crc, &writer);

  // IEND
  writer.Write(32, 0);
  writer.Write(32, 0x444e4549);
  writer.Write(32, 0x826042ae);

  return static_cast<size_t>(writer.out - out_start);
}

} // namespace

#ifdef FPNGE_SELF_INCLUDE
static NOINLINE size_t FPNGEEncodeImpl(size_t bytes_per_channel,
                                       size_t num_channels,
#else
extern "C" size_t FPNGEEncode(size_t bytes_per_channel, size_t num_channels,
#endif
                              const void *data, size_t width, size_t row_stride,
                              size_t height, void *output,
                              const struct FPNGEOptions *options) {
  assert(bytes_per_channel == 1 || bytes_per_channel == 2);
  assert(num_channels != 0 && num_channels <= 4);
  size_t bytes_per_line = bytes_per_channel * num_channels * width;
  assert(row_stride >= bytes_per_line);

  struct FPNGEOptions default_options;
  if (options == nullptr) {
    FPNGEFillOptions(&default_options, FPNGE_COMPRESS_LEVEL_DEFAULT,
                     FPNGE_CICP_NONE);
    options = &default_options;
  }

  // options sanity check
  assert(options->predictor >= 0 && options->predictor <= FPNGE_PREDICTOR_BEST);
  assert(options->huffman_sample >= 0 && options->huffman_sample <= 127);

  if (options->predictor == FPNGE_PREDICTOR_FIXED_NOOP) {
    return EncodeNoopSIMD(bytes_per_channel, num_channels, data, width,
                          row_stride, height, output, options);
  }

#ifndef FPNGE_NO_THREADS
  const uint64_t raw_bytes_mt = static_cast<uint64_t>(bytes_per_line) * height;
  const size_t max_t = FPNGEGetNumThreads();
  if (max_t > 1 && height >= 64 && raw_bytes_mt >= 256 * 1024 &&
      options->num_additional_chunks == 0) {
    size_t T = std::min<size_t>(
        max_t,
        std::min<size_t>(height / 32,
                         static_cast<size_t>(raw_bytes_mt / (128 * 1024))));
    if (T >= 2) {
      const bool can_direct =
          ((FPNGEColorChannelOrder)options->channel_order == FPNGE_ORDER_RGB ||
           num_channels <= 2) &&
          bytes_per_line >= kSimdWidth && row_stride >= kSimdWidth;
      const size_t bpp = bytes_per_channel * num_channels;
      const size_t bytes_per_line_buf =
          (bytes_per_line + 4 * bytes_per_channel + kSimdWidth - 1) / kSimdWidth *
          kSimdWidth;

      unsigned char *out_start = static_cast<unsigned char *>(output);
      BitWriter hdr;
      hdr.out = out_start;
      WriteHeader(width, height, bytes_per_channel, num_channels,
                  options->cicp_colorspace, options->additional_chunks,
                  options->num_additional_chunks, &hdr);
      unsigned char *header_end = hdr.out;
      const size_t slice_row = 2 * bytes_per_line + 1;

      unsigned char *strip_ptrs[16];
      size_t strip_lens[16] = {};
      uint32_t strip_s1[16] = {}, strip_s2[16] = {};
      uint64_t strip_raw[16] = {};
      Crc32 strip_crc[16];
      size_t strip_crc_tail[16] = {};
      for (size_t t = 0; t < T; t++) {
        size_t by0 = height * t / T;
        strip_ptrs[t] = header_end + by0 * slice_row;
      }

      FpngeThreadPool::Instance().Run(T, [&](size_t t) {
        const size_t by0 = height * t / T;
        const size_t by1 = height * (t + 1) / T;
        const size_t bh = by1 - by0;
        const bool is_first = (t == 0);
        const bool is_last = (t + 1 == T);

        std::vector<unsigned char> buf(bytes_per_line_buf * 2 + kSimdWidth - 1 +
                                       4 * bytes_per_channel);
        unsigned char *aligned_buf_ptr = buf.data() + 4 * bytes_per_channel;
        aligned_buf_ptr +=
            (intptr_t)aligned_buf_ptr % kSimdWidth
                ? (kSimdWidth - (intptr_t)aligned_buf_ptr % kSimdWidth)
                : 0;
        std::vector<unsigned char> pdata_buf;
        unsigned char *aligned_pdata_ptr = nullptr;
        if (options->predictor > 4) {
          pdata_buf.resize(bytes_per_line_buf + kSimdWidth - 1);
          aligned_pdata_ptr = pdata_buf.data();
          aligned_pdata_ptr +=
              (intptr_t)aligned_pdata_ptr % kSimdWidth
                  ? (kSimdWidth - (intptr_t)aligned_pdata_ptr % kSimdWidth)
                  : 0;
        }

        uint64_t symbol_counts[286] = {};
        size_t sy0_ref = bh * (127 - options->huffman_sample) / 256;
        size_t sy1_ref = bh * (129 + options->huffman_sample) / 256;
        size_t n_sample =
            (sy1_ref > sy0_ref) ? (sy1_ref - sy0_ref) : (bh > 0 ? 1 : 0);
        if (n_sample < 4 && bh >= 4) n_sample = 4;
        size_t step = (bh > n_sample) ? (bh / n_sample) : 1;

        bool touched_buf = false;
        size_t last_copied_y = ~size_t(0);
        size_t start_y = (by0 == 0 && height > 2) ? 2 : by0;
        for (size_t y = start_y, cnt = 0; y < by1 && cnt < n_sample;
             y += step, cnt++) {
          const unsigned char *current_row_in =
              static_cast<const unsigned char *>(data) + row_stride * y;
          if (can_direct && y >= 2 && y + 1 < height) {
            const unsigned char *prev_row_in = current_row_in - row_stride;
            CollectSymbolCounts(bytes_per_line, current_row_in, prev_row_in,
                                current_row_in - bpp, prev_row_in - bpp,
                                aligned_pdata_ptr, symbol_counts, options, bpp);
          } else {
            if (y > 0 && last_copied_y != y - 1) {
              unsigned char *prev_buf =
                  aligned_buf_ptr + ((y - 1) % 2 ? bytes_per_line_buf : 0);
              CopyRow(prev_buf, current_row_in - row_stride, num_channels,
                      bytes_per_channel,
                      (FPNGEColorChannelOrder)options->channel_order, width);
              touched_buf = true;
            }
            unsigned char *current_row_buf =
                aligned_buf_ptr + (y % 2 ? bytes_per_line_buf : 0);
            const unsigned char *top_buf =
                aligned_buf_ptr + ((y + 1) % 2 ? bytes_per_line_buf : 0);
            const unsigned char *left_buf = current_row_buf - bpp;
            const unsigned char *topleft_buf = top_buf - bpp;
            CopyRow(current_row_buf, current_row_in, num_channels,
                    bytes_per_channel,
                    (FPNGEColorChannelOrder)options->channel_order, width);
            last_copied_y = y;
            touched_buf = true;
            CollectSymbolCounts(bytes_per_line, current_row_buf, top_buf,
                                left_buf, topleft_buf, aligned_pdata_ptr,
                                symbol_counts, options, 0);
          }
        }
        if (touched_buf && by0 == 0) {
          memset(buf.data(), 0, buf.size());
        }

        HuffmanTable huffman_table(symbol_counts);
        unsigned char *sdst = strip_ptrs[t];
        BitWriter sw;
        sw.out = sdst;
        unsigned char *len_pos = sw.out;
        sw.out += 4;
        unsigned char *cpos = sw.out;
        sw.Write(32, 0x54414449); // IDAT
        if (is_first) {
          sw.Write(8, 8);
          sw.Write(8, 29);
        }
        sw.Write(3, is_last ? 0b101 : 0b100);
        WriteHuffmanCode(huffman_table, &sw);

        Crc32 lcrc;
        uint32_t ls1 = is_first ? 1 : 0;
        uint32_t ls2 = 0;
        uint8_t cached_pred = 4;
        size_t enc_last_copied = ~size_t(0);
        for (size_t y = by0; y < by1; y++) {
          const bool reuse_pred = (y > by0) && (((y - by0) % 2) != 0);
          const unsigned char *current_row_in =
              static_cast<const unsigned char *>(data) + row_stride * y;
          if (can_direct && y >= 2 && y + 1 < height) {
            const unsigned char *prev_row_in = current_row_in - row_stride;
            EncodeOneRow(bytes_per_line, current_row_in, prev_row_in,
                         current_row_in - bpp, prev_row_in - bpp,
                         aligned_pdata_ptr, huffman_table, ls1, ls2, &sw,
                         options, bpp, cached_pred, reuse_pred);
          } else {
            if (y > 0 && enc_last_copied != y - 1) {
              unsigned char *prev_buf =
                  aligned_buf_ptr + ((y - 1) % 2 ? bytes_per_line_buf : 0);
              CopyRow(prev_buf, current_row_in - row_stride, num_channels,
                      bytes_per_channel,
                      (FPNGEColorChannelOrder)options->channel_order, width);
            }
            unsigned char *current_row_buf =
                aligned_buf_ptr + (y % 2 ? bytes_per_line_buf : 0);
            const unsigned char *top_buf =
                aligned_buf_ptr + ((y + 1) % 2 ? bytes_per_line_buf : 0);
            const unsigned char *left_buf = current_row_buf - bpp;
            const unsigned char *topleft_buf = top_buf - bpp;
            CopyRow(current_row_buf, current_row_in, num_channels,
                    bytes_per_channel,
                    (FPNGEColorChannelOrder)options->channel_order, width);
            enc_last_copied = y;
            EncodeOneRow(bytes_per_line, current_row_buf, top_buf, left_buf,
                         topleft_buf, aligned_pdata_ptr, huffman_table, ls1, ls2,
                         &sw, options, 0, cached_pred, reuse_pred);
          }
          if (sw.out - cpos >= 8192) {
            cpos += lcrc.update(cpos, static_cast<size_t>(sw.out - cpos));
          }
        }
        sw.Write(huffman_table.nbits[256], huffman_table.end_bits);
        strip_s1[t] = ls1 % kAdler32Mod;
        strip_s2[t] = ls2 % kAdler32Mod;
        strip_raw[t] = static_cast<uint64_t>(bh) * (bytes_per_line + 1);
        if (!is_last) {
          sw.Write(3, 0b000); // Z_SYNC_FLUSH empty stored block
          sw.ZeroPadToByte();
          sw.Write(32, 0xFFFF0000u);
          size_t data_len = static_cast<size_t>(sw.out - len_pos - 8);
          len_pos[0] = data_len >> 24;
          len_pos[1] = (data_len >> 16) & 0xFF;
          len_pos[2] = (data_len >> 8) & 0xFF;
          len_pos[3] = data_len & 0xFF;
          uint32_t fcrc =
              lcrc.update_final(cpos, static_cast<size_t>(sw.out - cpos));
          AppendBE32(fcrc, &sw);
          strip_lens[t] = static_cast<size_t>(sw.out - sdst);
        } else {
          sw.ZeroPadToByte();
          cpos += lcrc.update(cpos, static_cast<size_t>(sw.out - cpos));
          strip_crc[t] = lcrc;
          strip_crc_tail[t] = static_cast<size_t>(cpos - sdst);
          strip_lens[t] = static_cast<size_t>(sw.out - sdst);
        }
      });

      uint32_t s1 = strip_s1[0], s2 = strip_s2[0];
      for (size_t t = 1; t < T; t++) {
        uint32_t rem = static_cast<uint32_t>(strip_raw[t] % kAdler32Mod);
        s2 = static_cast<uint32_t>(
            (s2 + static_cast<uint64_t>(rem) * s1 + strip_s2[t]) % kAdler32Mod);
        s1 = (s1 + strip_s1[t]) % kAdler32Mod;
      }
      unsigned char *last_p = strip_ptrs[T - 1];
      BitWriter lw;
      lw.out = last_p + strip_lens[T - 1];
      AppendBE32((s2 << 16) | s1, &lw);
      size_t last_data_len = static_cast<size_t>(lw.out - last_p - 8);
      last_p[0] = last_data_len >> 24;
      last_p[1] = (last_data_len >> 16) & 0xFF;
      last_p[2] = (last_data_len >> 8) & 0xFF;
      last_p[3] = last_data_len & 0xFF;
      unsigned char *last_cpos = last_p + strip_crc_tail[T - 1];
      uint32_t fcrc = strip_crc[T - 1].update_final(
          last_cpos, static_cast<size_t>(lw.out - last_cpos));
      AppendBE32(fcrc, &lw);
      strip_lens[T - 1] = static_cast<size_t>(lw.out - last_p);

      unsigned char *dst = header_end + strip_lens[0];
      for (size_t t = 1; t < T; t++) {
        memmove(dst, strip_ptrs[t], strip_lens[t]);
        dst += strip_lens[t];
      }
      BitWriter endw;
      endw.out = dst;
      endw.Write(32, 0);
      endw.Write(32, 0x444e4549);
      endw.Write(32, 0x826042ae);
      return static_cast<size_t>(endw.out - out_start);
    }
  }
#endif // !FPNGE_NO_THREADS

  // allows for padding, and for extra initial space for the "left" pixel for
  // predictors.
  size_t bytes_per_line_buf =
      (bytes_per_line + 4 * bytes_per_channel + kSimdWidth - 1) / kSimdWidth *
      kSimdWidth;

  // Extra space for alignment purposes.
  std::vector<unsigned char> buf(bytes_per_line_buf * 2 + kSimdWidth - 1 +
                                 4 * bytes_per_channel);
  unsigned char *aligned_buf_ptr = buf.data() + 4 * bytes_per_channel;
  aligned_buf_ptr += (intptr_t)aligned_buf_ptr % kSimdWidth
                         ? (kSimdWidth - (intptr_t)aligned_buf_ptr % kSimdWidth)
                         : 0;

  std::vector<unsigned char> pdata_buf;
  unsigned char *aligned_pdata_ptr = nullptr;
  if (options->predictor > 4) {
    pdata_buf.resize(bytes_per_line_buf + kSimdWidth - 1);
    aligned_pdata_ptr = pdata_buf.data();
    aligned_pdata_ptr +=
        (intptr_t)aligned_pdata_ptr % kSimdWidth
            ? (kSimdWidth - (intptr_t)aligned_pdata_ptr % kSimdWidth)
            : 0;
  }

  unsigned char *out_start = static_cast<unsigned char *>(output);
  BitWriter writer;
  writer.out = out_start;

  WriteHeader(width, height, bytes_per_channel, num_channels,
              options->cicp_colorspace, options->additional_chunks,
              options->num_additional_chunks, &writer);

  assert(writer.bits_in_buffer == 0);
  unsigned char *chunk_length_pos = writer.out;
  writer.out += 4; // Skip space for length.
  unsigned char *crc_pos = writer.out;
  writer.Write(32, 0x54414449); // IDAT
  // Deflate header
  writer.Write(8, 8);  // deflate with smallest window
  writer.Write(8, 29); // cfm+flg check value

  const bool can_direct =
      ((FPNGEColorChannelOrder)options->channel_order == FPNGE_ORDER_RGB ||
       num_channels <= 2) &&
      bytes_per_line >= kSimdWidth && row_stride >= kSimdWidth;
  const size_t bpp = bytes_per_channel * num_channels;

  // Adaptive multi-block DEFLATE (1 block per ~2 MiB raw, capped at 8) with
  // evenly-spaced per-block Huffman sampling and stride-2 predictor reuse.
  const uint64_t raw_bytes = static_cast<uint64_t>(bytes_per_line) * height;
  size_t num_blocks = static_cast<size_t>(raw_bytes / (2ULL * 1024 * 1024));
  if (num_blocks < 1 || height < 256) num_blocks = 1;
  if (num_blocks > 8) num_blocks = 8;

  Crc32 crc;
  uint32_t s1 = 1;
  uint32_t s2 = 0;
  uint8_t cached_pred = 4;

  for (size_t blk = 0; blk < num_blocks; blk++) {
    const size_t by0 = height * blk / num_blocks;
    const size_t by1 = height * (blk + 1) / num_blocks;
    const size_t bh = by1 - by0;
    const bool is_last = (blk + 1 == num_blocks);

    uint64_t symbol_counts[286] = {};
    size_t sy0_ref = bh * (127 - options->huffman_sample) / 256;
    size_t sy1_ref = bh * (129 + options->huffman_sample) / 256;
    size_t n_sample =
        (sy1_ref > sy0_ref) ? (sy1_ref - sy0_ref) : (bh > 0 ? 1 : 0);
    if (n_sample < 4 && bh >= 4) n_sample = 4;
    size_t step = (bh > n_sample) ? (bh / n_sample) : 1;

    bool touched_buf = false;
    size_t last_copied_y = ~size_t(0);
    size_t start_y = (by0 == 0 && height > 2) ? 2 : by0;
    for (size_t y = start_y, cnt = 0; y < by1 && cnt < n_sample;
         y += step, cnt++) {
      const unsigned char *current_row_in =
          static_cast<const unsigned char *>(data) + row_stride * y;
      if (can_direct && y >= 2 && y + 1 < height) {
        const unsigned char *prev_row_in = current_row_in - row_stride;
        CollectSymbolCounts(bytes_per_line, current_row_in, prev_row_in,
                            current_row_in - bpp, prev_row_in - bpp,
                            aligned_pdata_ptr, symbol_counts, options, bpp);
      } else {
        if (y > 0 && last_copied_y != y - 1) {
          unsigned char *prev_buf =
              aligned_buf_ptr + ((y - 1) % 2 ? bytes_per_line_buf : 0);
          CopyRow(prev_buf, current_row_in - row_stride, num_channels,
                  bytes_per_channel,
                  (FPNGEColorChannelOrder)options->channel_order, width);
          touched_buf = true;
        }
        unsigned char *current_row_buf =
            aligned_buf_ptr + (y % 2 ? bytes_per_line_buf : 0);
        const unsigned char *top_buf =
            aligned_buf_ptr + ((y + 1) % 2 ? bytes_per_line_buf : 0);
        const unsigned char *left_buf = current_row_buf - bpp;
        const unsigned char *topleft_buf = top_buf - bpp;
        CopyRow(current_row_buf, current_row_in, num_channels,
                bytes_per_channel,
                (FPNGEColorChannelOrder)options->channel_order, width);
        last_copied_y = y;
        touched_buf = true;
        CollectSymbolCounts(bytes_per_line, current_row_buf, top_buf, left_buf,
                            topleft_buf, aligned_pdata_ptr, symbol_counts,
                            options, 0);
      }
    }
    if (touched_buf && by0 == 0) {
      memset(buf.data(), 0, buf.size());
    }

    HuffmanTable huffman_table(symbol_counts);
    // BFINAL=is_last, BTYPE=10 (dynamic Huffman)
    writer.Write(3, is_last ? 0b101 : 0b100);
    WriteHuffmanCode(huffman_table, &writer);

    size_t enc_last_copied = ~size_t(0);
    for (size_t y = by0; y < by1; y++) {
      const bool reuse_pred = (y > 0) && ((y % 2) != 0);
      const unsigned char *current_row_in =
          static_cast<const unsigned char *>(data) + row_stride * y;
      if (can_direct && y >= 2 && y + 1 < height) {
        const unsigned char *prev_row_in = current_row_in - row_stride;
        EncodeOneRow(bytes_per_line, current_row_in, prev_row_in,
                     current_row_in - bpp, prev_row_in - bpp, aligned_pdata_ptr,
                     huffman_table, s1, s2, &writer, options, bpp, cached_pred,
                     reuse_pred);
      } else {
        if (y > 0 && enc_last_copied != y - 1) {
          unsigned char *prev_buf =
              aligned_buf_ptr + ((y - 1) % 2 ? bytes_per_line_buf : 0);
          CopyRow(prev_buf, current_row_in - row_stride, num_channels,
                  bytes_per_channel,
                  (FPNGEColorChannelOrder)options->channel_order, width);
        }
        unsigned char *current_row_buf =
            aligned_buf_ptr + (y % 2 ? bytes_per_line_buf : 0);
        const unsigned char *top_buf =
            aligned_buf_ptr + ((y + 1) % 2 ? bytes_per_line_buf : 0);
        const unsigned char *left_buf = current_row_buf - bpp;
        const unsigned char *topleft_buf = top_buf - bpp;

        CopyRow(current_row_buf, current_row_in, num_channels,
                bytes_per_channel,
                (FPNGEColorChannelOrder)options->channel_order, width);
        enc_last_copied = y;

        EncodeOneRow(bytes_per_line, current_row_buf, top_buf, left_buf,
                     topleft_buf, aligned_pdata_ptr, huffman_table, s1, s2,
                     &writer, options, 0, cached_pred, reuse_pred);
      }

      if (writer.out - crc_pos >= 8192) {
        crc_pos += crc.update(crc_pos, writer.out - crc_pos);
      }
    }
    // EOB for this block
    writer.Write(huffman_table.nbits[256], huffman_table.end_bits);
  }

  writer.ZeroPadToByte();
  assert(writer.bits_in_buffer == 0);
  s1 %= kAdler32Mod;
  s2 %= kAdler32Mod;
  uint32_t adler32 = (s2 << 16) | s1;
  AppendBE32(adler32, &writer);

  size_t data_len = static_cast<size_t>(writer.out - chunk_length_pos - 8);
  chunk_length_pos[0] = data_len >> 24;
  chunk_length_pos[1] = (data_len >> 16) & 0xFF;
  chunk_length_pos[2] = (data_len >> 8) & 0xFF;
  chunk_length_pos[3] = data_len & 0xFF;

  auto final_crc = crc.update_final(crc_pos, writer.out - crc_pos);
  AppendBE32(final_crc, &writer);

  // IEND
  writer.Write(32, 0);
  writer.Write(32, 0x444e4549);
  writer.Write(32, 0x826042ae);

  return static_cast<size_t>(writer.out - out_start);
}

#endif // defined(FPNGE_SELF_INCLUDE) || !FPNGE_ENABLE_DYNAMIC_DISPATCH
