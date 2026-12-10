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

#if defined(_MSC_VER) && !defined(__clang__)
#define FORCE_INLINE_LAMBDA
#define FORCE_INLINE __forceinline
#define FPNGE_UNLIKELY(x) (x)
#define __SSE4_1__ 1
#define __PCLMUL__ 1
#ifdef __AVX2__
#define __BMI2__ 1
#endif
#else
#define FORCE_INLINE_LAMBDA __attribute__((always_inline))
#define FORCE_INLINE __attribute__((always_inline)) inline
#define FPNGE_UNLIKELY(x) __builtin_expect(!!(x), 0)
#endif

#if defined(__x86_64__) || defined(__amd64__) || defined(__LP64) ||            \
    defined(_M_X64) || defined(_M_AMD64) ||                                    \
    (defined(_WIN64) && !defined(_M_ARM64))
#define PLATFORM_AMD64 1
#endif

#if !defined(FPNGE_USE_PEXT)
#if defined(__BMI2__) && defined(PLATFORM_AMD64) &&                            \
    !defined(__tune_znver1__) && !defined(__tune_znver2__) &&                  \
    !defined(__tune_bdver4__)
#define FPNGE_USE_PEXT 1
#else
#define FPNGE_USE_PEXT 0
#endif
#endif

#if defined(__AVX2__) || defined(__SSE4_1__)
#include <immintrin.h>
#else
#error Requires SSE4.1 support minimum
#endif

#if (defined(__clang__) || defined(__GNUC__)) && !defined(_MSC_VER) &&         \
    defined(PLATFORM_AMD64) && defined(__SSE4_1__) && !defined(__AVX2__) &&    \
    !defined(FPNGE_DISABLE_DYNAMIC_DISPATCH)
#define FPNGE_ENABLE_DYNAMIC_DISPATCH 1
#else
#define FPNGE_ENABLE_DYNAMIC_DISPATCH 0
#endif

#if FPNGE_ENABLE_DYNAMIC_DISPATCH
#define FPNGE_SELF_INCLUDE

namespace {
namespace sse41 {
#define FPNGE_AVX2 0
#include "fpnge.cc"
#undef FPNGE_AVX2
} // namespace sse41

#ifdef __clang__
#pragma clang attribute push(                                                  \
    __attribute__((target("avx,avx2,pclmul"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpsabi"
#pragma GCC target("avx,avx2,pclmul")
#endif
namespace avx2 {
#define FPNGE_AVX2 1
#define FPNGE_PCLMUL 1
#include "fpnge.cc"
#undef FPNGE_AVX2
#undef FPNGE_PCLMUL
} // namespace avx2
#ifdef __clang__
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#pragma GCC pop_options
#endif
} // namespace

extern "C" size_t FPNGEEncode(size_t bytes_per_channel, size_t num_channels,
                              const void *data, size_t width, size_t row_stride,
                              size_t height, void *output,
                              const struct FPNGEOptions *options) {
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("pclmul")) {
    return avx2::FPNGEEncodeImpl(bytes_per_channel, num_channels, data, width,
                                 row_stride, height, output, options);
  }
  return sse41::FPNGEEncodeImpl(bytes_per_channel, num_channels, data, width,
                                row_stride, height, output, options);
}

#undef FPNGE_SELF_INCLUDE
#else // !FPNGE_ENABLE_DYNAMIC_DISPATCH
#ifdef __AVX2__
#define FPNGE_AVX2 1
#else
#define FPNGE_AVX2 0
#endif
#endif // FPNGE_ENABLE_DYNAMIC_DISPATCH

#endif // !FPNGE_SELF_INCLUDE

#if defined(FPNGE_SELF_INCLUDE) || !FPNGE_ENABLE_DYNAMIC_DISPATCH

#if FPNGE_AVX2
#define MM(f) _mm256_##f
#define MMSI(f) _mm256_##f##_si256
#define MIVEC __m256i
#define BCAST128 _mm256_broadcastsi128_si256
// workaround for compilers not supporting _mm256_zextsi128_si256
#if (defined(__clang__) && __clang_major__ >= 5 &&                             \
     (!defined(__APPLE__) || __clang_major__ >= 7)) ||                         \
    (defined(__GNUC__) && __GNUC__ >= 10) ||                                   \
    (defined(_MSC_VER) && _MSC_VER >= 1910)
#define INT2VEC(v) _mm256_zextsi128_si256(_mm_cvtsi32_si128(v))
#elif defined(__OPTIMIZE__)
// technically incorrect, but should work fine most of the time
#define INT2VEC(v) _mm256_castsi128_si256(_mm_cvtsi32_si128(v))
#else
// _mm256_insert_epi32 is unavailable on MSVC 19.0, so prefer the following
#define INT2VEC(v)                                                             \
  _mm256_inserti128_si256(_mm256_setzero_si256(), _mm_cvtsi32_si128(v), 0)
#endif
#define SIMD_WIDTH 32
#define SIMD_MASK 0xffffffffU
#else
#define MM(f) _mm_##f
#define MMSI(f) _mm_##f##_si128
#define MIVEC __m128i
#define BCAST128(v) (v)
#define INT2VEC _mm_cvtsi32_si128
#define SIMD_WIDTH 16
#define SIMD_MASK 0xffffU
#endif

namespace {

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

  alignas(16) uint8_t last16_nbits[16];
  alignas(16) uint8_t last16_bits[16];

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
      last16_nbits[i] = nbits[240 + i];
    }
    mid_nbits = nbits[16];
    for (size_t i = 16; i < 240; i++) {
      assert(nbits[i] == mid_nbits);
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
      last16_bits[i] = bits[240 + i];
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
  void Write(uint32_t count, uint64_t bits) {
    buffer |= bits << bits_in_buffer;
    bits_in_buffer += count;
    memcpy(data + bytes_written, &buffer, 8);
    size_t bytes_in_buffer = bits_in_buffer / 8;
    bits_in_buffer &= 7;
    buffer >>= bytes_in_buffer * 8;
    bytes_written += bytes_in_buffer;
  }

  void ZeroPadToByte() {
    if (bits_in_buffer != 0) {
      Write(8 - bits_in_buffer, 0);
    }
  }

  void WriteBytes(const char *data, size_t count) {
    if (count > 0) {
      memcpy(this->data + bytes_written, data, count);
      bytes_written += count;
    }
  }

  unsigned char *data;
  size_t bytes_written = 0;
  size_t bits_in_buffer = 0;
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

#if defined(FPNGE_PCLMUL) || defined(__PCLMUL__)
alignas(64) static const uint8_t pshufb_shf_table[] = {
    0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a,
    0x8b, 0x8c, 0x8d, 0x8e, 0x8f, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05,
    0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f};

class Crc32 {
  __m128i x0, x1, x2, x3;
#if FPNGE_AVX2 && (defined(__clang__) || defined(__GNUC__)) &&                 \
    !defined(_MSC_VER) && !defined(FPNGE_SELF_INCLUDE)
  bool has_vpclmul;
#endif

  static inline __m128i double_xor(__m128i a, __m128i b, __m128i c) {
#ifdef __AVX512VL__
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

public:
  Crc32() {
    x0 = _mm_cvtsi32_si128(0x9db42487);
    x1 = _mm_setzero_si128();
    x2 = _mm_setzero_si128();
    x3 = _mm_setzero_si128();
#if FPNGE_AVX2 && (defined(__clang__) || defined(__GNUC__)) &&                 \
    !defined(_MSC_VER) && !defined(FPNGE_SELF_INCLUDE)
    static const bool s_has_vpclmul = __builtin_cpu_supports("vpclmulqdq");
    has_vpclmul = s_has_vpclmul;
#endif
  }
  static inline __m128i do_one_fold128(__m128i src, __m128i data) {
    const auto k128 = _mm_set_epi32(1, 0xe88ef372, 1, 0x4a7fe880);
    return double_xor(_mm_clmulepi64_si128(src, k128, 0x01),
                      _mm_clmulepi64_si128(src, k128, 0x10), data);
  }
#if FPNGE_AVX2 && (defined(__clang__) || defined(__GNUC__)) &&                 \
    !defined(_MSC_VER) && !defined(FPNGE_SELF_INCLUDE)
  __attribute__((target("avx2,vpclmulqdq"), always_inline))
  static inline __m256i fold256(__m256i src, __m256i d, __m256i k) {
    return _mm256_xor_si256(
        _mm256_xor_si256(_mm256_clmulepi64_epi128(src, k, 0x01),
                         _mm256_clmulepi64_epi128(src, k, 0x10)),
        d);
  }
  __attribute__((target("avx2,vpclmulqdq")))
  size_t update_vpclmul(const unsigned char *__restrict data, size_t len) {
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
      v0 = fold256(v0, _mm256_loadu_si256((const __m256i *)(data + i + 0)), k128);
      v1 = fold256(v1, _mm256_loadu_si256((const __m256i *)(data + i + 32)), k128);
      v2 = fold256(v2, _mm256_loadu_si256((const __m256i *)(data + i + 64)), k128);
      v3 = fold256(v3, _mm256_loadu_si256((const __m256i *)(data + i + 96)), k128);
    }
    v0 = fold256(v0, v2, k64);
    v1 = fold256(v1, v3, k64);
    for (; i + 64 <= len; i += 64) {
      v0 = fold256(v0, _mm256_loadu_si256((const __m256i *)(data + i + 0)), k64);
      v1 = fold256(v1, _mm256_loadu_si256((const __m256i *)(data + i + 32)), k64);
    }
    x0 = _mm256_castsi256_si128(v0);
    x1 = _mm256_extracti128_si256(v0, 1);
    x2 = _mm256_castsi256_si128(v1);
    x3 = _mm256_extracti128_si256(v1, 1);
    return i;
  }
#endif
  size_t update(const unsigned char *__restrict data, size_t len) {
#if FPNGE_AVX2 && (defined(__clang__) || defined(__GNUC__)) &&                 \
    !defined(_MSC_VER) && !defined(FPNGE_SELF_INCLUDE)
    if (len >= 1024 && has_vpclmul) {
      return update_vpclmul(data, len);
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

static uint32_t hadd(MIVEC v) {
  auto sum =
#if FPNGE_AVX2
      _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
#else
      v;
#endif
  sum = _mm_hadd_epi32(sum, sum);
  sum = _mm_hadd_epi32(sum, sum);
  return _mm_cvtsi128_si32(sum);
}

// Fast horizontal reduction for Adler32 accumulators (libdeflate reduce_to_32bits).
static FORCE_INLINE uint32_t hadd_adler(MIVEC v) {
#if FPNGE_AVX2
  __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(v),
                              _mm256_extracti128_si256(v, 1));
#else
  __m128i sum = v;
#endif
  sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, 0x31));
  sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, 0x02));
  return static_cast<uint32_t>(_mm_cvtsi128_si32(sum));
}

// Partial horizontal sum for psadbw+paddd accumulators where odd 32-bit lanes
// are guaranteed zero (libdeflate reduce_to_32bits / zlib-ng partial_hsum256).
static FORCE_INLINE uint32_t hadd_s1(MIVEC v) {
#if FPNGE_AVX2
  __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(v),
                              _mm256_extracti128_si256(v, 1));
#else
  __m128i sum = v;
#endif
  sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, 0x02));
  return static_cast<uint32_t>(_mm_cvtsi128_si32(sum));
}

template <size_t predictor>
static FORCE_INLINE MIVEC PredictVec(const unsigned char *current_buf,
                                     const unsigned char *top_buf,
                                     const unsigned char *left_buf,
                                     const unsigned char *topleft_buf,
                                     size_t offset) {
  auto data = MMSI(loadu)((MIVEC *)(current_buf + offset));
  if (predictor == 0) {
    return data;
  } else if (predictor == 1) {
    auto pred = MMSI(loadu)((MIVEC *)(left_buf + offset));
    return MM(sub_epi8)(data, pred);
  } else if (predictor == 2) {
    auto pred = MMSI(loadu)((MIVEC *)(top_buf + offset));
    return MM(sub_epi8)(data, pred);
  } else if (predictor == 3) {
    auto left = MMSI(loadu)((MIVEC *)(left_buf + offset));
    auto top = MMSI(loadu)((MIVEC *)(top_buf + offset));
    auto pred = MM(sub_epi8)(MM(add_epi8)(top, left), MM(avg_epu8)(top, left));
    return MM(sub_epi8)(data, pred);
  } else {
    auto left = MMSI(loadu)((MIVEC *)(left_buf + offset));
    auto top = MMSI(loadu)((MIVEC *)(top_buf + offset));
    auto c = MMSI(loadu)((MIVEC *)(topleft_buf + offset));

    auto a = MM(min_epu8)(left, top);
    auto b = MM(max_epu8)(left, top);

    auto pa = MM(subs_epu8)(b, c);
    auto pb = MM(subs_epu8)(c, a);

    auto min_pab = MM(min_epu8)(pa, pb);
    auto pc = MM(sub_epi8)(MM(max_epu8)(pa, pb), min_pab);

    auto min_pabc = MM(min_epu8)(min_pab, pc);
    auto use_a = MM(cmpeq_epi8)(min_pabc, pa);
    auto use_b = MM(cmpeq_epi8)(min_pabc, pb);

    auto pred = MM(blendv_epi8)(MM(blendv_epi8)(c, b, use_b), a, use_a);
    return MM(sub_epi8)(data, pred);
  }
}

static FORCE_INLINE MIVEC ShiftLeftBytes(MIVEC v, size_t bpp) {
  alignas(SIMD_WIDTH) unsigned char tmp[SIMD_WIDTH * 2];
  MMSI(store)((MIVEC *)tmp, MMSI(setzero)());
  MMSI(store)((MIVEC *)(tmp + SIMD_WIDTH), v);
  return MMSI(loadu)((MIVEC *)(tmp + SIMD_WIDTH - bpp));
}

template <size_t predictor>
static FORCE_INLINE MIVEC PredictVecRaw(const unsigned char *cur,
                                        const unsigned char *top_row,
                                        size_t bpp) {
  auto data = MMSI(loadu)((MIVEC *)cur);
  if (predictor == 0) {
    return data;
  } else if (predictor == 1) {
    return MM(sub_epi8)(data, ShiftLeftBytes(data, bpp));
  } else if (predictor == 2) {
    return MM(sub_epi8)(data, MMSI(loadu)((MIVEC *)top_row));
  } else if (predictor == 3) {
    auto top = MMSI(loadu)((MIVEC *)top_row);
    auto left = ShiftLeftBytes(data, bpp);
    auto pred = MM(sub_epi8)(MM(add_epi8)(top, left), MM(avg_epu8)(top, left));
    return MM(sub_epi8)(data, pred);
  } else {
    auto top = MMSI(loadu)((MIVEC *)top_row);
    auto left = ShiftLeftBytes(data, bpp);
    auto c = ShiftLeftBytes(top, bpp);

    auto a = MM(min_epu8)(left, top);
    auto b = MM(max_epu8)(left, top);

    auto pa = MM(subs_epu8)(b, c);
    auto pb = MM(subs_epu8)(c, a);

    auto min_pab = MM(min_epu8)(pa, pb);
    auto pc = MM(sub_epi8)(MM(max_epu8)(pa, pb), min_pab);

    auto min_pabc = MM(min_epu8)(min_pab, pc);
    auto use_a = MM(cmpeq_epi8)(min_pabc, pa);
    auto use_b = MM(cmpeq_epi8)(min_pabc, pb);

    auto pred = MM(blendv_epi8)(MM(blendv_epi8)(c, b, use_b), a, use_a);
    return MM(sub_epi8)(data, pred);
  }
}

alignas(SIMD_WIDTH) constexpr int32_t _kMaskVec[] = {0,  0,  0,  0,
#if SIMD_WIDTH == 32
                                                     0,  0,  0,  0,
                                                     -1, -1, -1, -1,
#endif
                                                     -1, -1, -1, -1};
static const uint8_t *kMaskVec =
    reinterpret_cast<const uint8_t *>(_kMaskVec) + SIMD_WIDTH;

template <size_t predictor, typename CB, typename CB_ADL, typename CB_RLE>
static void
ProcessRow(size_t bytes_per_line, const unsigned char *current_row_buf,
           const unsigned char *top_buf, const unsigned char *left_buf,
           const unsigned char *topleft_buf, CB &&cb, CB_ADL &&cb_adl,
           CB_RLE &&cb_rle, size_t raw_bpp = 0) {
  size_t run = 0;
  size_t i = 0;
  if (raw_bpp != 0 && SIMD_WIDTH <= bytes_per_line) {
    auto pdata = PredictVecRaw<predictor>(current_row_buf, top_buf, raw_bpp);
    unsigned pdatais0 =
        MM(movemask_epi8)(MM(cmpeq_epi8)(pdata, MMSI(setzero)()));
    if (pdatais0 == SIMD_MASK) {
      run += SIMD_WIDTH;
    } else {
      cb(pdata, SIMD_WIDTH);
      cb_adl(pdata, SIMD_WIDTH, 0);
    }
    i = SIMD_WIDTH;
  }
  for (; i + SIMD_WIDTH <= bytes_per_line; i += SIMD_WIDTH) {
    auto pdata = PredictVec<predictor>(current_row_buf, top_buf, left_buf,
                                       topleft_buf, i);
    unsigned pdatais0 =
        MM(movemask_epi8)(MM(cmpeq_epi8)(pdata, MMSI(setzero)()));
    if (pdatais0 == SIMD_MASK) {
      run += SIMD_WIDTH;
    } else {
      if (run != 0) {
        cb_rle(run);
      }
      run = 0;
      cb(pdata, SIMD_WIDTH);
      cb_adl(pdata, SIMD_WIDTH, i);
    }
  }
  size_t bytes_remaining =
      bytes_per_line ^ i; // equivalent to `bytes_per_line - i`
  if (bytes_remaining) {
    auto pdata = PredictVec<predictor>(current_row_buf, top_buf, left_buf,
                                       topleft_buf, i);
    unsigned pdatais0 =
        MM(movemask_epi8)(MM(cmpeq_epi8)(pdata, MMSI(setzero)()));
    auto mask = (1UL << bytes_remaining) - 1;

    if ((pdatais0 & mask) == mask && run + bytes_remaining >= 16) {
      run += bytes_remaining;
    } else {
      if (run != 0) {
        cb_rle(run);
      }
      run = 0;
      cb(pdata, bytes_remaining);
      cb_adl(pdata, bytes_remaining, i);
    }
  }
  if (run != 0) {
    cb_rle(run);
  }
}

template <typename CB, typename CB_ADL, typename CB_RLE>
static void
ProcessRow(uint8_t predictor, size_t bytes_per_line,
           const unsigned char *current_row_buf, const unsigned char *top_buf,
           const unsigned char *left_buf, const unsigned char *topleft_buf,
           CB &&cb, CB_ADL &&cb_adl, CB_RLE &&cb_rle, size_t raw_bpp = 0) {
  if (predictor == 1) {
    ProcessRow<1>(bytes_per_line, current_row_buf, top_buf, left_buf,
                  topleft_buf, cb, cb_adl, cb_rle, raw_bpp);
  } else if (predictor == 2) {
    ProcessRow<2>(bytes_per_line, current_row_buf, top_buf, left_buf,
                  topleft_buf, cb, cb_adl, cb_rle, raw_bpp);
  } else if (predictor == 3) {
    ProcessRow<3>(bytes_per_line, current_row_buf, top_buf, left_buf,
                  topleft_buf, cb, cb_adl, cb_rle, raw_bpp);
  } else if (predictor == 4) {
    ProcessRow<4>(bytes_per_line, current_row_buf, top_buf, left_buf,
                  topleft_buf, cb, cb_adl, cb_rle, raw_bpp);
  } else {
    assert(predictor == 0);
    ProcessRow<0>(bytes_per_line, current_row_buf, top_buf, left_buf,
                  topleft_buf, cb, cb_adl, cb_rle, raw_bpp);
  }
}

template <typename CB> static void ForAllRLESymbols(size_t length, CB &&cb) {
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

static FORCE_INLINE void WriteBitsLong(MIVEC nbits, MIVEC bits_lo,
                                       MIVEC bits_hi, size_t mid_lo_nbits,
                                       BitWriter *__restrict writer) {

  // Merge bits_lo and bits_hi in 16-bit "bits".
#if FPNGE_USE_PEXT
  auto bits0 = MM(unpacklo_epi8)(bits_lo, bits_hi);
  auto bits1 = MM(unpackhi_epi8)(bits_lo, bits_hi);

  // convert nbits into a mask
  auto nbits_hi = MM(sub_epi8)(nbits, MM(set1_epi8)(mid_lo_nbits));
  auto nbits0 = MM(unpacklo_epi8)(nbits, nbits_hi);
  auto nbits1 = MM(unpackhi_epi8)(nbits, nbits_hi);
  const auto nbits_to_mask =
      BCAST128(_mm_set_epi32(0xffffffff, 0xffffffff, 0x7f3f1f0f, 0x07030100));
  auto bitmask0 = MM(shuffle_epi8)(nbits_to_mask, nbits0);
  auto bitmask1 = MM(shuffle_epi8)(nbits_to_mask, nbits1);

  // aggregate nbits
  alignas(16) uint16_t nbits_a[SIMD_WIDTH / 4];
  auto bit_count = MM(maddubs_epi16)(nbits, MM(set1_epi8)(1));
#if FPNGE_AVX2
  auto bit_count2 = _mm_hadd_epi16(_mm256_castsi256_si128(bit_count),
                                   _mm256_extracti128_si256(bit_count, 1));
  _mm_store_si128((__m128i *)nbits_a, bit_count2);
#else
  bit_count = _mm_hadd_epi16(bit_count, bit_count);
  _mm_storel_epi64((__m128i *)nbits_a, bit_count);
#endif

  alignas(SIMD_WIDTH) uint64_t bitmask_a[SIMD_WIDTH / 4];
  MMSI(store)((MIVEC *)bitmask_a, bitmask0);
  MMSI(store)((MIVEC *)bitmask_a + 1, bitmask1);

#else

  auto nbits0 = MM(unpacklo_epi8)(nbits, MMSI(setzero)());
  auto nbits1 = MM(unpackhi_epi8)(nbits, MMSI(setzero)());
  MIVEC bits0, bits1;
  if (mid_lo_nbits == 8) {
    bits0 = MM(unpacklo_epi8)(bits_lo, bits_hi);
    bits1 = MM(unpackhi_epi8)(bits_lo, bits_hi);
  } else {
    auto nbits_shift = _mm_cvtsi32_si128(8 - mid_lo_nbits);
    auto bits_lo_shifted = MM(sll_epi16)(bits_lo, nbits_shift);
    bits0 = MM(unpacklo_epi8)(bits_lo_shifted, bits_hi);
    bits1 = MM(unpackhi_epi8)(bits_lo_shifted, bits_hi);

    bits0 = MM(srl_epi16)(bits0, nbits_shift);
    bits1 = MM(srl_epi16)(bits1, nbits_shift);
  }

  // 16 -> 32
  auto nbits0_32_lo = MMSI(and)(nbits0, MM(set1_epi32)(0xFFFF));
  auto nbits1_32_lo = MMSI(and)(nbits1, MM(set1_epi32)(0xFFFF));

  auto bits0_32_lo = MMSI(and)(bits0, MM(set1_epi32)(0xFFFF));
  auto bits1_32_lo = MMSI(and)(bits1, MM(set1_epi32)(0xFFFF));
#if FPNGE_AVX2
  auto bits0_32_hi = MM(sllv_epi32)(MM(srli_epi32)(bits0, 16), nbits0_32_lo);
  auto bits1_32_hi = MM(sllv_epi32)(MM(srli_epi32)(bits1, 16), nbits1_32_lo);
#else
  // emulate variable shift by abusing float exponents
  // this works because Huffman symbols are not allowed to exceed 15 bits, so
  // will fit within a float's mantissa and (number << 15) won't overflow when
  // converted back to a signed int
  auto bits0_32_hi =
      _mm_castps_si128(MM(cvtepi32_ps)(MM(srli_epi32)(bits0, 16)));
  auto bits1_32_hi =
      _mm_castps_si128(MM(cvtepi32_ps)(MM(srli_epi32)(bits1, 16)));

  // add shift amount to the exponent
  bits0_32_hi = MM(add_epi32)(bits0_32_hi, MM(slli_epi32)(nbits0_32_lo, 23));
  bits1_32_hi = MM(add_epi32)(bits1_32_hi, MM(slli_epi32)(nbits1_32_lo, 23));

  bits0_32_hi = MM(cvtps_epi32)(_mm_castsi128_ps(bits0_32_hi));
  bits1_32_hi = MM(cvtps_epi32)(_mm_castsi128_ps(bits1_32_hi));
#endif

  nbits0 = MM(madd_epi16)(nbits0, MM(set1_epi16)(1));
  nbits1 = MM(madd_epi16)(nbits1, MM(set1_epi16)(1));
  auto bits0_32 = MMSI(or)(bits0_32_lo, bits0_32_hi);
  auto bits1_32 = MMSI(or)(bits1_32_lo, bits1_32_hi);

  // 32 -> 64
#if FPNGE_AVX2
  auto nbits_inv0_64_lo = MM(subs_epu8)(MM(set1_epi64x)(32), nbits0);
  auto nbits_inv1_64_lo = MM(subs_epu8)(MM(set1_epi64x)(32), nbits1);
  bits0 = MM(sllv_epi32)(bits0_32, nbits_inv0_64_lo);
  bits1 = MM(sllv_epi32)(bits1_32, nbits_inv1_64_lo);
  bits0 = MM(srlv_epi64)(bits0, nbits_inv0_64_lo);
  bits1 = MM(srlv_epi64)(bits1, nbits_inv1_64_lo);
#else
  auto nbits0_64_lo = MMSI(and)(nbits0, MM(set1_epi64x)(0xFFFFFFFF));
  auto nbits1_64_lo = MMSI(and)(nbits1, MM(set1_epi64x)(0xFFFFFFFF));
  // just do two shifts for SSE variant
  auto bits0_64_lo = MMSI(and)(bits0_32, MM(set1_epi64x)(0xFFFFFFFF));
  auto bits1_64_lo = MMSI(and)(bits1_32, MM(set1_epi64x)(0xFFFFFFFF));
  auto bits0_64_hi = MM(srli_epi64)(bits0_32, 32);
  auto bits1_64_hi = MM(srli_epi64)(bits1_32, 32);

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

  bits0 = MMSI(or)(bits0_64_lo, bits0_64_hi);
  bits1 = MMSI(or)(bits1_64_lo, bits1_64_hi);
#endif

  auto nbits01 = MM(hadd_epi32)(nbits0, nbits1);

  // nbits_a <= 40 as we have at most 10 bits per symbol, so the call to the
  // writer is safe.
  alignas(SIMD_WIDTH) uint32_t nbits_a[SIMD_WIDTH / 4];
  MMSI(store)((MIVEC *)nbits_a, nbits01);

#endif

  alignas(SIMD_WIDTH) uint64_t bits_a[SIMD_WIDTH / 4];
  MMSI(store)((MIVEC *)bits_a, bits0);
  MMSI(store)((MIVEC *)bits_a + 1, bits1);

#if FPNGE_AVX2
  constexpr uint8_t kPerm[] = {0, 1, 4, 5, 2, 3, 6, 7};
#else
  constexpr uint8_t kPerm[] = {0, 1, 2, 3};
#endif

  unsigned char *__restrict dst = writer->data + writer->bytes_written;
  uint64_t bitbuf = writer->buffer;
  size_t bitcnt = writer->bits_in_buffer;
  for (size_t ii = 0; ii < SIMD_WIDTH / 4; ii++) {
    uint64_t bits = bits_a[kPerm[ii]];
#if FPNGE_USE_PEXT
    bits = _pext_u64(bits, bitmask_a[kPerm[ii]]);
#endif
    size_t count = nbits_a[ii];
    bitbuf |= bits << bitcnt;
    bitcnt += count;
    memcpy(dst, &bitbuf, 8);
    size_t nbytes = bitcnt >> 3;
    bitcnt &= 7;
    bitbuf >>= (nbytes << 3);
    dst += nbytes;
  }
  writer->bytes_written = static_cast<size_t>(dst - writer->data);
  writer->buffer = bitbuf;
  writer->bits_in_buffer = bitcnt;
}

// as above, but where nbits <= 8, so we can ignore bits_hi
static FORCE_INLINE void WriteBitsShort(MIVEC nbits, MIVEC bits,
                                        BitWriter *__restrict writer) {

#if FPNGE_USE_PEXT
  // convert nbits into a mask
  auto bitmask = MM(shuffle_epi8)(
      BCAST128(_mm_set_epi32(0xffffffff, 0xffffffff, 0x7f3f1f0f, 0x07030100)),
      nbits);
  auto bit_count = MM(sad_epu8)(nbits, MMSI(setzero)());

  alignas(SIMD_WIDTH) uint64_t nbits_a[SIMD_WIDTH / 8];
  MMSI(store)((MIVEC *)nbits_a, bit_count);
  alignas(SIMD_WIDTH) uint64_t bits_a[SIMD_WIDTH / 8];
  MMSI(store)((MIVEC *)bits_a, bits);
  alignas(SIMD_WIDTH) uint64_t bitmask_a[SIMD_WIDTH / 8];
  MMSI(store)((MIVEC *)bitmask_a, bitmask);
#else
  // 8 -> 16
  auto prod = MM(slli_epi16)(
      MM(shuffle_epi8)(BCAST128(_mm_set_epi32(
                           //  since we can't handle 8 bits, we'll under-shift
                           //  it and do an extra shift later on
                           -1, 0xffffff80, 0x40201008, 0x040201ff)),
                       nbits),
      8);
  auto bits_hi =
      MM(mulhi_epu16)(MMSI(andnot)(MM(set1_epi16)(0xff), bits), prod);
  bits_hi = MM(add_epi16)(bits_hi, bits_hi); // fix under-shifting
  bits = MMSI(or)(MMSI(and)(bits, MM(set1_epi16)(0xff)), bits_hi);
  nbits = MM(maddubs_epi16)(nbits, MM(set1_epi8)(1));

  // 16 -> 32
  auto nbits_32_lo = MMSI(and)(nbits, MM(set1_epi32)(0xFFFF));
  auto bits_32_lo = MMSI(and)(bits, MM(set1_epi32)(0xFFFF));
  auto bits_32_hi = MM(srli_epi32)(bits, 16);
#if FPNGE_AVX2
  bits_32_hi = MM(sllv_epi32)(bits_32_hi, nbits_32_lo);
#else
  // need to avoid overflow when converting float -> int, because it converts to
  // a signed int; do this by offsetting the shift by 1
  nbits_32_lo = MM(add_epi16)(nbits_32_lo, MM(set1_epi32)(0xFFFF));
  bits_32_hi = _mm_castps_si128(MM(cvtepi32_ps)(bits_32_hi));
  bits_32_hi = MM(add_epi32)(bits_32_hi, MM(slli_epi32)(nbits_32_lo, 23));
  bits_32_hi = MM(cvtps_epi32)(_mm_castsi128_ps(bits_32_hi));
  bits_32_hi = MM(add_epi32)(bits_32_hi, bits_32_hi); // fix under-shifting
#endif
  nbits = MM(madd_epi16)(nbits, MM(set1_epi16)(1));
  bits = MMSI(or)(bits_32_lo, bits_32_hi);

  // 32 -> 64
#if FPNGE_AVX2
  auto nbits_inv_64_lo = MM(subs_epu8)(MM(set1_epi64x)(32), nbits);
  bits = MM(sllv_epi32)(bits, nbits_inv_64_lo);
  bits = MM(srlv_epi64)(bits, nbits_inv_64_lo);
#else
  auto nbits_64_lo = MMSI(and)(nbits, MM(set1_epi64x)(0xFFFFFFFF));
  auto bits_64_lo = MMSI(and)(bits, MM(set1_epi64x)(0xFFFFFFFF));
  auto bits_64_hi = MM(srli_epi64)(bits, 32);
  bits_64_hi = _mm_blend_epi16(
      _mm_sll_epi64(bits_64_hi, nbits_64_lo),
      _mm_sll_epi64(bits_64_hi, _mm_unpackhi_epi64(nbits_64_lo, nbits_64_lo)),
      0xf0);
  bits = MMSI(or)(bits_64_lo, bits_64_hi);
#endif

  auto nbits2 = _mm_hadd_epi32(
#if FPNGE_AVX2
      _mm256_castsi256_si128(nbits), _mm256_extracti128_si256(nbits, 1)
#else
      nbits, nbits
#endif
  );

  alignas(16) uint32_t nbits_a[4];
  alignas(SIMD_WIDTH) uint64_t bits_a[SIMD_WIDTH / 8];

  _mm_store_si128((__m128i *)nbits_a, nbits2);
  MMSI(store)((MIVEC *)bits_a, bits);

#endif

  unsigned char *__restrict dst = writer->data + writer->bytes_written;
  uint64_t bitbuf = writer->buffer;
  size_t bitcnt = writer->bits_in_buffer;
  for (size_t ii = 0; ii < SIMD_WIDTH / 8; ii++) {
    uint64_t bits64 = bits_a[ii];
#if FPNGE_USE_PEXT
    bits64 = _pext_u64(bits64, bitmask_a[ii]);
#endif
    size_t count = nbits_a[ii];
    if (FPNGE_UNLIKELY(count + bitcnt > 63)) {
      bitbuf |= (bits64 & 0xffffULL) << bitcnt;
      bitcnt += 16;
      memcpy(dst, &bitbuf, 8);
      size_t nbytes = bitcnt >> 3;
      bitcnt &= 7;
      bitbuf >>= (nbytes << 3);
      dst += nbytes;
      bits64 >>= 16;
      count -= 16;
    }
    bitbuf |= bits64 << bitcnt;
    bitcnt += count;
    memcpy(dst, &bitbuf, 8);
    size_t nbytes = bitcnt >> 3;
    bitcnt &= 7;
    bitbuf >>= (nbytes << 3);
    dst += nbytes;
  }
  writer->bytes_written = static_cast<size_t>(dst - writer->data);
  writer->buffer = bitbuf;
  writer->bits_in_buffer = bitcnt;
}

static FORCE_INLINE void AddApproxCost(MIVEC &total, MIVEC pdata,
                                       MIVEC bit_costs, MIVEC maskv) {
  auto approx_sym = MM(min_epu8)(MM(abs_epi8)(pdata), MM(set1_epi8)(15));
  auto cost = MM(shuffle_epi8)(bit_costs, approx_sym);
  auto cost_mask = MMSI(and)(maskv, cost);
  total = MM(add_epi64)(total, MM(sad_epu8)(cost, cost_mask));
}

static uint8_t
SelectPredictor(size_t bytes_per_line,
                const unsigned char *__restrict current_row_buf,
                const unsigned char *__restrict top_buf,
                const unsigned char *__restrict left_buf,
                const unsigned char *__restrict topleft_buf,
                unsigned char *__restrict paeth_data, const HuffmanTable &table,
                const struct FPNGEOptions *options, size_t raw_bpp = 0) {
  if (options->predictor <= 4) {
    return options->predictor;
  }
  const auto vzero = MMSI(setzero)();
  if (options->predictor == FPNGE_PREDICTOR_APPROX) {
    const auto bit_costs =
        BCAST128(_mm_load_si128((__m128i *)(table.approx_nbits)));
    const auto v15 = MM(set1_epi8)(15);
    size_t i = 0;
    auto cost1 = vzero;
    auto cost2 = vzero;
    auto cost3 = vzero;
    auto cost4 = vzero;
    MIVEC pdata;

    if (raw_bpp != 0 && SIMD_WIDTH <= bytes_per_line) {
      pdata = PredictVecRaw<1>(current_row_buf, top_buf, raw_bpp);
      cost1 = MM(sad_epu8)(
          MM(shuffle_epi8)(bit_costs, MM(min_epu8)(MM(abs_epi8)(pdata), v15)),
          vzero);
      pdata = PredictVecRaw<2>(current_row_buf, top_buf, raw_bpp);
      cost2 = MM(sad_epu8)(
          MM(shuffle_epi8)(bit_costs, MM(min_epu8)(MM(abs_epi8)(pdata), v15)),
          vzero);
      pdata = PredictVecRaw<3>(current_row_buf, top_buf, raw_bpp);
      cost3 = MM(sad_epu8)(
          MM(shuffle_epi8)(bit_costs, MM(min_epu8)(MM(abs_epi8)(pdata), v15)),
          vzero);
      pdata = PredictVecRaw<4>(current_row_buf, top_buf, raw_bpp);
      cost4 = MM(sad_epu8)(
          MM(shuffle_epi8)(bit_costs, MM(min_epu8)(MM(abs_epi8)(pdata), v15)),
          vzero);
      MMSI(store)((MIVEC *)paeth_data, pdata);
      i = SIMD_WIDTH;
    }

    // Accumulate 8-bit costs (each <= 15) across up to 16 vectors (max 240 <=
    // 255) using add_epi8, flushing with sad_epu8 once per 16 vectors.
    const size_t full_end = bytes_per_line & ~(size_t(SIMD_WIDTH) - 1);
    while (i < full_end) {
      auto acc1 = vzero;
      auto acc2 = vzero;
      auto acc3 = vzero;
      auto acc4 = vzero;
      size_t blk_end = std::min(full_end, i + 16 * SIMD_WIDTH);
      for (; i < blk_end; i += SIMD_WIDTH) {
        pdata =
            PredictVec<1>(current_row_buf, top_buf, left_buf, topleft_buf, i);
        acc1 = MM(add_epi8)(
            acc1, MM(shuffle_epi8)(bit_costs,
                                   MM(min_epu8)(MM(abs_epi8)(pdata), v15)));

        pdata =
            PredictVec<2>(current_row_buf, top_buf, left_buf, topleft_buf, i);
        acc2 = MM(add_epi8)(
            acc2, MM(shuffle_epi8)(bit_costs,
                                   MM(min_epu8)(MM(abs_epi8)(pdata), v15)));

        pdata =
            PredictVec<3>(current_row_buf, top_buf, left_buf, topleft_buf, i);
        acc3 = MM(add_epi8)(
            acc3, MM(shuffle_epi8)(bit_costs,
                                   MM(min_epu8)(MM(abs_epi8)(pdata), v15)));

        pdata =
            PredictVec<4>(current_row_buf, top_buf, left_buf, topleft_buf, i);
        acc4 = MM(add_epi8)(
            acc4, MM(shuffle_epi8)(bit_costs,
                                   MM(min_epu8)(MM(abs_epi8)(pdata), v15)));
        MMSI(store)((MIVEC *)(paeth_data + i), pdata);
      }
      cost1 = MM(add_epi64)(cost1, MM(sad_epu8)(acc1, vzero));
      cost2 = MM(add_epi64)(cost2, MM(sad_epu8)(acc2, vzero));
      cost3 = MM(add_epi64)(cost3, MM(sad_epu8)(acc3, vzero));
      cost4 = MM(add_epi64)(cost4, MM(sad_epu8)(acc4, vzero));
    }

    size_t bytes_remaining =
        bytes_per_line ^ i; // equivalent to `bytes_per_line - i`
    if (bytes_remaining) {
      auto maskv = MMSI(loadu)((MIVEC *)(kMaskVec - bytes_remaining));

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
      MMSI(store)((MIVEC *)(paeth_data + i), pdata);
    }

    uint8_t predictor = 1;
    size_t best_cost = hadd(cost1);
    auto test_cost = [&](MIVEC costv, uint8_t pred) {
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

  assert(options->predictor == FPNGE_PREDICTOR_BEST);
  const auto v_low16 = BCAST128(_mm_load_si128((__m128i *)table.first16_nbits));
  const auto v_hi16 = BCAST128(_mm_load_si128((__m128i *)table.last16_nbits));
  const auto v_mid = MM(set1_epi8)(table.mid_nbits);
  const auto v_0f = MM(set1_epi8)(0xF);
  const auto v_112 = MM(set1_epi8)(112);
  const auto v_95 = MM(set1_epi8)(95);

  size_t run1 = 0, run2 = 0, run3 = 0, run4 = 0;
  size_t rle1 = 0, rle2 = 0, rle3 = 0, rle4 = 0;
  MIVEC c1 = vzero, c2 = vzero, c3 = vzero, c4 = vzero;

  auto flush_rle = [&](size_t &run, size_t &cost_rle) FORCE_INLINE_LAMBDA {
    cost_rle += table.first16_nbits[0];
    ForAllRLESymbols(run, [&](size_t len, size_t count) {
      cost_rle += (table.dist_nbits + table.lz77_length_nbits[len]) * count;
    });
    run = 0;
  };

  // Max literal code length is mid_nbits (12), so 16 vectors fit safely in uint8_t (<= 192 < 255).
  auto add_full_acc = [&](const MIVEC bytes, MIVEC &acc, size_t &run,
                          size_t &cost_rle) FORCE_INLINE_LAMBDA {
    unsigned pdatais0 = MM(movemask_epi8)(MM(cmpeq_epi8)(bytes, vzero));
    if (pdatais0 == SIMD_MASK) {
      run += SIMD_WIDTH;
      return;
    }
    if (run != 0) flush_rle(run, cost_rle);
    auto data_for_lut = MMSI(and)(v_0f, bytes);
    auto use_lowhi = MM(cmpgt_epi8)(MM(add_epi8)(bytes, v_112), v_95);
    auto nbits = MM(blendv_epi8)(MM(shuffle_epi8)(v_low16, data_for_lut),
                                 MM(shuffle_epi8)(v_hi16, data_for_lut), bytes);
    nbits = MM(blendv_epi8)(v_mid, nbits, use_lowhi);
    acc = MM(add_epi8)(acc, nbits);
  };

  auto add_tail_cost = [&](const MIVEC bytes, size_t bytes_rem, unsigned mask,
                           const MIVEC maskv, MIVEC &cost_direct, size_t &run,
                           size_t &cost_rle) FORCE_INLINE_LAMBDA {
    unsigned pdatais0 = MM(movemask_epi8)(MM(cmpeq_epi8)(bytes, vzero));
    if ((pdatais0 & mask) == mask && run + bytes_rem >= 16) {
      run += bytes_rem;
      return;
    }
    if (run != 0) flush_rle(run, cost_rle);
    auto data_for_lut = MMSI(and)(v_0f, bytes);
    auto use_lowhi = MM(cmpgt_epi8)(MM(add_epi8)(bytes, v_112), v_95);
    auto nbits = MM(blendv_epi8)(MM(shuffle_epi8)(v_low16, data_for_lut),
                                 MM(shuffle_epi8)(v_hi16, data_for_lut), bytes);
    nbits = MM(blendv_epi8)(v_mid, nbits, use_lowhi);
    auto nbits_discard = MMSI(and)(nbits, maskv);
    cost_direct = MM(add_epi32)(cost_direct, MM(sad_epu8)(nbits, nbits_discard));
  };

  size_t i = 0;
  if (raw_bpp != 0 && SIMD_WIDTH <= bytes_per_line) {
    MIVEC a1 = vzero, a2 = vzero, a3 = vzero, a4 = vzero;
    add_full_acc(PredictVecRaw<1>(current_row_buf, top_buf, raw_bpp), a1, run1,
                 rle1);
    add_full_acc(PredictVecRaw<2>(current_row_buf, top_buf, raw_bpp), a2, run2,
                 rle2);
    add_full_acc(PredictVecRaw<3>(current_row_buf, top_buf, raw_bpp), a3, run3,
                 rle3);
    auto p4 = PredictVecRaw<4>(current_row_buf, top_buf, raw_bpp);
    MMSI(store)((MIVEC *)paeth_data, p4);
    add_full_acc(p4, a4, run4, rle4);
    c1 = MM(add_epi32)(c1, MM(sad_epu8)(a1, vzero));
    c2 = MM(add_epi32)(c2, MM(sad_epu8)(a2, vzero));
    c3 = MM(add_epi32)(c3, MM(sad_epu8)(a3, vzero));
    c4 = MM(add_epi32)(c4, MM(sad_epu8)(a4, vzero));
    i = SIMD_WIDTH;
  }
  const size_t full_end_best = bytes_per_line & ~(size_t(SIMD_WIDTH) - 1);
  while (i < full_end_best) {
    MIVEC a1 = vzero, a2 = vzero, a3 = vzero, a4 = vzero;
    size_t blk_end = std::min(full_end_best, i + 16 * SIMD_WIDTH);
    for (; i < blk_end; i += SIMD_WIDTH) {
      auto cur = MMSI(loadu)((const MIVEC *)(current_row_buf + i));
      auto top = MMSI(loadu)((const MIVEC *)(top_buf + i));
      auto left = MMSI(loadu)((const MIVEC *)(left_buf + i));
      auto tl = MMSI(loadu)((const MIVEC *)(topleft_buf + i));
      add_full_acc(MM(sub_epi8)(cur, left), a1, run1, rle1);
      add_full_acc(MM(sub_epi8)(cur, top), a2, run2, rle2);
      auto avg_pred =
          MM(sub_epi8)(MM(add_epi8)(top, left), MM(avg_epu8)(top, left));
      add_full_acc(MM(sub_epi8)(cur, avg_pred), a3, run3, rle3);
      auto mn = MM(min_epu8)(left, top);
      auto mx = MM(max_epu8)(left, top);
      auto pa = MM(subs_epu8)(mx, tl);
      auto pb = MM(subs_epu8)(tl, mn);
      auto min_pab = MM(min_epu8)(pa, pb);
      auto pc = MM(sub_epi8)(MM(max_epu8)(pa, pb), min_pab);
      auto min_pabc = MM(min_epu8)(min_pab, pc);
      auto use_a = MM(cmpeq_epi8)(min_pabc, pa);
      auto use_b = MM(cmpeq_epi8)(min_pabc, pb);
      auto p4 = MM(sub_epi8)(
          cur, MM(blendv_epi8)(MM(blendv_epi8)(tl, mx, use_b), mn, use_a));
      MMSI(store)((MIVEC *)(paeth_data + i), p4);
      add_full_acc(p4, a4, run4, rle4);
    }
    c1 = MM(add_epi32)(c1, MM(sad_epu8)(a1, vzero));
    c2 = MM(add_epi32)(c2, MM(sad_epu8)(a2, vzero));
    c3 = MM(add_epi32)(c3, MM(sad_epu8)(a3, vzero));
    c4 = MM(add_epi32)(c4, MM(sad_epu8)(a4, vzero));
  }
  size_t bytes_rem = bytes_per_line ^ i;
  if (bytes_rem) {
    unsigned mask = (1U << bytes_rem) - 1U;
    auto maskv = MMSI(loadu)((MIVEC *)(kMaskVec - bytes_rem));
    add_tail_cost(
        PredictVec<1>(current_row_buf, top_buf, left_buf, topleft_buf, i),
        bytes_rem, mask, maskv, c1, run1, rle1);
    add_tail_cost(
        PredictVec<2>(current_row_buf, top_buf, left_buf, topleft_buf, i),
        bytes_rem, mask, maskv, c2, run2, rle2);
    add_tail_cost(
        PredictVec<3>(current_row_buf, top_buf, left_buf, topleft_buf, i),
        bytes_rem, mask, maskv, c3, run3, rle3);
    auto p4 =
        PredictVec<4>(current_row_buf, top_buf, left_buf, topleft_buf, i);
    MMSI(store)((MIVEC *)(paeth_data + i), p4);
    add_tail_cost(p4, bytes_rem, mask, maskv, c4, run4, rle4);
  }
  if (run1) flush_rle(run1, rle1);
  if (run2) flush_rle(run2, rle2);
  if (run3) flush_rle(run3, rle3);
  if (run4) flush_rle(run4, rle4);

  uint8_t predictor = 1;
  size_t best_cost = rle1 + hadd(c1);
  auto upd = [&](size_t cost, uint8_t pred) {
    if (cost < best_cost) {
      best_cost = cost;
      predictor = pred;
    }
  };
  upd(rle2 + hadd(c2), 2);
  upd(rle3 + hadd(c3), 3);
  upd(rle4 + hadd(c4), 4);
  return predictor;
}

static void
EncodeOneRow(size_t bytes_per_line, const unsigned char *current_row_buf,
             const unsigned char *top_buf, const unsigned char *left_buf,
             const unsigned char *topleft_buf, unsigned char *paeth_data,
             const HuffmanTable &table, uint32_t &s1, uint32_t &s2,
             BitWriter *__restrict writer, const struct FPNGEOptions *options,
             size_t raw_bpp = 0) {
  uint8_t predictor =
      SelectPredictor(bytes_per_line, current_row_buf, top_buf, left_buf,
                      topleft_buf, paeth_data, table, options, raw_bpp);

  writer->Write(table.first16_nbits[predictor], table.first16_bits[predictor]);
  UpdateAdler32(s1, s2, predictor);

  auto adler_accum_s1 = INT2VEC(s1);
  auto adler_accum_s2 = INT2VEC(s2);
  auto adler_s1_sum = MMSI(setzero)();

  uint16_t bytes_since_flush = 1;

  auto flush_adler = [&]() {
    adler_accum_s2 = MM(add_epi32)(
        adler_accum_s2, MM(slli_epi32)(adler_s1_sum, SIMD_WIDTH == 32 ? 5 : 4));
    adler_s1_sum = MMSI(setzero)();

    uint32_t ls1 = hadd_s1(adler_accum_s1);
    uint32_t ls2 = hadd_adler(adler_accum_s2);
    ls1 %= kAdler32Mod;
    ls2 %= kAdler32Mod;
    s1 = ls1;
    s2 = ls2;
    adler_accum_s1 = INT2VEC(s1);
    adler_accum_s2 = INT2VEC(s2);
    bytes_since_flush = 0;
  };

  const auto v_f16_nb =
      BCAST128(_mm_load_si128((__m128i *)table.first16_nbits));
  const auto v_l16_nb =
      BCAST128(_mm_load_si128((__m128i *)table.last16_nbits));
  const auto v_f16_b = BCAST128(_mm_load_si128((__m128i *)table.first16_bits));
  const auto v_l16_b = BCAST128(_mm_load_si128((__m128i *)table.last16_bits));

  auto encode_chunk_cb = [&](const MIVEC bytes,
                             const size_t bytes_in_vec) FORCE_INLINE_LAMBDA {
    auto data_for_lut = MMSI(and)(MM(set1_epi8)(0xF), bytes);
    MIVEC maskv;
    if (bytes_in_vec < SIMD_WIDTH) {
      maskv = MMSI(loadu)((MIVEC *)(kMaskVec - bytes_in_vec));
      data_for_lut = MMSI(or)(data_for_lut, maskv);
    }
    // get a mask of `bytes` that are between -16 and 15 inclusive
    // (`-16 <= bytes <= 15` is equivalent to `bytes + 112 > 95`)
    auto use_lowhi = MM(cmpgt_epi8)(MM(add_epi8)(bytes, MM(set1_epi8)(112)),
                                    MM(set1_epi8)(95));

    auto nbits = MM(blendv_epi8)(MM(shuffle_epi8)(v_f16_nb, data_for_lut),
                                 MM(shuffle_epi8)(v_l16_nb, data_for_lut),
                                 bytes);
    auto bits_lo = MM(blendv_epi8)(MM(shuffle_epi8)(v_f16_b, data_for_lut),
                                   MM(shuffle_epi8)(v_l16_b, data_for_lut),
                                   bytes);

    if (MM(movemask_epi8)(use_lowhi) ^ SIMD_MASK) {
      auto data_for_midlut =
          MMSI(and)(MM(set1_epi8)(0xF), MM(srai_epi16)(bytes, 4));

      auto bits_mid_lo = MM(shuffle_epi8)(
          BCAST128(_mm_load_si128((__m128i *)table.mid_lowbits)),
          data_for_midlut);

      auto bits_hi = MM(shuffle_epi8)(
          BCAST128(_mm_load_si128((__m128i *)kBitReverseNibbleLookup)),
          data_for_lut);

      if (bytes_in_vec < SIMD_WIDTH) {
        use_lowhi = MMSI(or)(use_lowhi, maskv);
      }
      nbits = MM(blendv_epi8)(MM(set1_epi8)(table.mid_nbits), nbits, use_lowhi);
      bits_lo = MM(blendv_epi8)(bits_mid_lo, bits_lo, use_lowhi);

#if !FPNGE_USE_PEXT
      bits_hi = MMSI(andnot)(use_lowhi, bits_hi);
#endif

      WriteBitsLong(nbits, bits_lo, bits_hi, table.mid_nbits - 4, writer);
    } else {
      // since mid (symbols 16-239) is not present, we can take some shortcuts
      // this is expected to occur frequently if compression is effective
      WriteBitsShort(nbits, bits_lo, writer);
    }
  };

  auto adler_chunk_cb = [&](const MIVEC pdata, size_t bytes_in_vec,
                            size_t) FORCE_INLINE_LAMBDA {
    bytes_since_flush += bytes_in_vec;
    auto bytes = pdata;

    auto muls = MM(set_epi8)(
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
#if SIMD_WIDTH == 32
        ,
        17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32
#endif
    );

    if (bytes_in_vec < SIMD_WIDTH) {
      adler_accum_s2 = MM(add_epi32)(
          MM(mul_epu32)(MM(set1_epi32)(bytes_in_vec), adler_accum_s1),
          adler_accum_s2);
      bytes =
          MMSI(andnot)(MMSI(loadu)((MIVEC *)(kMaskVec - bytes_in_vec)), bytes);
      muls = MM(add_epi8)(muls, MM(set1_epi8)(bytes_in_vec - SIMD_WIDTH));
    } else {
      adler_s1_sum = MM(add_epi32)(adler_s1_sum, adler_accum_s1);
    }

    adler_accum_s1 =
        MM(add_epi32)(adler_accum_s1, MM(sad_epu8)(bytes, MMSI(setzero)()));

    auto bytesmuls = MM(maddubs_epi16)(bytes, muls);
    adler_accum_s2 = MM(add_epi32)(
        adler_accum_s2, MM(madd_epi16)(bytesmuls, MM(set1_epi16)(1)));

    if (bytes_since_flush >= 5500) {
      flush_adler();
    }
  };

  auto encode_rle_cb = [&](size_t run) {
    if (run == SIMD_WIDTH && bytes_since_flush + SIMD_WIDTH < 5500) {
      bytes_since_flush += SIMD_WIDTH;
      adler_s1_sum = MM(add_epi32)(adler_s1_sum, adler_accum_s1);
    } else if (bytes_since_flush + run < 5500 &&
               (run & (SIMD_WIDTH - 1)) == 0) {
      bytes_since_flush += static_cast<uint16_t>(run);
      uint32_t k = static_cast<uint32_t>(run >> (SIMD_WIDTH == 32 ? 5 : 4));
      adler_s1_sum = MM(add_epi32)(
          adler_s1_sum, MM(mullo_epi32)(adler_accum_s1, MM(set1_epi32)(k)));
    } else {
      flush_adler();
      s2 = static_cast<uint32_t>(
          (s2 + static_cast<uint64_t>(run) * s1) % kAdler32Mod);
      adler_accum_s2 = INT2VEC(s2);
    }
    writer->Write(table.first16_nbits[0], table.first16_bits[0]);
    ForAllRLESymbols(run, [&](size_t len, size_t count) {
      uint32_t bits = (table.dist_bits << table.lz77_length_nbits[len]) |
                      table.lz77_length_bits[len];
      auto nbits = table.lz77_length_nbits[len] + table.dist_nbits;
      while (count--) {
        writer->Write(nbits, bits);
      }
    });
  };

  if (options->predictor > 4 && predictor == 4) {
    // re-use Paeth data
    ProcessRow<0>(bytes_per_line, paeth_data, nullptr, nullptr, nullptr,
                  encode_chunk_cb, adler_chunk_cb, encode_rle_cb, 0);
  } else {
    ProcessRow(predictor, bytes_per_line, current_row_buf, top_buf, left_buf,
               topleft_buf, encode_chunk_cb, adler_chunk_cb, encode_rle_cb,
               raw_bpp);
  }

  flush_adler();
}

static void
CollectSymbolCounts(size_t bytes_per_line, const unsigned char *current_row_buf,
                    const unsigned char *top_buf, const unsigned char *left_buf,
                    const unsigned char *topleft_buf, unsigned char *paeth_data,
                    uint64_t *__restrict symbol_counts,
                    const struct FPNGEOptions *options, size_t raw_bpp = 0) {

  uint32_t c0[256] = {}, c1[256] = {}, c2[256] = {}, c3[256] = {};
  auto encode_chunk_cb = [&](const MIVEC pdata,
                             const size_t bytes_in_vec) FORCE_INLINE_LAMBDA {
    alignas(SIMD_WIDTH) uint8_t predicted_data[SIMD_WIDTH];
    MMSI(store)((MIVEC *)predicted_data, pdata);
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

  auto adler_chunk_cb = [&](const MIVEC, size_t, size_t) {};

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

  if (options->predictor == FPNGE_PREDICTOR_APPROX) {
    // filter selection here seems to be slightly more effective when using the
    // approximate selector; more investigation is probably warranted
    static const HuffmanTable dummy_table;
    uint8_t predictor =
        SelectPredictor(bytes_per_line, current_row_buf, top_buf, left_buf,
                        topleft_buf, paeth_data, dummy_table, options, raw_bpp);
    if (predictor == 4) {
      ProcessRow<0>(bytes_per_line, paeth_data, nullptr, nullptr, nullptr,
                    encode_chunk_cb, adler_chunk_cb, encode_rle_cb, 0);
    } else {
      ProcessRow(predictor, bytes_per_line, current_row_buf, top_buf, left_buf,
                 topleft_buf, encode_chunk_cb, adler_chunk_cb, encode_rle_cb,
                 raw_bpp);
    }
  } else {
    uint8_t predictor = options->predictor > 4 ? 4 : options->predictor;
    ProcessRow(predictor, bytes_per_line, current_row_buf, top_buf, left_buf,
               topleft_buf, encode_chunk_cb, adler_chunk_cb, encode_rle_cb,
               raw_bpp);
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
  size_t crc_start = writer->bytes_written;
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
  size_t crc_end = writer->bytes_written;
  uint32_t crc =
      Crc32().update_final(writer->data + crc_start, crc_end - crc_start);
  AppendBE32(crc, writer);

  if (cicp_colorspace == FPNGE_CICP_PQ) {
    writer->Write(32, 0x04000000);
    writer->Write(32, 0x50434963); // cICP
    writer->Write(32, 0x01001009); // PQ, Rec2020
    writer->Write(32, 0xfe23234d); // CRC
  }
  for (int i = 0; i < num_additional_chunks; i++) {
    AppendBE32(additional_chunks[i].data_size, writer);
    size_t crc_start = writer->bytes_written;
    uint32_t name = 0;
    memcpy(&name, additional_chunks[i].name, 4);
    writer->Write(32, name);
    writer->WriteBytes(additional_chunks[i].data,
                       additional_chunks[i].data_size);
    size_t crc_end = writer->bytes_written;
    uint32_t crc =
        Crc32().update_final(writer->data + crc_start, crc_end - crc_start);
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
  size_t x = 0;
  if (nb_channels == 4 && bytes_per_channel == 1) {
    for (; x + SIMD_WIDTH / 4 <= width; x += SIMD_WIDTH / 4) {
      auto vec = MMSI(loadu)((MIVEC *)(src + x * 4));
      auto shuf = MM(shuffle_epi8)(
          vec, BCAST128(_mm_setr_epi8(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14,
                                      13, 12, 15)));
      MMSI(storeu)((MIVEC *)(dst + x * 4), shuf);
    }
  } else if (nb_channels == 4 && bytes_per_channel == 2) {
    for (; x + SIMD_WIDTH / 8 <= width; x += SIMD_WIDTH / 8) {
      auto vec = MMSI(loadu)((MIVEC *)(src + x * 8));
      auto shuf = MM(shuffle_epi8)(
          vec, BCAST128(_mm_setr_epi8(4, 5, 2, 3, 0, 1, 6, 7, 12, 13, 10, 11, 8,
                                      9, 14, 15)));
      MMSI(storeu)((MIVEC *)(dst + x * 8), shuf);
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
  uint32_t bits;   // 1-bit huffman code | (extra_val << 1)
  uint8_t nbits;   // 1 + extra_bits
};

static NoopDistCode MakeNoopDist(size_t dist, uint32_t huff_bit) {
  static constexpr uint16_t kDistBase[30] = {
      1,    2,    3,    4,    5,    7,    9,    13,    17,    25,
      33,   49,   65,   97,   129,  193,  257,  385,   513,   769,
      1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
  static constexpr uint8_t kDistExtra[30] = {
      0, 0, 0, 0, 1, 1, 2, 2,  3,  3,  4,  4,  5,  5,  6,
      6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
  uint8_t sym = 0;
  for (uint8_t s = 0; s < 30; s++) {
    if (dist >= kDistBase[s]) sym = s;
    else break;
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
      while (bl_count[b] == 0) b--;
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
        len_bits[len] =
            static_cast<uint32_t>(code[sym]) |
            (static_cast<uint32_t>(k) << nbits[sym]);
        len_nbits[len] = static_cast<uint8_t>(nbits[sym] + eb);
      }
    }
  }
};

static void WriteNoopHuffmanCode(const NoopHuffmanTable &table,
                                 const NoopDistCode &dist_left,
                                 const NoopDistCode &dist_up,
                                 bool can_use_up,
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

// zlib-ng adler32_avx2 / SSSE3 dual-accumulator pattern: processes 2*VL bytes
// per iteration with [2*VL..1] weights, two independent vs2 accumulators, a
// single vs1_sum update per 2*VL shifted once at chunk end, and libdeflate /
// zlib-ng partial_hsum (hadd_s1) for psadbw-only vs1 lanes.
static FORCE_INLINE void Adler32RowZeroInit(const unsigned char *__restrict row,
                                            size_t len, uint32_t &r1_out,
                                            uint32_t &r2_out) {
  uint32_t s1 = 0;
  uint32_t s2 = 0;
  const auto vzero = MMSI(setzero)();
  const auto vones = MM(set1_epi16)(1);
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
  while (i + SIMD_WIDTH <= len) {
    size_t blk_end = std::min(len & ~(size_t(SIMD_WIDTH) - 1), i + 5504);
    auto vs1 = INT2VEC(s1);
    auto vs2 = INT2VEC(s2);
    auto vs2_0 = vzero;
    auto vs1_sum = vzero;
    for (; i + 2 * SIMD_WIDTH <= blk_end; i += 2 * SIMD_WIDTH) {
      auto v0 = MMSI(loadu)((const MIVEC *)(row + i));
      auto v1 = MMSI(loadu)((const MIVEC *)(row + i + SIMD_WIDTH));
      auto sad0 = MM(sad_epu8)(v0, vzero);
      auto sad1 = MM(sad_epu8)(v1, vzero);
      vs1_sum = MM(add_epi32)(vs1_sum, vs1);
      vs1 = MM(add_epi32)(vs1, MM(add_epi32)(sad0, sad1));
      vs2 = MM(add_epi32)(
          vs2, MM(madd_epi16)(MM(maddubs_epi16)(v0, dot2v_hi), vones));
      vs2_0 = MM(add_epi32)(
          vs2_0, MM(madd_epi16)(MM(maddubs_epi16)(v1, dot2v_lo), vones));
    }
    vs2 = MM(add_epi32)(MM(add_epi32)(vs2, vs2_0),
                        MM(slli_epi32)(vs1_sum, kShift2VL));
    if (i < blk_end) {
      auto v = MMSI(loadu)((const MIVEC *)(row + i));
      vs2 = MM(add_epi32)(vs2, MM(slli_epi32)(vs1, kShift1VL));
      vs1 = MM(add_epi32)(vs1, MM(sad_epu8)(v, vzero));
      vs2 = MM(add_epi32)(
          vs2, MM(madd_epi16)(MM(maddubs_epi16)(v, dot2v_lo), vones));
      i += SIMD_WIDTH;
    }
    s1 = hadd_s1(vs1) % kAdler32Mod;
    s2 = hadd_adler(vs2) % kAdler32Mod;
  }
  for (; i < len; i++) {
    s1 += row[i];
    s2 += s1;
  }
  r1_out = s1 % kAdler32Mod;
  r2_out = s2 % kAdler32Mod;
}

static size_t EncodeNoopSIMD(size_t bytes_per_channel, size_t num_channels,
                             const void *data, size_t width, size_t row_stride,
                             size_t height, void *output,
                             const struct FPNGEOptions *options) {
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
    swap_buf.resize(bytes_per_line * 2 + SIMD_WIDTH);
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

  // Pass 1: Sample up to 64 evenly-spaced rows to build unrestricted Huffman.
  uint64_t counts[286];
  for (size_t i = 0; i < 286; i++) counts[i] = 1;
  if (height > 0) {
    size_t step = std::max<size_t>(1, height / 64);
    for (size_t y = 0; y < height; y += step) {
      const unsigned char *row = get_row(y, 0);
      const unsigned char *prev = (y > 0 && can_use_up) ? get_row(y - 1, 1) : nullptr;
      counts[0]++; // filter byte
      size_t up_run = 0;
      size_t left_run = 0;
      size_t i = 0;
      const size_t full_end = bytes_per_line & ~(size_t(SIMD_WIDTH) - 1);
      for (; i < full_end; i += SIMD_WIDTH) {
        auto v = MMSI(loadu)((const MIVEC *)(row + i));
        uint32_t eq_up = 0;
        if (prev) {
          eq_up = static_cast<uint32_t>(
              MM(movemask_epi8)(MM(cmpeq_epi8)(v, MMSI(loadu)((const MIVEC *)(prev + i)))));
          if (eq_up == SIMD_MASK) {
            if (left_run) { count_run_syms(left_run, counts); left_run = 0; }
            up_run += SIMD_WIDTH;
            continue;
          }
        }
        uint32_t eq_left = 0;
        if (i >= bpp) {
          eq_left = static_cast<uint32_t>(
              MM(movemask_epi8)(MM(cmpeq_epi8)(v, MMSI(loadu)((const MIVEC *)(row + i - bpp)))));
          if (eq_left == SIMD_MASK) {
            if (up_run) { count_run_syms(up_run, counts); up_run = 0; }
            left_run += SIMD_WIDTH;
            continue;
          }
        }
        size_t start = 0;
        if (up_run) {
          size_t lead = (eq_up & 1u) ? Ctz32((~eq_up) & SIMD_MASK) : 0;
          count_run_syms(up_run + lead, counts);
          up_run = 0;
          start = lead;
        } else if (left_run) {
          size_t lead = (i >= bpp && (eq_left & 1u)) ? Ctz32((~eq_left) & SIMD_MASK) : 0;
          count_run_syms(left_run + lead, counts);
          left_run = 0;
          start = lead;
        }
        size_t avail = SIMD_WIDTH - start;
        size_t t_up = prev ? std::min<size_t>(avail, ClzSimd(~eq_up)) : 0;
        size_t t_left = (i >= bpp) ? std::min<size_t>(avail, ClzSimd(~eq_left)) : 0;
        size_t lit_end = SIMD_WIDTH;
        if (t_up >= min_up_tail && t_up >= t_left) {
          lit_end = SIMD_WIDTH - t_up;
          up_run = t_up;
        } else if (t_left >= 3) {
          lit_end = SIMD_WIDTH - t_left;
          left_run = t_left;
        }
        for (size_t k = start; k < lit_end; k++) {
          counts[row[i + k]]++;
        }
      }
      if (up_run) { count_run_syms(up_run, counts); up_run = 0; }
      if (left_run) { count_run_syms(left_run, counts); left_run = 0; }
      for (; i < bytes_per_line; i++) counts[row[i]]++;
    }
  }

  NoopHuffmanTable table;
  table.Build(counts);

  BitWriter writer;
  writer.data = static_cast<unsigned char *>(output);

  WriteHeader(width, height, bytes_per_channel, num_channels,
              options->cicp_colorspace, options->additional_chunks,
              options->num_additional_chunks, &writer);

  assert(writer.bits_in_buffer == 0);
  size_t chunk_length_pos = writer.bytes_written;
  writer.bytes_written += 4;
  size_t crc_pos = writer.bytes_written;
  writer.Write(32, 0x54414449); // IDAT
  // Standard 32 KiB window zlib header (CMF=0x78, FLG=0x01; 0x7801 % 31 == 0)
  writer.Write(8, 0x78);
  writer.Write(8, 0x01);

  // Single dynamic Huffman block
  writer.Write(3, 0b101);
  WriteNoopHuffmanCode(table, dist_left, dist_up, can_use_up, &writer);

  // Pull BitWriter state into local registers for branchless 64-bit flushing.
  unsigned char *__restrict dst = writer.data + writer.bytes_written;
  uint64_t bitbuf = writer.buffer;
  size_t bitcnt = writer.bits_in_buffer;
  // Normalize so bitcnt is in [0..7]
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
  auto emit_lits = [&](const unsigned char *__restrict p, size_t n) FORCE_INLINE_LAMBDA {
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

  auto emit_match = [&](size_t len, const NoopDistCode &dc) FORCE_INLINE_LAMBDA {
    uint64_t m = static_cast<uint64_t>(len_bits_tbl[len]) |
                 (static_cast<uint64_t>(dc.bits) << len_nbits_tbl[len]);
    bitbuf |= m << bitcnt;
    bitcnt += static_cast<size_t>(len_nbits_tbl[len]) + dc.nbits;
    flush_bytes();
  };

  auto flush_run = [&](size_t &run, const NoopDistCode &dc) FORCE_INLINE_LAMBDA {
    // Emit max-258 chunks while keeping remainder >= 3.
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

  const size_t full_end = bytes_per_line & ~(size_t(SIMD_WIDTH) - 1);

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

    for (; i < full_end; i += SIMD_WIDTH) {
      if (prev && up_run >= SIMD_WIDTH) {
        while (i + 2 * SIMD_WIDTH <= full_end) {
          auto c0 = MM(cmpeq_epi8)(MMSI(loadu)((const MIVEC *)(row + i)),
                                   MMSI(loadu)((const MIVEC *)(prev + i)));
          auto c1 = MM(cmpeq_epi8)(MMSI(loadu)((const MIVEC *)(row + i + SIMD_WIDTH)),
                                   MMSI(loadu)((const MIVEC *)(prev + i + SIMD_WIDTH)));
          if (static_cast<uint32_t>(MM(movemask_epi8)(MMSI(and)(c0, c1))) == SIMD_MASK) {
            up_run += 2 * SIMD_WIDTH;
            i += 2 * SIMD_WIDTH;
          } else {
            break;
          }
        }
        if (i >= full_end) break;
      }
      auto v = MMSI(loadu)((const MIVEC *)(row + i));
      uint32_t eq_up = 0;
      if (prev) {
        eq_up = static_cast<uint32_t>(
            MM(movemask_epi8)(MM(cmpeq_epi8)(v, MMSI(loadu)((const MIVEC *)(prev + i)))));
        if (eq_up == SIMD_MASK) {
          if (left_run) flush_run(left_run, dist_left);
          up_run += SIMD_WIDTH;
          continue;
        }
        all_up = false;
      }
      uint32_t eq_left = 0;
      if (i >= bpp) {
        eq_left = static_cast<uint32_t>(
            MM(movemask_epi8)(MM(cmpeq_epi8)(v, MMSI(loadu)((const MIVEC *)(row + i - bpp)))));
        if (eq_left == SIMD_MASK) {
          if (up_run) flush_run(up_run, dist_up);
          left_run += SIMD_WIDTH;
          continue;
        }
      }

      size_t start = 0;
      if (up_run) {
        size_t lead = (eq_up & 1u) ? Ctz32((~eq_up) & SIMD_MASK) : 0;
        up_run += lead;
        flush_run(up_run, dist_up);
        start = lead;
      } else if (left_run) {
        size_t lead = (i >= bpp && (eq_left & 1u)) ? Ctz32((~eq_left) & SIMD_MASK) : 0;
        left_run += lead;
        flush_run(left_run, dist_left);
        start = lead;
      }

      constexpr uint32_t kTop3Mask = SIMD_WIDTH == 32 ? 0xE0000000u : 0xE000u;
      size_t avail = SIMD_WIDTH - start;
      size_t t_up = (prev && (eq_up & kTop3Mask) == kTop3Mask)
                        ? std::min<size_t>(avail, ClzSimd(~eq_up)) : 0;
      size_t t_left = (i >= bpp && (eq_left & kTop3Mask) == kTop3Mask)
                          ? std::min<size_t>(avail, ClzSimd(~eq_left)) : 0;
      size_t lit_end = SIMD_WIDTH;
      if (t_up >= min_up_tail && t_up >= t_left) {
        lit_end = SIMD_WIDTH - t_up;
        up_run = t_up;
      } else if (t_left >= 3) {
        lit_end = SIMD_WIDTH - t_left;
        left_run = t_left;
      }
      if (lit_end > start) {
        emit_lits(row + i + start, lit_end - start);
      }
    }

    // Scalar tail of row (bytes_per_line % SIMD_WIDTH)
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

    size_t cur_written = static_cast<size_t>(dst - writer.data);
    if (cur_written - crc_pos >= 8192) {
      crc_pos += crc.update(writer.data + crc_pos, cur_written - crc_pos);
    }
  }

  if (up_run) flush_run(up_run, dist_up);

  // EOB (symbol 256)
  bitbuf |= static_cast<uint64_t>(code_tbl[256]) << bitcnt;
  bitcnt += nbits_tbl[256];
  flush_bytes();

  writer.bytes_written = static_cast<size_t>(dst - writer.data);
  writer.buffer = bitbuf;
  writer.bits_in_buffer = bitcnt;
  writer.ZeroPadToByte();

  assert(writer.bits_in_buffer == 0);
  uint32_t adler32 = (s2 << 16) | s1;
  AppendBE32(adler32, &writer);

  size_t data_len = writer.bytes_written - chunk_length_pos - 8;
  writer.data[chunk_length_pos + 0] = data_len >> 24;
  writer.data[chunk_length_pos + 1] = (data_len >> 16) & 0xFF;
  writer.data[chunk_length_pos + 2] = (data_len >> 8) & 0xFF;
  writer.data[chunk_length_pos + 3] = data_len & 0xFF;

  auto final_crc =
      crc.update_final(writer.data + crc_pos, writer.bytes_written - crc_pos);
  AppendBE32(final_crc, &writer);

  // IEND
  writer.Write(32, 0);
  writer.Write(32, 0x444e4549);
  writer.Write(32, 0x826042ae);

  return writer.bytes_written;
}

} // namespace

#ifdef FPNGE_SELF_INCLUDE
static size_t FPNGEEncodeImpl(size_t bytes_per_channel, size_t num_channels,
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

  // allows for padding, and for extra initial space for the "left" pixel for
  // predictors.
  size_t bytes_per_line_buf =
      (bytes_per_line + 4 * bytes_per_channel + SIMD_WIDTH - 1) / SIMD_WIDTH *
      SIMD_WIDTH;

  // Extra space for alignment purposes.
  std::vector<unsigned char> buf(bytes_per_line_buf * 2 + SIMD_WIDTH - 1 +
                                 4 * bytes_per_channel);
  unsigned char *aligned_buf_ptr = buf.data() + 4 * bytes_per_channel;
  aligned_buf_ptr += (intptr_t)aligned_buf_ptr % SIMD_WIDTH
                         ? (SIMD_WIDTH - (intptr_t)aligned_buf_ptr % SIMD_WIDTH)
                         : 0;

  std::vector<unsigned char> pdata_buf;
  unsigned char *aligned_pdata_ptr = nullptr;
  if (options->predictor > 4) {
    pdata_buf.resize(bytes_per_line_buf + SIMD_WIDTH - 1);
    aligned_pdata_ptr = pdata_buf.data();
    aligned_pdata_ptr +=
        (intptr_t)aligned_pdata_ptr % SIMD_WIDTH
            ? (SIMD_WIDTH - (intptr_t)aligned_pdata_ptr % SIMD_WIDTH)
            : 0;
  }

  BitWriter writer;
  writer.data = static_cast<unsigned char *>(output);

  WriteHeader(width, height, bytes_per_channel, num_channels,
              options->cicp_colorspace, options->additional_chunks,
              options->num_additional_chunks, &writer);

  assert(writer.bits_in_buffer == 0);
  size_t chunk_length_pos = writer.bytes_written;
  writer.bytes_written += 4; // Skip space for length.
  size_t crc_pos = writer.bytes_written;
  writer.Write(32, 0x54414449); // IDAT
  // Deflate header
  writer.Write(8, 8);  // deflate with smallest window
  writer.Write(8, 29); // cfm+flg check value

  uint64_t symbol_counts[286] = {};

  // Sample rows in the center of the image.
  size_t y0 = height * (127 - options->huffman_sample) / 256;
  size_t y1 = height * (129 + options->huffman_sample) / 256;
  if (y1 == 0 && height > 0) { // for 1 pixel high images
    y1 = 1;
  }

  const bool can_direct =
      ((FPNGEColorChannelOrder)options->channel_order == FPNGE_ORDER_RGB ||
       num_channels <= 2) &&
      bytes_per_line >= SIMD_WIDTH && row_stride >= SIMD_WIDTH;
  const size_t bpp = bytes_per_channel * num_channels;
  bool touched_buf = false;
  size_t last_copied_y = ~size_t(0);

  for (size_t y = y0; y < y1; y++) {
    const unsigned char *current_row_in =
        static_cast<const unsigned char *>(data) + row_stride * y;
    if (y == y0 && y != 0) {
      continue;
    }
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
      CopyRow(current_row_buf, current_row_in, num_channels, bytes_per_channel,
              (FPNGEColorChannelOrder)options->channel_order, width);
      last_copied_y = y;
      touched_buf = true;
      CollectSymbolCounts(bytes_per_line, current_row_buf, top_buf, left_buf,
                          topleft_buf, aligned_pdata_ptr, symbol_counts,
                          options, 0);
    }
  }

  if (touched_buf) {
    memset(buf.data(), 0, buf.size());
  }

  HuffmanTable huffman_table(symbol_counts);

  // Single block, dynamic huffman
  writer.Write(3, 0b101);
  WriteHuffmanCode(huffman_table, &writer);

  Crc32 crc;
  uint32_t s1 = 1;
  uint32_t s2 = 0;
  for (size_t y = 0; y < height; y++) {
    const unsigned char *current_row_in =
        static_cast<const unsigned char *>(data) + row_stride * y;
    if (can_direct && y >= 2 && y + 1 < height) {
      const unsigned char *prev_row_in = current_row_in - row_stride;
      EncodeOneRow(bytes_per_line, current_row_in, prev_row_in,
                   current_row_in - bpp, prev_row_in - bpp, aligned_pdata_ptr,
                   huffman_table, s1, s2, &writer, options, bpp);
    } else {
      if (can_direct && y >= 3 && y + 1 == height) {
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

      CopyRow(current_row_buf, current_row_in, num_channels, bytes_per_channel,
              (FPNGEColorChannelOrder)options->channel_order, width);

      EncodeOneRow(bytes_per_line, current_row_buf, top_buf, left_buf,
                   topleft_buf, aligned_pdata_ptr, huffman_table, s1, s2,
                   &writer, options, 0);
    }

    if (writer.bytes_written - crc_pos >= 8192) {
      crc_pos +=
          crc.update(writer.data + crc_pos, writer.bytes_written - crc_pos);
    }
  }

  // EOB
  writer.Write(huffman_table.nbits[256], huffman_table.end_bits);

  writer.ZeroPadToByte();
  assert(writer.bits_in_buffer == 0);
  s1 %= kAdler32Mod;
  s2 %= kAdler32Mod;
  uint32_t adler32 = (s2 << 16) | s1;
  AppendBE32(adler32, &writer);

  size_t data_len = writer.bytes_written - chunk_length_pos - 8;
  writer.data[chunk_length_pos + 0] = data_len >> 24;
  writer.data[chunk_length_pos + 1] = (data_len >> 16) & 0xFF;
  writer.data[chunk_length_pos + 2] = (data_len >> 8) & 0xFF;
  writer.data[chunk_length_pos + 3] = data_len & 0xFF;

  auto final_crc =
      crc.update_final(writer.data + crc_pos, writer.bytes_written - crc_pos);
  AppendBE32(final_crc, &writer);

  // IEND
  writer.Write(32, 0);
  writer.Write(32, 0x444e4549);
  writer.Write(32, 0x826042ae);

  return writer.bytes_written;
}

#undef MM
#undef MMSI
#undef MIVEC
#undef BCAST128
#undef INT2VEC
#undef SIMD_WIDTH
#undef SIMD_MASK

#endif // defined(FPNGE_SELF_INCLUDE) || !FPNGE_ENABLE_DYNAMIC_DISPATCH
