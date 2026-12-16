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
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <chrono>

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#define __SSE4_1__ 1
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSE4_1__)
#include <smmintrin.h>
#endif

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "fpnge.h"
#include "lodepng.h"

namespace {

struct MappedFile {
  const unsigned char *data = nullptr;
  size_t size = 0;
#ifdef _WIN32
  HANDLE file = INVALID_HANDLE_VALUE;
  HANDLE mapping = nullptr;
#else
  int fd = -1;
#endif

  MappedFile() = default;
  MappedFile(const MappedFile &) = delete;
  MappedFile &operator=(const MappedFile &) = delete;

  ~MappedFile() { close(); }

  bool open(const char *filename) {
    close();
#ifdef _WIN32
    file = CreateFileA(filename, GENERIC_READ, FILE_SHARE_READ, nullptr,
                       OPEN_EXISTING,
                       FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN,
                       nullptr);
    if (file == INVALID_HANDLE_VALUE) {
      fprintf(stderr, "error opening %s (Win32 error %lu)\n", filename,
              static_cast<unsigned long>(GetLastError()));
      return false;
    }

    LARGE_INTEGER file_size;
    if (!GetFileSizeEx(file, &file_size)) {
      fprintf(stderr, "error getting size of %s (Win32 error %lu)\n", filename,
              static_cast<unsigned long>(GetLastError()));
      close();
      return false;
    }
    if (file_size.QuadPart <= 0) {
      fprintf(stderr, "invalid file size for %s\n", filename);
      close();
      return false;
    }
    const uint64_t u64_size = static_cast<uint64_t>(file_size.QuadPart);
    size = static_cast<size_t>(u64_size);
    if (static_cast<uint64_t>(size) != u64_size) {
      fprintf(stderr, "file too large to map: %s\n", filename);
      close();
      return false;
    }

    mapping = CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mapping) {
      fprintf(stderr, "error mapping %s (Win32 error %lu)\n", filename,
              static_cast<unsigned long>(GetLastError()));
      close();
      return false;
    }

    void *view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
    if (!view) {
      fprintf(stderr, "error mapping view of %s (Win32 error %lu)\n", filename,
              static_cast<unsigned long>(GetLastError()));
      close();
      return false;
    }
    data = static_cast<const unsigned char *>(view);
    return true;
#else
    fd = ::open(filename, O_RDONLY);
    if (fd < 0) {
      fprintf(stderr, "error opening %s: %s\n", filename, strerror(errno));
      return false;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
      fprintf(stderr, "error stating %s: %s\n", filename, strerror(errno));
      close();
      return false;
    }
    if (st.st_size <= 0) {
      fprintf(stderr, "invalid file size for %s\n", filename);
      close();
      return false;
    }
    const uint64_t u64_size = static_cast<uint64_t>(st.st_size);
    size = static_cast<size_t>(u64_size);
    if (static_cast<uint64_t>(size) != u64_size) {
      fprintf(stderr, "file too large to map: %s\n", filename);
      close();
      return false;
    }

    void *view = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (view == MAP_FAILED) {
      fprintf(stderr, "error mapping %s: %s\n", filename, strerror(errno));
      close();
      return false;
    }
#ifdef MADV_SEQUENTIAL
    madvise(view, size, MADV_SEQUENTIAL);
#endif
    data = static_cast<const unsigned char *>(view);
    return true;
#endif
  }

  void close() {
#ifdef _WIN32
    if (data) {
      UnmapViewOfFile(data);
      data = nullptr;
    }
    if (mapping) {
      CloseHandle(mapping);
      mapping = nullptr;
    }
    if (file != INVALID_HANDLE_VALUE) {
      CloseHandle(file);
      file = INVALID_HANDLE_VALUE;
    }
#else
    if (data) {
      munmap(const_cast<unsigned char *>(data), size);
      data = nullptr;
    }
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
#endif
    size = 0;
  }
};

struct OwnedBuffer {
  unsigned char *data = nullptr;

  OwnedBuffer() = default;
  OwnedBuffer(const OwnedBuffer &) = delete;
  OwnedBuffer &operator=(const OwnedBuffer &) = delete;

  ~OwnedBuffer() { free(data); }

  bool alloc(size_t n) {
    free(data);
    data = static_cast<unsigned char *>(malloc(n));
    return data != nullptr;
  }
};

#if defined(__AVX2__) || defined(__SSE4_1__)
inline uint32_t ctz32(uint32_t x) {
#if defined(_MSC_VER) && !defined(__clang__)
  unsigned long idx = 0;
  _BitScanForward(&idx, x);
  return static_cast<uint32_t>(idx);
#else
  return static_cast<uint32_t>(__builtin_ctz(x));
#endif
}
#endif

inline bool is_pnm_space(unsigned char c) {
  return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' ||
         c == '\f';
}

inline bool is_ascii_digit(unsigned char c) {
  return c >= '0' && c <= '9';
}

bool parse_uint_token(const unsigned char *buf, size_t len, size_t *pos,
                      unsigned *out) {
  size_t p = *pos;
  while (p < len) {
    if (buf[p] == '#') {
      while (p < len && buf[p] != '\n') p++;
    } else if (is_pnm_space(buf[p])) {
      p++;
    } else {
      break;
    }
  }
  if (p >= len || !is_ascii_digit(buf[p])) {
    return false;
  }
  uint64_t val = 0;
  while (p < len && is_ascii_digit(buf[p])) {
    val = val * 10 + static_cast<uint64_t>(buf[p] - '0');
    if (val > 0xFFFFFFFFu) {
      return false;
    }
    p++;
  }
  *pos = p;
  *out = static_cast<unsigned>(val);
  return true;
}

bool match_pam_key(const unsigned char *line, size_t line_len, const char *key,
                   size_t key_len) {
  return line_len > key_len && memcmp(line, key, key_len) == 0 &&
         (line[key_len] == ' ' || line[key_len] == '\t');
}

bool parse_pam_uint(const unsigned char *s, size_t len, unsigned *out) {
  size_t q = 0;
  while (q < len && (s[q] == ' ' || s[q] == '\t')) q++;
  if (q >= len || !is_ascii_digit(s[q])) return false;
  uint64_t val = 0;
  while (q < len && is_ascii_digit(s[q])) {
    val = val * 10 + static_cast<uint64_t>(s[q] - '0');
    if (val > 0xFFFFFFFFu) return false;
    q++;
  }
  while (q < len && (s[q] == ' ' || s[q] == '\t')) q++;
  if (q != len) return false;
  *out = static_cast<unsigned>(val);
  return true;
}

bool compute_payload_size(unsigned w, unsigned h, size_t num_c,
                          size_t bytes_per_channel, size_t *pixel_bytes) {
  if (w == 0 || h == 0 || num_c == 0 || num_c > 4 ||
      (bytes_per_channel != 1 && bytes_per_channel != 2)) {
    return false;
  }
  const size_t max_sz = ~size_t{0};
  const size_t pixel_stride = num_c * bytes_per_channel;
  if (static_cast<size_t>(w) > max_sz / pixel_stride) {
    return false;
  }
  const size_t row_stride = static_cast<size_t>(w) * pixel_stride;
  if (static_cast<size_t>(h) > max_sz / row_stride) {
    return false;
  }
  *pixel_bytes = row_stride * static_cast<size_t>(h);
  return true;
}

// SIMD-accelerated rescaling from [0, maxval] (1 <= maxval <= 254) to [0, 255].
// Safe to call in-place (dst == src).
void RescaleSamples8(unsigned char *dst, const unsigned char *src, size_t count,
                     unsigned maxval) {
  size_t i = 0;
#if defined(__AVX2__)
  const __m256 vscale = _mm256_set1_ps(255.0f / static_cast<float>(maxval));
  const __m256 vbias = _mm256_set1_ps(0.5001f);
  for (; i + 16 <= count; i += 16) {
    __m128i lo8 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(src + i));
    __m128i hi8 =
        _mm_loadl_epi64(reinterpret_cast<const __m128i *>(src + i + 8));
    __m256 f0 = _mm256_add_ps(
        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo8)), vscale),
        vbias);
    __m256 f1 = _mm256_add_ps(
        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi8)), vscale),
        vbias);
    __m256i p16 =
        _mm256_packus_epi32(_mm256_cvttps_epi32(f0), _mm256_cvttps_epi32(f1));
    p16 = _mm256_permute4x64_epi64(p16, _MM_SHUFFLE(3, 1, 2, 0));
    __m128i out = _mm_packus_epi16(_mm256_castsi256_si128(p16),
                                   _mm256_extracti128_si256(p16, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), out);
  }
#elif defined(__SSE4_1__)
  const __m128 vscale = _mm_set1_ps(255.0f / static_cast<float>(maxval));
  const __m128 vbias = _mm_set1_ps(0.5001f);
  for (; i + 8 <= count; i += 8) {
    __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(src + i));
    __m128 f0 = _mm_add_ps(
        _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepu8_epi32(raw)), vscale), vbias);
    __m128 f1 = _mm_add_ps(
        _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_srli_si128(raw, 4))),
                   vscale),
        vbias);
    __m128i p16 = _mm_packus_epi32(_mm_cvttps_epi32(f0), _mm_cvttps_epi32(f1));
    __m128i out = _mm_packus_epi16(p16, p16);
    _mm_storel_epi64(reinterpret_cast<__m128i *>(dst + i), out);
  }
#endif
  for (; i < count; i++) {
    unsigned v =
        (static_cast<unsigned>(src[i]) * 255u + (maxval / 2u)) / maxval;
    dst[i] = static_cast<unsigned char>(v > 255u ? 255u : v);
  }
}

// SIMD-accelerated rescaling from big-endian [0, maxval] (256 <= maxval <=
// 65534) to big-endian [0, 65535]. Safe to call in-place (dst == src).
void RescaleSamples16BE(unsigned char *dst, const unsigned char *src,
                        size_t count, unsigned maxval) {
  size_t i = 0;
#if defined(__AVX2__)
  const __m256d vscale = _mm256_set1_pd(65535.0 / static_cast<double>(maxval));
  const __m256d vbias = _mm256_set1_pd(0.5 + 1e-9);
  const __m128i bswap16 =
      _mm_setr_epi8(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14);
  for (; i + 8 <= count; i += 8) {
    __m128i raw =
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i * 2));
    __m128i le = _mm_shuffle_epi8(raw, bswap16);
    __m256d d0 = _mm256_add_pd(
        _mm256_mul_pd(_mm256_cvtepi32_pd(_mm_cvtepu16_epi32(le)), vscale),
        vbias);
    __m256d d1 = _mm256_add_pd(
        _mm256_mul_pd(
            _mm256_cvtepi32_pd(_mm_cvtepu16_epi32(_mm_srli_si128(le, 8))),
            vscale),
        vbias);
    __m128i p16 =
        _mm_packus_epi32(_mm256_cvttpd_epi32(d0), _mm256_cvttpd_epi32(d1));
    __m128i be = _mm_shuffle_epi8(p16, bswap16);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i * 2), be);
  }
#elif defined(__SSE4_1__)
  const __m128d vscale = _mm_set1_pd(65535.0 / static_cast<double>(maxval));
  const __m128d vbias = _mm_set1_pd(0.5 + 1e-9);
  const __m128i bswap16 =
      _mm_setr_epi8(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14);
  for (; i + 4 <= count; i += 4) {
    __m128i raw =
        _mm_loadl_epi64(reinterpret_cast<const __m128i *>(src + i * 2));
    __m128i le = _mm_shuffle_epi8(raw, bswap16);
    __m128i i32 = _mm_cvtepu16_epi32(le);
    __m128d d0 = _mm_add_pd(_mm_mul_pd(_mm_cvtepi32_pd(i32), vscale), vbias);
    __m128d d1 = _mm_add_pd(
        _mm_mul_pd(_mm_cvtepi32_pd(_mm_srli_si128(i32, 8)), vscale), vbias);
    __m128i out_i32 =
        _mm_unpacklo_epi64(_mm_cvttpd_epi32(d0), _mm_cvttpd_epi32(d1));
    __m128i p16 = _mm_packus_epi32(out_i32, out_i32);
    __m128i be = _mm_shuffle_epi8(p16, bswap16);
    _mm_storel_epi64(reinterpret_cast<__m128i *>(dst + i * 2), be);
  }
#endif
  for (; i < count; i++) {
    unsigned s = (static_cast<unsigned>(src[i * 2]) << 8) | src[i * 2 + 1];
    unsigned v = (s * 65535u + (maxval / 2u)) / maxval;
    if (v > 65535u) v = 65535u;
    dst[i * 2] = static_cast<unsigned char>(v >> 8);
    dst[i * 2 + 1] = static_cast<unsigned char>(v & 0xFFu);
  }
}

// SIMD-accelerated ASCII decimal parser for plain PGM (P2) and plain PPM (P3).
template <size_t BytesPerChannel>
bool ParseAsciiSamplesImpl(const unsigned char *buf, size_t len, size_t pos,
                           unsigned maxval, unsigned char *dst,
                           size_t num_samples) {
  size_t out_idx = 0;

  auto store_val = [dst, &out_idx](unsigned val) {
    if (BytesPerChannel == 1) {
      dst[out_idx] = static_cast<unsigned char>(val);
    } else {
      dst[out_idx * 2] = static_cast<unsigned char>(val >> 8);
      dst[out_idx * 2 + 1] = static_cast<unsigned char>(val & 0xFFu);
    }
    out_idx++;
  };

#if defined(__AVX2__)
  const __m256i v_zero = _mm256_set1_epi8('0');
  const __m256i v_ge0 = _mm256_set1_epi8('0' - 1);
  const __m256i v_le9 = _mm256_set1_epi8('9' + 1);
  const __m256i v_space = _mm256_set1_epi8(' ');
  const __m256i v_tab_m1 = _mm256_set1_epi8(8);
  const __m256i v_cr_p1 = _mm256_set1_epi8(14);

  while (out_idx < num_samples && pos + 32 <= len) {
    __m256i v =
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(buf + pos));
    __m256i is_digit = _mm256_and_si256(_mm256_cmpgt_epi8(v, v_ge0),
                                        _mm256_cmpgt_epi8(v_le9, v));
    __m256i is_ws = _mm256_or_si256(
        _mm256_cmpeq_epi8(v, v_space),
        _mm256_and_si256(_mm256_cmpgt_epi8(v, v_tab_m1),
                         _mm256_cmpgt_epi8(v_cr_p1, v)));
    uint32_t valid_mask = static_cast<uint32_t>(
        _mm256_movemask_epi8(_mm256_or_si256(is_digit, is_ws)));
    if (valid_mask != 0xFFFFFFFFu) {
      unsigned val = 0;
      if (!parse_uint_token(buf, len, &pos, &val) || val > maxval ||
          (pos < len && !is_pnm_space(buf[pos]) && buf[pos] != '#')) {
        return false;
      }
      store_val(val);
      continue;
    }

    uint32_t digit_mask =
        static_cast<uint32_t>(_mm256_movemask_epi8(is_digit));
    if (digit_mask == 0) {
      pos += 32;
      continue;
    }

    alignas(32) unsigned char d[32];
    _mm256_store_si256(reinterpret_cast<__m256i *>(d),
                       _mm256_sub_epi8(v, v_zero));

    uint32_t rem = digit_mask;
    bool span_at_zero = false;
    while (rem != 0 && out_idx < num_samples) {
      uint32_t start = ctz32(rem);
      uint32_t non_digits = (~digit_mask) >> start;
      if (non_digits == 0) {
        if (start == 0) {
          span_at_zero = true;
        } else {
          pos += start;
        }
        break;
      }
      uint32_t tok_len = ctz32(non_digits);
      unsigned val = 0;
      if (tok_len == 1) {
        val = d[start];
      } else if (tok_len == 2) {
        val = static_cast<unsigned>(d[start]) * 10u + d[start + 1];
      } else if (tok_len == 3) {
        val = static_cast<unsigned>(d[start]) * 100u +
              static_cast<unsigned>(d[start + 1]) * 10u + d[start + 2];
      } else if (tok_len == 4) {
        val = static_cast<unsigned>(d[start]) * 1000u +
              static_cast<unsigned>(d[start + 1]) * 100u +
              static_cast<unsigned>(d[start + 2]) * 10u + d[start + 3];
      } else if (tok_len == 5) {
        val = static_cast<unsigned>(d[start]) * 10000u +
              static_cast<unsigned>(d[start + 1]) * 1000u +
              static_cast<unsigned>(d[start + 2]) * 100u +
              static_cast<unsigned>(d[start + 3]) * 10u + d[start + 4];
      } else {
        uint64_t acc = 0;
        for (uint32_t k = 0; k < tok_len; k++) {
          acc = acc * 10u + d[start + k];
          if (acc > maxval) return false;
        }
        val = static_cast<unsigned>(acc);
      }
      if (val > maxval) {
        return false;
      }
      store_val(val);
      uint32_t end = start + tok_len;
      rem &= ~((uint32_t{1} << end) - 1u);
    }

    if (span_at_zero) {
      unsigned val = 0;
      if (!parse_uint_token(buf, len, &pos, &val) || val > maxval ||
          (pos < len && !is_pnm_space(buf[pos]) && buf[pos] != '#')) {
        return false;
      }
      store_val(val);
    } else if (rem == 0) {
      pos += 32;
    }
  }
#elif defined(__SSE4_1__)
  const __m128i v_zero = _mm_set1_epi8('0');
  const __m128i v_ge0 = _mm_set1_epi8('0' - 1);
  const __m128i v_le9 = _mm_set1_epi8('9' + 1);
  const __m128i v_space = _mm_set1_epi8(' ');
  const __m128i v_tab_m1 = _mm_set1_epi8(8);
  const __m128i v_cr_p1 = _mm_set1_epi8(14);

  while (out_idx < num_samples && pos + 16 <= len) {
    __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(buf + pos));
    __m128i is_digit =
        _mm_and_si128(_mm_cmpgt_epi8(v, v_ge0), _mm_cmpgt_epi8(v_le9, v));
    __m128i is_ws = _mm_or_si128(
        _mm_cmpeq_epi8(v, v_space),
        _mm_and_si128(_mm_cmpgt_epi8(v, v_tab_m1), _mm_cmpgt_epi8(v_cr_p1, v)));
    uint32_t valid_mask = static_cast<uint32_t>(
        _mm_movemask_epi8(_mm_or_si128(is_digit, is_ws)));
    if (valid_mask != 0xFFFFu) {
      unsigned val = 0;
      if (!parse_uint_token(buf, len, &pos, &val) || val > maxval ||
          (pos < len && !is_pnm_space(buf[pos]) && buf[pos] != '#')) {
        return false;
      }
      store_val(val);
      continue;
    }

    uint32_t digit_mask = static_cast<uint32_t>(_mm_movemask_epi8(is_digit));
    if (digit_mask == 0) {
      pos += 16;
      continue;
    }

    alignas(16) unsigned char d[16];
    _mm_store_si128(reinterpret_cast<__m128i *>(d), _mm_sub_epi8(v, v_zero));

    uint32_t rem = digit_mask;
    bool span_at_zero = false;
    while (rem != 0 && out_idx < num_samples) {
      uint32_t start = ctz32(rem);
      uint32_t non_digits = ((~digit_mask) & 0xFFFFu) >> start;
      if (non_digits == 0) {
        if (start == 0) {
          span_at_zero = true;
        } else {
          pos += start;
        }
        break;
      }
      uint32_t tok_len = ctz32(non_digits);
      unsigned val = 0;
      if (tok_len == 1) {
        val = d[start];
      } else if (tok_len == 2) {
        val = static_cast<unsigned>(d[start]) * 10u + d[start + 1];
      } else if (tok_len == 3) {
        val = static_cast<unsigned>(d[start]) * 100u +
              static_cast<unsigned>(d[start + 1]) * 10u + d[start + 2];
      } else if (tok_len == 4) {
        val = static_cast<unsigned>(d[start]) * 1000u +
              static_cast<unsigned>(d[start + 1]) * 100u +
              static_cast<unsigned>(d[start + 2]) * 10u + d[start + 3];
      } else if (tok_len == 5) {
        val = static_cast<unsigned>(d[start]) * 10000u +
              static_cast<unsigned>(d[start + 1]) * 1000u +
              static_cast<unsigned>(d[start + 2]) * 100u +
              static_cast<unsigned>(d[start + 3]) * 10u + d[start + 4];
      } else {
        uint64_t acc = 0;
        for (uint32_t k = 0; k < tok_len; k++) {
          acc = acc * 10u + d[start + k];
          if (acc > maxval) return false;
        }
        val = static_cast<unsigned>(acc);
      }
      if (val > maxval) {
        return false;
      }
      store_val(val);
      uint32_t end = start + tok_len;
      rem &= ~((uint32_t{1} << end) - 1u);
    }

    if (span_at_zero) {
      unsigned val = 0;
      if (!parse_uint_token(buf, len, &pos, &val) || val > maxval ||
          (pos < len && !is_pnm_space(buf[pos]) && buf[pos] != '#')) {
        return false;
      }
      store_val(val);
    } else if (rem == 0) {
      pos += 16;
    }
  }
#endif

  while (out_idx < num_samples) {
    unsigned val = 0;
    if (!parse_uint_token(buf, len, &pos, &val) || val > maxval ||
        (pos < len && !is_pnm_space(buf[pos]) && buf[pos] != '#')) {
      return false;
    }
    store_val(val);
  }
  return true;
}

bool ParsePNM(const unsigned char *buf, size_t len, unsigned *w, unsigned *h,
              size_t *num_c, size_t *bytes_per_channel,
              OwnedBuffer *owned_pixels, const unsigned char **pixels) {
  *w = 0;
  *h = 0;
  *num_c = 0;
  *bytes_per_channel = 0;
  *pixels = nullptr;

  if (len < 3 || buf[0] != 'P') {
    return false;
  }

  unsigned maxval = 0;
  size_t pos = 2;
  size_t pixel_bytes = 0;
  bool is_ascii = false;

  if (buf[1] == '2' || buf[1] == '3' || buf[1] == '5' || buf[1] == '6') {
    if (!is_pnm_space(buf[pos]) && buf[pos] != '#') {
      return false;
    }
    is_ascii = (buf[1] == '2' || buf[1] == '3');
    *num_c = (buf[1] == '2' || buf[1] == '5') ? 1 : 3;

    if (!parse_uint_token(buf, len, &pos, w) || pos >= len ||
        (!is_pnm_space(buf[pos]) && buf[pos] != '#')) {
      return false;
    }
    if (!parse_uint_token(buf, len, &pos, h) || pos >= len ||
        (!is_pnm_space(buf[pos]) && buf[pos] != '#')) {
      return false;
    }
    if (!parse_uint_token(buf, len, &pos, &maxval)) {
      return false;
    }
    if (maxval == 0 || maxval > 65535) {
      return false;
    }
    *bytes_per_channel = (maxval > 255) ? 2 : 1;

    if (!compute_payload_size(*w, *h, *num_c, *bytes_per_channel,
                              &pixel_bytes)) {
      return false;
    }

    if (is_ascii) {
      if (pos >= len || (!is_pnm_space(buf[pos]) && buf[pos] != '#')) {
        return false;
      }
    } else {
      if (pos < len && buf[pos] == '#') {
        while (pos < len && buf[pos] != '\n') pos++;
      }
      if (pos >= len || !is_pnm_space(buf[pos])) {
        return false;
      }
      // Consume the single whitespace separator (or CRLF if the file size
      // matches the exact payload after \r\n).
      if (buf[pos] == '\r' && pos + 1 < len && buf[pos + 1] == '\n' &&
          (len - (pos + 2)) == pixel_bytes) {
        pos += 2;
      } else {
        pos += 1;
      }
      if (len - pos < pixel_bytes) {
        return false;
      }
    }
  } else if (buf[1] == '7') {
    if (buf[pos] == '\r') pos++;
    if (pos >= len || buf[pos] != '\n') {
      return false;
    }
    pos++;

    bool endhdr = false;
    while (pos < len) {
      size_t line_start = pos;
      while (pos < len && buf[pos] != '\n') pos++;
      if (pos >= len) {
        return false;
      }
      size_t line_end = pos;
      pos++; // Consume '\n'
      if (line_end > line_start && buf[line_end - 1] == '\r') {
        line_end--;
      }

      size_t s = line_start;
      while (s < line_end && (buf[s] == ' ' || buf[s] == '\t')) s++;
      if (s == line_end || buf[s] == '#') {
        continue;
      }

      const unsigned char *line = buf + s;
      size_t line_len = line_end - s;

      if (line_len >= 6 && memcmp(line, "ENDHDR", 6) == 0) {
        size_t q = 6;
        while (q < line_len && (line[q] == ' ' || line[q] == '\t')) q++;
        if (q == line_len) {
          endhdr = true;
          break;
        }
      }

      if (match_pam_key(line, line_len, "WIDTH", 5)) {
        if (!parse_pam_uint(line + 5, line_len - 5, w)) return false;
      } else if (match_pam_key(line, line_len, "HEIGHT", 6)) {
        if (!parse_pam_uint(line + 6, line_len - 6, h)) return false;
      } else if (match_pam_key(line, line_len, "DEPTH", 5)) {
        unsigned depth = 0;
        if (!parse_pam_uint(line + 5, line_len - 5, &depth)) return false;
        *num_c = depth;
      } else if (match_pam_key(line, line_len, "MAXVAL", 6)) {
        if (!parse_pam_uint(line + 6, line_len - 6, &maxval)) return false;
      }
    }
    if (!endhdr || maxval == 0 || maxval > 65535) {
      return false;
    }
    *bytes_per_channel = (maxval > 255) ? 2 : 1;

    if (!compute_payload_size(*w, *h, *num_c, *bytes_per_channel,
                              &pixel_bytes)) {
      return false;
    }
    if (len - pos < pixel_bytes) {
      return false;
    }
  } else {
    return false;
  }

  const size_t num_samples = pixel_bytes / *bytes_per_channel;
  const bool needs_rescale = (maxval != 255 && maxval != 65535);

  if (is_ascii) {
    if (!owned_pixels->alloc(pixel_bytes)) {
      return false;
    }
    bool ok = (*bytes_per_channel == 1)
                  ? ParseAsciiSamplesImpl<1>(buf, len, pos, maxval,
                                             owned_pixels->data, num_samples)
                  : ParseAsciiSamplesImpl<2>(buf, len, pos, maxval,
                                             owned_pixels->data, num_samples);
    if (!ok) {
      return false;
    }
    if (needs_rescale) {
      if (*bytes_per_channel == 1) {
        RescaleSamples8(owned_pixels->data, owned_pixels->data, num_samples,
                        maxval);
      } else {
        RescaleSamples16BE(owned_pixels->data, owned_pixels->data, num_samples,
                           maxval);
      }
    }
    *pixels = owned_pixels->data;
  } else if (needs_rescale) {
    if (!owned_pixels->alloc(pixel_bytes)) {
      return false;
    }
    if (*bytes_per_channel == 1) {
      RescaleSamples8(owned_pixels->data, buf + pos, num_samples, maxval);
    } else {
      RescaleSamples16BE(owned_pixels->data, buf + pos, num_samples, maxval);
    }
    *pixels = owned_pixels->data;
  } else {
    // Fast path: standard binary P5/P6/P7 (MAXVAL 255 or 65535) is already in
    // PNG-native packed big-endian layout; hand mapped memory directly to fpnge
    // with zero copies.
    *pixels = buf + pos;
  }

  return true;
}

bool DecodePNG(const unsigned char *buf, size_t len, unsigned *w, unsigned *h,
               size_t *num_c, size_t *bytes_per_channel,
               OwnedBuffer *owned_pixels, const unsigned char **pixels) {
  LodePNGState state;
  lodepng_state_init(&state);

  unsigned error = lodepng_inspect(w, h, &state, buf, len);
  if (error) {
    fprintf(stderr, "lodepng error %u: %s\n", error, lodepng_error_text(error));
    lodepng_state_cleanup(&state);
    return false;
  }

  LodePNGColorType ctype = state.info_png.color.colortype;
  bool has_alpha = (ctype == LCT_RGBA || ctype == LCT_GREY_ALPHA);
  bool is_hbd = (state.info_png.color.bitdepth > 8);
  if (len >= 8 && lodepng_chunk_find_const(buf + 8, buf + len, "tRNS")) {
    has_alpha = true;
  }

  LodePNGColorType out_type;
  if (ctype == LCT_GREY && !has_alpha) {
    out_type = LCT_GREY;
    *num_c = 1;
  } else if (ctype == LCT_GREY_ALPHA || (ctype == LCT_GREY && has_alpha)) {
    out_type = LCT_GREY_ALPHA;
    *num_c = 2;
  } else if (has_alpha) {
    out_type = LCT_RGBA;
    *num_c = 4;
  } else {
    out_type = LCT_RGB;
    *num_c = 3;
  }
  lodepng_state_cleanup(&state);

  unsigned char *decoded = nullptr;
  error = lodepng_decode_memory(&decoded, w, h, buf, len, out_type,
                                is_hbd ? 16 : 8);
  if (error) {
    fprintf(stderr, "lodepng error %u: %s\n", error, lodepng_error_text(error));
    free(decoded);
    return false;
  }

  free(owned_pixels->data);
  owned_pixels->data = decoded;
  *bytes_per_channel = is_hbd ? 2 : 1;
  *pixels = decoded;
  return true;
}

int print_usage(const char *app) {
  fprintf(stderr, "Usage: %s [options] in.png/ppm/pgm/pam out.png\n", app);
  fprintf(stderr, "  -0..%d  compression level (default %d, 0=uncompressed)\n",
          FPNGE_COMPRESS_LEVEL_BEST, FPNGE_COMPRESS_LEVEL_DEFAULT);
  fprintf(stderr, "  -r<n>  run <n> repetitions and report\n");
  fprintf(stderr, "  -t<n>  number of threads (0=auto, 1=single-threaded, 2..16)\n");
  fprintf(stderr, "  -pq    reinterpret input pixels as PQ and add a cICP "
                  "chunk; can be used to make HDR PNGs\n");
  return 1;
}

} // namespace

int main(int argc, char **argv) {
  const char *app = (argc > 0 && argv[0]) ? argv[0] : "fpnge";
  if (argc < 3) {
    return print_usage(app);
  }

  int comp_level = FPNGE_COMPRESS_LEVEL_DEFAULT;
  size_t num_reps = 0;
  int cicp_colorspace = FPNGE_CICP_NONE;

  int arg_p = 1;
  for (; arg_p < argc; arg_p++) {
    if (strcmp(argv[arg_p], "--") == 0) {
      arg_p++;
      break;
    }
    if (argv[arg_p][0] != '-')
      break;
    char opt = argv[arg_p][1];
    if (opt >= '0' && opt <= '0' + FPNGE_COMPRESS_LEVEL_BEST &&
        argv[arg_p][2] == '\0') {
      comp_level = opt - '0';
    } else if (opt == 'r') {
      const char *val = argv[arg_p] + 2;
      if (*val < '0' || *val > '9') {
        return print_usage(app);
      }
      errno = 0;
      char *end = nullptr;
      unsigned long long parsed = strtoull(val, &end, 10);
      if (errno == ERANGE || end == val || *end != '\0' || parsed > SIZE_MAX) {
        return print_usage(app);
      }
      num_reps = static_cast<size_t>(parsed);
    } else if (opt == 't') {
      const char *val = argv[arg_p] + 2;
      if (*val < '0' || *val > '9') {
        return print_usage(app);
      }
      errno = 0;
      char *end = nullptr;
      unsigned long long parsed = strtoull(val, &end, 10);
      if (errno == ERANGE || end == val || *end != '\0' || parsed > 16) {
        return print_usage(app);
      }
      FPNGESetNumThreads(static_cast<size_t>(parsed));
    } else if (strcmp(argv[arg_p], "-pq") == 0) {
      cicp_colorspace = FPNGE_CICP_PQ;
    } else {
      return print_usage(app);
    }
  }

  if (arg_p + 2 != argc) {
    return print_usage(app);
  }

  const char *in = argv[arg_p];
  const char *out = argv[arg_p + 1];
  struct FPNGEOptions options;
  FPNGEFillOptions(&options, comp_level, cicp_colorspace);

  MappedFile mapped;
  if (!mapped.open(in)) {
    return 1;
  }

  unsigned width = 0, height = 0;
  size_t num_c = 0;
  size_t bytes_per_channel = 0;
  OwnedBuffer owned_pixels;
  const unsigned char *pixels = nullptr;

  static constexpr unsigned char kPngMagic[8] = {137, 80, 78, 71, 13, 10, 26, 10};
  const bool is_png =
      (mapped.size >= 8 && memcmp(mapped.data, kPngMagic, 8) == 0);

  if (is_png) {
    if (!DecodePNG(mapped.data, mapped.size, &width, &height, &num_c,
                   &bytes_per_channel, &owned_pixels, &pixels)) {
      return 1;
    }
  } else if (!ParsePNM(mapped.data, mapped.size, &width, &height, &num_c,
                       &bytes_per_channel, &owned_pixels, &pixels)) {
    fprintf(stderr, "error parsing PNG or PNM/PAM (P2/P3/P5/P6/P7) from %s\n",
            in);
    return 1;
  }

  const size_t row_stride =
      static_cast<size_t>(width) * num_c * bytes_per_channel;
  const size_t alloc_size =
      FPNGEOutputAllocSize(bytes_per_channel, num_c, width, height, &options);
  if (alloc_size == 0) {
    fprintf(stderr, "invalid image dimensions or allocation overflow\n");
    return 1;
  }
  void *encoded = malloc(alloc_size);
  if (!encoded) {
    fprintf(stderr, "error allocating %zu bytes for output\n", alloc_size);
    return 1;
  }

  size_t encoded_size = 0;
  if (num_reps > 0) {
    auto start = std::chrono::steady_clock::now();
    for (size_t i = 0; i < num_reps; i++) {
      encoded_size = FPNGEEncode(bytes_per_channel, num_c, pixels, width,
                                 row_stride, height, encoded, alloc_size,
                                 &options);
      if (encoded_size == 0) {
        break;
      }
    }
    auto stop = std::chrono::steady_clock::now();
    if (encoded_size != 0) {
      double us =
          std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start)
              .count() /
          1000.0;
      double total_pixels = static_cast<double>(width) *
                            static_cast<double>(height) *
                            static_cast<double>(num_reps);
      double mps = us > 0.0 ? total_pixels / us : 0.0;
      fprintf(stderr, "%10.3f MP/s\n", mps);
      fprintf(stderr, "%10.3f bits/pixel\n",
              encoded_size * 8.0 / double(width) / double(height));
    }
  } else {
    encoded_size = FPNGEEncode(bytes_per_channel, num_c, pixels, width,
                               row_stride, height, encoded, alloc_size,
                               &options);
  }
  if (encoded_size == 0) {
    fprintf(stderr, "error encoding PNG\n");
    free(encoded);
    return 1;
  }

  FILE *o = fopen(out, "wb");
  if (!o) {
    fprintf(stderr, "error opening %s: %s\n", out, strerror(errno));
    free(encoded);
    return 1;
  }
  int write_ok = fwrite(encoded, 1, encoded_size, o) == encoded_size;
  if (!write_ok) {
    fprintf(stderr, "error writing to %s: %s\n", out, strerror(errno));
  }
  if (fclose(o) != 0) {
    if (write_ok) {
      fprintf(stderr, "error closing %s: %s\n", out, strerror(errno));
    }
    write_ok = 0;
  }
  free(encoded);

  return write_ok ? 0 : 1;
}
