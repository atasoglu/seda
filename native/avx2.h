// The AVX-512 intrinsics used by seda.cpp, on two 256-bit vectors, for processors without AVX-512.
// Only what that file needs. Included before it by the build (see CMakeLists.txt).
#pragma once
#include <immintrin.h>
#include <cstdint>
#include <cstring>
struct F16 { __m256 a, b; };
struct I16 { __m256i a, b; };
#define S static inline
S F16 s_setzero_ps() { return {_mm256_setzero_ps(), _mm256_setzero_ps()}; }
S F16 s_set1_ps(float x) { const __m256 v = _mm256_set1_ps(x); return {v, v}; }
S F16 s_loadu_ps(const float * p) { return {_mm256_loadu_ps(p), _mm256_loadu_ps(p + 8)}; }
S void s_storeu_ps(float * p, F16 x) { _mm256_storeu_ps(p, x.a); _mm256_storeu_ps(p + 8, x.b); }
S F16 s_add_ps(F16 x, F16 y) { return {_mm256_add_ps(x.a, y.a), _mm256_add_ps(x.b, y.b)}; }
S F16 s_sub_ps(F16 x, F16 y) { return {_mm256_sub_ps(x.a, y.a), _mm256_sub_ps(x.b, y.b)}; }
S F16 s_mul_ps(F16 x, F16 y) { return {_mm256_mul_ps(x.a, y.a), _mm256_mul_ps(x.b, y.b)}; }
S F16 s_div_ps(F16 x, F16 y) { return {_mm256_div_ps(x.a, y.a), _mm256_div_ps(x.b, y.b)}; }
S F16 s_max_ps(F16 x, F16 y) { return {_mm256_max_ps(x.a, y.a), _mm256_max_ps(x.b, y.b)}; }
S F16 s_min_ps(F16 x, F16 y) { return {_mm256_min_ps(x.a, y.a), _mm256_min_ps(x.b, y.b)}; }
S F16 s_abs_ps(F16 x) { const __m256 m = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)); return {_mm256_and_ps(x.a, m), _mm256_and_ps(x.b, m)}; }
S F16 s_fmadd_ps(F16 x, F16 y, F16 z) { return {_mm256_fmadd_ps(x.a, y.a, z.a), _mm256_fmadd_ps(x.b, y.b, z.b)}; }
S F16 s_fnmadd_ps(F16 x, F16 y, F16 z) { return {_mm256_fnmadd_ps(x.a, y.a, z.a), _mm256_fnmadd_ps(x.b, y.b, z.b)}; }

S __m256i s_lanes(unsigned k) { const __m256i bit = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128); return _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32((int) k), bit), bit); }
S F16 s_pick(unsigned k, F16 yes, F16 no) { return {_mm256_blendv_ps(no.a, yes.a, _mm256_castsi256_ps(s_lanes(k & 255))), _mm256_blendv_ps(no.b, yes.b, _mm256_castsi256_ps(s_lanes(k >> 8 & 255)))}; }
S F16 s_maskz_loadu_ps(__mmask16 k, const float * p) { return {_mm256_maskload_ps(p, s_lanes(k & 255)), _mm256_maskload_ps(p + 8, s_lanes(k >> 8 & 255))}; }
S void s_mask_storeu_ps(float * p, __mmask16 k, F16 x) { _mm256_maskstore_ps(p, s_lanes(k & 255), x.a); _mm256_maskstore_ps(p + 8, s_lanes(k >> 8 & 255), x.b); }
S F16 s_mask_add_ps(F16 s, __mmask16 k, F16 x, F16 y) { return s_pick(k, s_add_ps(x, y), s); }
S F16 s_mask_max_ps(F16 s, __mmask16 k, F16 x, F16 y) { return s_pick(k, s_max_ps(x, y), s); }
template <int OP> S __mmask16 s_cmp(F16 x, F16 y) { return (__mmask16) (_mm256_movemask_ps(_mm256_cmp_ps(x.a, y.a, OP)) | _mm256_movemask_ps(_mm256_cmp_ps(x.b, y.b, OP)) << 8); }
S float s_reduce_max_ps(F16 x) { float t[8]; _mm256_storeu_ps(t, _mm256_max_ps(x.a, x.b)); float m = t[0]; for (float v : t) m = v > m ? v : m; return m; }
S float s_reduce_add_ps(F16 x) { float t[8], m = 0; _mm256_storeu_ps(t, _mm256_add_ps(x.a, x.b)); for (float v : t) m += v; return m; }

S F16 s_nearest(F16 x) { const int R = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC; return {_mm256_round_ps(x.a, R), _mm256_round_ps(x.b, R)}; }
S __m256 s_scale(__m256 x, __m256 k) { return _mm256_mul_ps(x, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23))); }
S F16 s_scalef_ps(F16 x, F16 k) { return {s_scale(x.a, k.a), s_scale(x.b, k.b)}; }   // k is an integer in [-126, 127]
S __m256 s_exponent(__m256 x) { return _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(_mm256_srli_epi32(_mm256_castps_si256(x), 23), _mm256_set1_epi32(255)), _mm256_set1_epi32(127))); }
S F16 s_getexp_ps(F16 x) { return {s_exponent(x.a), s_exponent(x.b)}; }              // normal, positive x
S __m256 s_mantissa(__m256 x) {                                                      // in [0.75, 1.5)
    const __m256i f = _mm256_and_si256(_mm256_castps_si256(x), _mm256_set1_epi32(0x7fffff)), up = _mm256_and_si256(_mm256_srli_epi32(f, 22), _mm256_set1_epi32(1));
    return _mm256_castsi256_ps(_mm256_or_si256(f, _mm256_slli_epi32(_mm256_sub_epi32(_mm256_set1_epi32(127), up), 23)));
}
S F16 s_mant(F16 x) { return {s_mantissa(x.a), s_mantissa(x.b)}; }

S I16 s_setzero_si512() { return {_mm256_setzero_si256(), _mm256_setzero_si256()}; }
S I16 s_set1_epi32(int x) { const __m256i v = _mm256_set1_epi32(x); return {v, v}; }
S I16 s_loadu_si512(const void * p) { return {_mm256_loadu_si256((const __m256i *) p), _mm256_loadu_si256((const __m256i *) p + 1)}; }
S I16 s_add_epi32(I16 x, I16 y) { return {_mm256_add_epi32(x.a, y.a), _mm256_add_epi32(x.b, y.b)}; }
S I16 s_sub_epi32(I16 x, I16 y) { return {_mm256_sub_epi32(x.a, y.a), _mm256_sub_epi32(x.b, y.b)}; }
S F16 s_cvtepi32_ps(I16 x) { return {_mm256_cvtepi32_ps(x.a), _mm256_cvtepi32_ps(x.b)}; }
S I16 s_cvtps_epi32(F16 x) { return {_mm256_cvtps_epi32(x.a), _mm256_cvtps_epi32(x.b)}; }
S __m256i s_dot(__m256i s, __m256i u, __m256i i) {                                    // exact: u8 x s8 widened to 16 bits, unlike maddubs, which saturates
    const __m256i even = _mm256_set1_epi16(255);
    const __m256i lo = _mm256_madd_epi16(_mm256_and_si256(u, even), _mm256_srai_epi16(_mm256_slli_epi16(i, 8), 8));
    const __m256i hi = _mm256_madd_epi16(_mm256_srli_epi16(u, 8), _mm256_srai_epi16(i, 8));
    return _mm256_add_epi32(s, _mm256_add_epi32(lo, hi));
}
S I16 s_dpbusd_epi32(I16 s, I16 u, I16 i) { return {s_dot(s.a, u.a, i.a), s_dot(s.b, u.b, i.b)}; }
S void s_mask_cvtusepi32_storeu_epi8(void * p, __mmask16 k, I16 x) {                  // inputs are never negative here
    const __m256i top = _mm256_set1_epi32(255), w = _mm256_permute4x64_epi64(_mm256_packus_epi32(_mm256_min_epu32(x.a, top), _mm256_min_epu32(x.b, top)), 0xd8);
    const __m128i b = _mm_packus_epi16(_mm256_castsi256_si128(w), _mm256_extracti128_si256(w, 1));
    if (k == 0xffff) { _mm_storeu_si128((__m128i *) p, b); return; }
    uint8_t t[16]; _mm_storeu_si128((__m128i *) t, b); for (int n = 0; n < 16; n++) if (k >> n & 1) ((uint8_t *) p)[n] = t[n];
}
#undef S
#define __m512 F16
#define __m512i I16
#define _mm512_cmp_ps_mask(x, y, op) s_cmp<op>(x, y)
#define _mm512_getmant_ps(x, range, sign) s_mant(x)          // only used with 0.75 to 1.5
#define _mm512_roundscale_ps(x, how) s_nearest(x)              // only used with nearest
#define _mm512_abs_ps s_abs_ps
#define _mm512_add_epi32 s_add_epi32
#define _mm512_add_ps s_add_ps
#define _mm512_cvtepi32_ps s_cvtepi32_ps
#define _mm512_cvtps_epi32 s_cvtps_epi32
#define _mm512_div_ps s_div_ps
#define _mm512_dpbusd_epi32 s_dpbusd_epi32
#define _mm512_fmadd_ps s_fmadd_ps
#define _mm512_fnmadd_ps s_fnmadd_ps
#define _mm512_getexp_ps s_getexp_ps
#define _mm512_loadu_ps s_loadu_ps
#define _mm512_loadu_si512 s_loadu_si512
#define _mm512_mask_add_ps s_mask_add_ps
#define _mm512_mask_cvtusepi32_storeu_epi8 s_mask_cvtusepi32_storeu_epi8
#define _mm512_mask_max_ps s_mask_max_ps
#define _mm512_mask_storeu_ps s_mask_storeu_ps
#define _mm512_maskz_loadu_ps s_maskz_loadu_ps
#define _mm512_max_ps s_max_ps
#define _mm512_min_ps s_min_ps
#define _mm512_mul_ps s_mul_ps
#define _mm512_reduce_add_ps s_reduce_add_ps
#define _mm512_reduce_max_ps s_reduce_max_ps
#define _mm512_scalef_ps s_scalef_ps
#define _mm512_set1_epi32 s_set1_epi32
#define _mm512_set1_ps s_set1_ps
#define _mm512_setzero_ps s_setzero_ps
#define _mm512_setzero_si512 s_setzero_si512
#define _mm512_storeu_ps s_storeu_ps
#define _mm512_sub_epi32 s_sub_epi32
#define _mm512_sub_ps s_sub_ps
