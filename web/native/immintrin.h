// The AVX-512 intrinsics used by seda.cpp and ema.cpp, on four 128-bit WebAssembly vectors.
// Only what those two files need. Included in place of the compiler's own header (see build.sh).
#pragma once
#include <stdint.h>
#include <wasm_simd128.h>
#ifndef SHIM_NARROW                          // ema.cpp has 512-bit and 256-bit kernels; build.sh picks per file. ggml's own files never see this header
#define __AVX512F__ 1
#endif
struct __m512 { v128_t v[4]; };
struct __m512i { v128_t v[4]; };
typedef uint16_t __mmask16;
#define SHIM static inline __attribute__((always_inline))
#define EACH(expr) { __m512 r; r.v[0] = ({ const int i = 0; expr; }); r.v[1] = ({ const int i = 1; expr; }); r.v[2] = ({ const int i = 2; expr; }); r.v[3] = ({ const int i = 3; expr; }); return r; }
#define EACHI(expr) { __m512i r; r.v[0] = ({ const int i = 0; expr; }); r.v[1] = ({ const int i = 1; expr; }); r.v[2] = ({ const int i = 2; expr; }); r.v[3] = ({ const int i = 3; expr; }); return r; }
SHIM v128_t shim_madd(v128_t a, v128_t b, v128_t c) {
#ifdef __wasm_relaxed_simd__
    return wasm_f32x4_relaxed_madd(a, b, c);
#else
    return wasm_f32x4_add(wasm_f32x4_mul(a, b), c);
#endif
}
SHIM v128_t shim_mask(__mmask16 k, int i) { const v128_t bit = wasm_i32x4_const(1, 2, 4, 8); return wasm_i32x4_eq(wasm_v128_and(wasm_i32x4_splat((k >> (4 * i)) & 15), bit), bit); }

SHIM __m512 _mm512_setzero_ps() EACH(wasm_f32x4_const_splat(0))
SHIM __m512 _mm512_set1_ps(float x) EACH(wasm_f32x4_splat(x))
SHIM __m512 _mm512_loadu_ps(const float * p) EACH(wasm_v128_load(p + 4 * i))
SHIM void _mm512_storeu_ps(float * p, __m512 a) { for (int i = 0; i < 4; i++) wasm_v128_store(p + 4 * i, a.v[i]); }
SHIM __m512 _mm512_add_ps(__m512 a, __m512 b) EACH(wasm_f32x4_add(a.v[i], b.v[i]))
SHIM __m512 _mm512_sub_ps(__m512 a, __m512 b) EACH(wasm_f32x4_sub(a.v[i], b.v[i]))
SHIM __m512 _mm512_mul_ps(__m512 a, __m512 b) EACH(wasm_f32x4_mul(a.v[i], b.v[i]))
SHIM __m512 _mm512_div_ps(__m512 a, __m512 b) EACH(wasm_f32x4_div(a.v[i], b.v[i]))
SHIM __m512 _mm512_max_ps(__m512 a, __m512 b) EACH(wasm_f32x4_pmax(b.v[i], a.v[i]))
SHIM __m512 _mm512_min_ps(__m512 a, __m512 b) EACH(wasm_f32x4_pmin(b.v[i], a.v[i]))
SHIM __m512 _mm512_abs_ps(__m512 a) EACH(wasm_f32x4_abs(a.v[i]))
SHIM __m512 _mm512_fmadd_ps(__m512 a, __m512 b, __m512 c) EACH(shim_madd(a.v[i], b.v[i], c.v[i]))
SHIM __m512 _mm512_fnmadd_ps(__m512 a, __m512 b, __m512 c) EACH(shim_madd(wasm_f32x4_neg(a.v[i]), b.v[i], c.v[i]))

// partial loads and stores never touch memory outside the mask (masks are always "the first n lanes")
SHIM __m512 _mm512_maskz_loadu_ps(__mmask16 k, const float * p) { if (k == 0xffff) return _mm512_loadu_ps(p); float t[16] = {0}; for (int i = 0; i < 16; i++) if (k >> i & 1) t[i] = p[i]; return _mm512_loadu_ps(t); }
SHIM void _mm512_mask_storeu_ps(float * p, __mmask16 k, __m512 a) { if (k == 0xffff) { _mm512_storeu_ps(p, a); return; } float t[16]; _mm512_storeu_ps(t, a); for (int i = 0; i < 16; i++) if (k >> i & 1) p[i] = t[i]; }
SHIM __m512 _mm512_mask_add_ps(__m512 s, __mmask16 k, __m512 a, __m512 b) EACH(wasm_v128_bitselect(wasm_f32x4_add(a.v[i], b.v[i]), s.v[i], shim_mask(k, i)))
SHIM __m512 _mm512_mask_max_ps(__m512 s, __mmask16 k, __m512 a, __m512 b) EACH(wasm_v128_bitselect(wasm_f32x4_pmax(b.v[i], a.v[i]), s.v[i], shim_mask(k, i)))
#define _CMP_LT_OQ 17
SHIM __mmask16 _mm512_cmp_ps_mask(__m512 a, __m512 b, int) { int k = 0; for (int i = 0; i < 4; i++) k |= wasm_i32x4_bitmask(wasm_f32x4_lt(a.v[i], b.v[i])) << (4 * i); return (__mmask16) k; }
SHIM float _mm512_reduce_max_ps(__m512 a) { float t[16], m; _mm512_storeu_ps(t, a); m = t[0]; for (int i = 1; i < 16; i++) m = t[i] > m ? t[i] : m; return m; }
SHIM float _mm512_reduce_add_ps(__m512 a) { const v128_t s = wasm_f32x4_add(wasm_f32x4_add(a.v[0], a.v[1]), wasm_f32x4_add(a.v[2], a.v[3])); return wasm_f32x4_extract_lane(s, 0) + wasm_f32x4_extract_lane(s, 1) + wasm_f32x4_extract_lane(s, 2) + wasm_f32x4_extract_lane(s, 3); }

SHIM __m512 _mm512_roundscale_ps(__m512 a, int) EACH(wasm_f32x4_nearest(a.v[i]))                    // only used with 8: nearest, no exceptions
SHIM __m512 _mm512_scalef_ps(__m512 a, __m512 k) EACH(wasm_f32x4_mul(a.v[i], wasm_i32x4_shl(wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(k.v[i]), wasm_i32x4_const_splat(127)), 23)))   // k is an integer in [-126, 127]
#define _MM_MANT_NORM_p75_1p5 3
#define _MM_MANT_SIGN_zero 1
SHIM __m512 _mm512_getexp_ps(__m512 a) EACH(wasm_f32x4_convert_i32x4(wasm_i32x4_sub(wasm_v128_and(wasm_u32x4_shr(a.v[i], 23), wasm_i32x4_const_splat(255)), wasm_i32x4_const_splat(127))))   // normal, positive a
SHIM __m512 _mm512_getmant_ps(__m512 a, int, int) EACH(({ const v128_t f = wasm_v128_and(a.v[i], wasm_i32x4_const_splat(0x7fffff)); const v128_t up = wasm_v128_and(wasm_u32x4_shr(f, 22), wasm_i32x4_const_splat(1)); wasm_v128_or(f, wasm_i32x4_shl(wasm_i32x4_sub(wasm_i32x4_const_splat(127), up), 23)); }))

SHIM __m512i _mm512_setzero_si512() EACHI(wasm_i32x4_const_splat(0))
SHIM __m512i _mm512_set1_epi32(int x) EACHI(wasm_i32x4_splat(x))
SHIM __m512i _mm512_loadu_si512(const void * p) EACHI(wasm_v128_load((const char *) p + 16 * i))
SHIM __m512i _mm512_add_epi32(__m512i a, __m512i b) EACHI(wasm_i32x4_add(a.v[i], b.v[i]))
SHIM __m512i _mm512_sub_epi32(__m512i a, __m512i b) EACHI(wasm_i32x4_sub(a.v[i], b.v[i]))
SHIM __m512 _mm512_cvtepi32_ps(__m512i a) EACH(wasm_f32x4_convert_i32x4(a.v[i]))
SHIM __m512i _mm512_cvtps_epi32(__m512 a) EACHI(wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(a.v[i])))   // nearest, ties to even
SHIM __m512i _mm512_dpbusd_epi32(__m512i s, __m512i a, __m512i b) EACHI(({                              // exact: u8 x s8 widened to 16 bits
    const v128_t lo = wasm_i32x4_dot_i16x8(wasm_u16x8_extend_low_u8x16(a.v[i]), wasm_i16x8_extend_low_i8x16(b.v[i]));
    const v128_t hi = wasm_i32x4_dot_i16x8(wasm_u16x8_extend_high_u8x16(a.v[i]), wasm_i16x8_extend_high_i8x16(b.v[i]));
    wasm_i32x4_add(s.v[i], wasm_i32x4_add(wasm_i32x4_shuffle(lo, hi, 0, 2, 4, 6), wasm_i32x4_shuffle(lo, hi, 1, 3, 5, 7))); }))
SHIM void _mm512_mask_cvtusepi32_storeu_epi8(void * p, __mmask16 k, __m512i a) {                          // unsigned saturation; inputs are never negative here
    const v128_t top = wasm_i32x4_const_splat(255); v128_t q[4]; for (int i = 0; i < 4; i++) q[i] = wasm_u32x4_min(a.v[i], top);
    const v128_t b = wasm_u8x16_narrow_i16x8(wasm_u16x8_narrow_i32x4(q[0], q[1]), wasm_u16x8_narrow_i32x4(q[2], q[3])); if (k == 0xffff) { wasm_v128_store(p, b); return; }
    uint8_t t[16]; wasm_v128_store(t, b); for (int i = 0; i < 16; i++) if (k >> i & 1) ((uint8_t *) p)[i] = t[i];
}

struct __m256 { v128_t a, b; };
SHIM __m256 _mm256_setzero_ps() { return {wasm_f32x4_const_splat(0), wasm_f32x4_const_splat(0)}; }
SHIM __m256 _mm256_set1_ps(float x) { const v128_t v = wasm_f32x4_splat(x); return {v, v}; }
SHIM __m256 _mm256_loadu_ps(const float * p) { return {wasm_v128_load(p), wasm_v128_load(p + 4)}; }
SHIM void _mm256_storeu_ps(float * p, __m256 v) { wasm_v128_store(p, v.a); wasm_v128_store(p + 4, v.b); }
SHIM __m256 _mm256_fmadd_ps(__m256 x, __m256 y, __m256 z) { return {shim_madd(x.a, y.a, z.a), shim_madd(x.b, y.b, z.b)}; }
#undef EACH
#undef EACHI
