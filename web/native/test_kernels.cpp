// Checks the intrinsics in immintrin.h against plain scalar code. Build with build.sh test; prints "ok" or the first difference.
#include "seda.cpp"
#include <random>
int main() {
    std::mt19937 r(1); std::uniform_real_distribution<float> u(-1, 1); double we = 0, wl = 0, ws = 0;
    for (int t = 0; t < 20000; t++) {
        float x[16], y[16], z[16]; for (auto & v : x) v = u(r) * 87; _mm512_storeu_ps(y, us16(_mm512_loadu_ps(x))); for (int i = 0; i < 16; i++) we = std::max(we, fabs(y[i] / exp((double) x[i]) - 1));
        for (auto & v : x) v = expf(u(r) * 80); _mm512_storeu_ps(y, ln16(_mm512_loadu_ps(x))); for (int i = 0; i < 16; i++) wl = std::max(wl, fabs(y[i] - log((double) x[i])) / std::max(1.0, fabs(log((double) x[i]))));
        const int n = 1 + r() % 16; for (auto & v : x) v = u(r) * 30; for (auto & v : z) v = 7; swoosh_n(z, x, n, 4.f, .035f); for (int i = 0; i < 16; i++) { if (i >= n) { if (z[i] != 7) { printf("mask store wrote lane %d of %d\n", i, n); return 1; } continue; } const double a = x[i] - 4.0; ws = std::max(ws, fabs(z[i] - (log1p(exp(-fabs(a))) + std::max(a, 0.0) - .08 * x[i] - .035))); }
        uint8_t a[64]; int8_t b[64]; int32_t s[16], o[16]; for (int i = 0; i < 64; i++) { a[i] = t & 1 ? 255 : r(); b[i] = t & 1 ? (t & 2 ? -127 : 127) : (int8_t) (r() % 255 - 127); } for (auto & v : s) v = (int) (r() % 2000000) - 1000000;
        const __m512i q = _mm512_dpbusd_epi32(_mm512_loadu_si512(s), _mm512_loadu_si512(a), _mm512_loadu_si512(b)); memcpy(o, &q, 64); for (int i = 0; i < 16; i++) { int e = s[i]; for (int j = 0; j < 4; j++) e += a[i * 4 + j] * b[i * 4 + j]; if (e != o[i]) { printf("dpbusd %d != %d\n", o[i], e); return 1; } }
        for (int i = 0; i < 16; i++) x[i] = i & 1 ? (int) (r() % 255) - 127 : (float) ((int) (r() % 254) - 127) + .5f; uint8_t p[16]; memset(p, 9, 16); const __mmask16 k = (1u << n) - 1; _mm512_mask_cvtusepi32_storeu_epi8(p, k, _mm512_add_epi32(_mm512_cvtps_epi32(_mm512_loadu_ps(x)), _mm512_set1_epi32(128)));
        for (int i = 0; i < 16; i++) { const int e = i < n ? std::min(255, (int) nearbyintf(x[i]) + 128) : 9; if (p[i] != e) { printf("quantize %g: %d != %d\n", x[i], p[i], e); return 1; } }
    }
    printf("exp rel %.2g  log rel %.2g  swoosh abs %.2g\n", we, wl, ws); puts(we < 1e-6 && wl < 1e-6 && ws < 1e-5 ? "ok" : "FAIL"); return 0;
}
