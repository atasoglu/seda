// seda-v0.2 (icefall streaming Zipformer2 transducer) with ggml, on the CPU. The encoder graph is adapted from CrispASR src/xasr.cpp (MIT, see licenses/CrispASR.txt).
// Feature extraction (kaldi fbank), streaming and search are our own code and follow the behaviour of sherpa-onnx.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#define API extern "C" __declspec(dllexport)
typedef ggml_tensor * T_;
typedef std::vector<float> Vf;

// ---- CPU kernels (AVX-512 + VNNI; immintrin.h here maps them to WebAssembly SIMD)
template <int N> static void lin_cek(const float * w, const float * x, size_t xa, int ic, float * out) {
    __m512 a[N][3];
    for (int n = 0; n < N; n++) for (int j = 0; j < 3; j++) a[n][j] = _mm512_setzero_ps();
    for (int i = 0; i < ic; i++, w += 48) {
        const __m512 w0 = _mm512_loadu_ps(w), w1 = _mm512_loadu_ps(w + 16), w2 = _mm512_loadu_ps(w + 32);
        for (int n = 0; n < N; n++) {
            const __m512 v = _mm512_set1_ps(x[n * xa + i]);
            a[n][0] = _mm512_fmadd_ps(v, w0, a[n][0]); a[n][1] = _mm512_fmadd_ps(v, w1, a[n][1]); a[n][2] = _mm512_fmadd_ps(v, w2, a[n][2]);
        }
    }
    for (int n = 0; n < N; n++) for (int j = 0; j < 3; j++) _mm512_storeu_ps(out + n * 48 + j * 16, a[n][j]);
}
static void lin_n(int n, const float * w, const float * x, size_t xa, int ic, float * out) {
    switch (n) { case 8: lin_cek<8>(w, x, xa, ic, out); break; case 7: lin_cek<7>(w, x, xa, ic, out); break; case 6: lin_cek<6>(w, x, xa, ic, out); break; case 5: lin_cek<5>(w, x, xa, ic, out); break;
                 case 4: lin_cek<4>(w, x, xa, ic, out); break; case 3: lin_cek<3>(w, x, xa, ic, out); break; case 2: lin_cek<2>(w, x, xa, ic, out); break; default: lin_cek<1>(w, x, xa, ic, out); }
}
static inline __m512 us16(__m512 x) {                              // e^x, relative error about 1e-7
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.f)), _mm512_set1_ps(88.f)); const __m512 k = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), 8);
    __m512 r = _mm512_fnmadd_ps(k, _mm512_set1_ps(0.693359375f), x); r = _mm512_fnmadd_ps(k, _mm512_set1_ps(-2.12194440e-4f), r);
    __m512 p = _mm512_set1_ps(1.9875691500e-4f); for (float c : {1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f, 1.f, 1.f}) p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c));
    return _mm512_scalef_ps(p, k);
}
static inline __m512 ln16(__m512 x) {                              // ln x, x > 0
    __m512 e = _mm512_getexp_ps(x), m = _mm512_getmant_ps(x, _MM_MANT_NORM_p75_1p5, _MM_MANT_SIGN_zero); e = _mm512_mask_add_ps(e, _mm512_cmp_ps_mask(m, _mm512_set1_ps(1.f), _CMP_LT_OQ), e, _mm512_set1_ps(1.f));
    const __m512 t = _mm512_sub_ps(m, _mm512_set1_ps(1.f)), z = _mm512_mul_ps(t, t); __m512 p = _mm512_set1_ps(7.0376836292e-2f);
    for (float c : {-1.1514610310e-1f, 1.1676998740e-1f, -1.2420140846e-1f, 1.4249322787e-1f, -1.6668057665e-1f, 2.0000714765e-1f, -2.4999993993e-1f, 3.3333331174e-1f}) p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(c));
    __m512 y = _mm512_mul_ps(_mm512_mul_ps(t, z), p); y = _mm512_fmadd_ps(e, _mm512_set1_ps(-2.12194440e-4f), y); y = _mm512_fnmadd_ps(z, _mm512_set1_ps(.5f), y); return _mm512_fmadd_ps(e, _mm512_set1_ps(0.693359375f), _mm512_add_ps(t, y));
}
static void swoosh_n(float * d, const float * x, int64_t n, float of, float s) {   // ln(1 + e^(x-of)) - .08x - s
    const __m512 bir = _mm512_set1_ps(1.f); for (int64_t i = 0; i < n; i += 16) {
        const __mmask16 k = n - i >= 16 ? 0xffff : (__mmask16) ((1u << (n - i)) - 1); const __m512 v = _mm512_maskz_loadu_ps(k, x + i), u = _mm512_sub_ps(v, _mm512_set1_ps(of));
        const __m512 p = _mm512_max_ps(u, _mm512_setzero_ps()), a = _mm512_sub_ps(_mm512_setzero_ps(), _mm512_abs_ps(u));   // max(u,0) + ln(1 + e^-|u|)
        _mm512_mask_storeu_ps(d + i, k, _mm512_sub_ps(_mm512_fnmadd_ps(v, _mm512_set1_ps(.08f), _mm512_add_ps(p, ln16(_mm512_add_ps(bir, us16(a))))), _mm512_set1_ps(s))); }
}
static inline float * SU(const ggml_tensor * t, int64_t i) { return (float *) ((char *) t->data + i * t->nb[1]); }
static inline void bolus(int n, int ith, int nth, int kat, int & a, int & b) { const int p = ((n + nth - 1) / nth + kat - 1) / kat * kat; a = std::min(n, p * ith); b = std::min(n, a + p); }

struct Lin8 { int ic, oc, ic4, etk = 0; std::vector<int8_t> w; Vf ol, b; std::vector<int32_t> top; };   // scale per output channel; etk 1: SwooshL, 2: SwooshR
template <int N> static void l8(const int8_t * w, const uint8_t * x, size_t xa, int g, __m512i * a) {
    __m512i r[N][3]; for (int n = 0; n < N; n++) for (int j = 0; j < 3; j++) r[n][j] = _mm512_setzero_si512();
    for (int i = 0; i < g; i++, w += 192) for (int n = 0; n < N; n++) { int32_t q; memcpy(&q, x + n * xa + i * 4, 4); const __m512i v = _mm512_set1_epi32(q); for (int j = 0; j < 3; j++) r[n][j] = _mm512_dpbusd_epi32(r[n][j], v, _mm512_loadu_si512(w + 64 * j)); }
    for (int n = 0; n < N; n++) for (int j = 0; j < 3; j++) a[n * 3 + j] = r[n][j];
}
static void l8_kos(const Lin8 & e, const float * X, size_t xa, int n, float * D, size_t da) {   // n <= 8 rows
    static thread_local std::vector<uint8_t> q; const size_t qa = e.ic4 * 4; if (q.size() < qa * 8) q.resize(qa * 8); float ol[8];
    for (int r = 0; r < n; r++) {
        const float * x = X + r * xa; __m512 m = _mm512_setzero_ps(); int i = 0; for (; i + 16 <= e.ic; i += 16) m = _mm512_max_ps(m, _mm512_abs_ps(_mm512_loadu_ps(x + i))); float mx = _mm512_reduce_max_ps(m); for (; i < e.ic; i++) mx = std::max(mx, fabsf(x[i]));
        ol[r] = mx > 0 ? mx / 127 : 1; const __m512 t = _mm512_set1_ps(1 / ol[r]); uint8_t * o = q.data() + r * qa; memset(o + (e.ic & ~15), 128, qa - (e.ic & ~15));
        for (i = 0; i < e.ic; i += 16) { const __mmask16 k = e.ic - i >= 16 ? 0xffff : (__mmask16) ((1u << (e.ic - i)) - 1); _mm512_mask_cvtusepi32_storeu_epi8(o + i, k, _mm512_add_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_maskz_loadu_ps(k, x + i), t)), _mm512_set1_epi32(128))); }
    }
    __m512i a[24]; for (int o = 0; o < e.oc; o += 48) {
        const int8_t * w = e.w.data() + (size_t) o / 48 * 192 * e.ic4; switch (n) { case 8: l8<8>(w, q.data(), qa, e.ic4, a); break; case 7: l8<7>(w, q.data(), qa, e.ic4, a); break; case 6: l8<6>(w, q.data(), qa, e.ic4, a); break; case 5: l8<5>(w, q.data(), qa, e.ic4, a); break; case 4: l8<4>(w, q.data(), qa, e.ic4, a); break; case 3: l8<3>(w, q.data(), qa, e.ic4, a); break; case 2: l8<2>(w, q.data(), qa, e.ic4, a); break; default: l8<1>(w, q.data(), qa, e.ic4, a); }
        for (int r = 0; r < n; r++) for (int j = 0; j < 3 && o + j * 16 < e.oc; j++) { const int c = o + j * 16, m = std::min(16, e.oc - c); const __mmask16 k = m == 16 ? 0xffff : (__mmask16) ((1u << m) - 1);
            __m512 v = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(a[r * 3 + j], _mm512_loadu_si512(&e.top[c]))), _mm512_mul_ps(_mm512_loadu_ps(&e.ol[c]), _mm512_set1_ps(ol[r]))); if (!e.b.empty()) v = _mm512_add_ps(v, _mm512_loadu_ps(&e.b[c])); _mm512_mask_storeu_ps(D + r * da + c, k, v); }
    }
    if (e.etk) for (int r = 0; r < n; r++) swoosh_n(D + r * da, D + r * da, e.oc, e.etk == 1 ? 4.f : 1.f, e.etk == 1 ? .035f : .313261687f);
}
static void l8_is(ggml_tensor * d, int ith, int nth, void * ud) { const ggml_tensor * x = d->src[0]; int a, b; bolus((int) x->ne[1], ith, nth, 8, a, b); for (int t = a; t < b; t += 8) l8_kos(*(Lin8 *) ud, SU(x, t), x->nb[1] / 4, std::min(8, b - t), SU(d, t), d->nb[1] / 4); }

struct Kv2 { int ic, oc, s0, s1, p0; Vf w, b; };                   // 3x3 convolution, channel first [C, F, T] + SwooshR
static void kv2_is(ggml_tensor * d, int ith, int nth, void * ud) {
    const Kv2 & e = *(Kv2 *) ud; const ggml_tensor * x = d->src[0]; const int F = (int) x->ne[1], Fo = (int) d->ne[1], g = e.ic * 9; int a, b; bolus((int) d->ne[2], ith, nth, 1, a, b); static thread_local Vf q; if (q.size() < (size_t) g * 8) q.resize(g * 8); alignas(64) float o[384];
    for (int t = a; t < b; t++) for (int f = 0; f < Fo; f += 8) {
        const int n = std::min(8, Fo - f); float * D = (float *) ((char *) d->data + t * d->nb[2] + f * d->nb[1]);
        for (int r = 0; r < n; r++) for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) { const int y = (f + r) * e.s0 - e.p0 + j; float * h = &q[(size_t) r * g + (i * 3 + j) * e.ic]; if (y < 0 || y >= F) memset(h, 0, e.ic * 4); else memcpy(h, (char *) x->data + (t * e.s1 + i) * x->nb[2] + y * x->nb[1], e.ic * 4); }
        for (int c = 0; c < e.oc; c += 48) { lin_n(n, &e.w[(size_t) c * g], q.data(), g, g, o); const int m = std::min(48, e.oc - c); for (int r = 0; r < n; r++) for (int i = 0; i < m; i++) D[r * e.oc + c + i] = o[r * 48 + i] + e.b[c + i]; }
        swoosh_n(D, D, (int64_t) n * e.oc, 1.f, .313261687f);
    }
}
struct Dw2 { int C; Vf w, b; };                                    // 7x7 depthwise convolution, padding 3 in frequency; w [t][f][C]
static void dw2_is(ggml_tensor * d, int ith, int nth, void * ud) {
    const Dw2 & e = *(Dw2 *) ud; const ggml_tensor * x = d->src[0]; const int F = (int) x->ne[1], C = e.C; int a, b; bolus((int) d->ne[2], ith, nth, 1, a, b);
    for (int t = a; t < b; t++) for (int f = 0; f < F; f++) { float * D = (float *) ((char *) d->data + t * d->nb[2] + f * d->nb[1]); for (int c = 0; c < C; c += 16) { __m512 v = _mm512_loadu_ps(&e.b[c]); for (int i = 0; i < 7; i++) for (int j = std::max(0, 3 - f); j < std::min(7, F + 3 - f); j++) v = _mm512_fmadd_ps(_mm512_loadu_ps(&e.w[(size_t) (i * 7 + j) * C + c]), _mm512_loadu_ps((float *) ((char *) x->data + (t + i) * x->nb[2] + (f - 3 + j) * x->nb[1]) + c), v); _mm512_storeu_ps(D + c, v); } }
}
struct Dw1 { int C, K; Vf cw, cb, kw, kb, ol; };                    // causal + chunk-wise 1D convolution: SwooshR(causal + chunk * scale); src: xc [C, pad+n]
static void dw1_is(ggml_tensor * d, int ith, int nth, void * ud) {
    const Dw1 & e = *(Dw1 *) ud; const ggml_tensor * x = d->src[0]; const int n = (int) d->ne[1], pad = e.K / 2; int a, b; bolus(n, ith, nth, 1, a, b);
    for (int t = a; t < b; t++) { float * D = SU(d, t); for (int c = 0; c < e.C; c += 32) {
        __m512 u0 = _mm512_loadu_ps(&e.cb[c]), u1 = _mm512_loadu_ps(&e.cb[c + 16]), v0 = _mm512_loadu_ps(&e.kb[c]), v1 = _mm512_loadu_ps(&e.kb[c + 16]); const int kc = (int) (e.cw.size() / e.C);
        for (int k = 0; k < kc; k++) { const float * p = SU(x, t + k) + c, * w = &e.cw[(size_t) k * e.C + c]; u0 = _mm512_fmadd_ps(_mm512_loadu_ps(w), _mm512_loadu_ps(p), u0); u1 = _mm512_fmadd_ps(_mm512_loadu_ps(w + 16), _mm512_loadu_ps(p + 16), u1); }
        for (int k = std::max(0, pad - t); k < std::min(e.K, n + pad - t); k++) { const float * p = SU(x, t + k) + c, * w = &e.kw[(size_t) k * e.C + c]; v0 = _mm512_fmadd_ps(_mm512_loadu_ps(w), _mm512_loadu_ps(p), v0); v1 = _mm512_fmadd_ps(_mm512_loadu_ps(w + 16), _mm512_loadu_ps(p + 16), v1); }
        const float * s = &e.ol[(size_t) t * e.C + c]; _mm512_storeu_ps(D + c, _mm512_fmadd_ps(v0, _mm512_loadu_ps(s), u0)); _mm512_storeu_ps(D + c + 16, _mm512_fmadd_ps(v1, _mm512_loadu_ps(s + 16), u1)); }
        swoosh_n(D, D, e.C, 1.f, .313261687f); }
}
struct Dag { int H, qd, pd, n, Tk; Vf pe; };                        // attention weights; pe [H][pd][L2]. src: in, k, mask -> [Tk, n, H]
static void dag_is(ggml_tensor * d, int ith, int nth, void * ud) {
    const Dag & e = *(Dag *) ud; const ggml_tensor * in = d->src[0], * k = d->src[1]; const float * ma = (const float *) d->src[2]->data; const int Tp = (e.Tk + 47) / 48 * 48, L2 = e.Tk + e.n - 1; static thread_local Vf q; if (q.size() < (size_t) Tp * e.qd) q.resize((size_t) Tp * e.qd); alignas(64) float o[384];
    for (int h = ith; h < e.H; h += nth) {
        for (int t = 0; t < e.Tk; t++) { const float * x = SU(k, t) + h * e.qd; float * y = &q[(size_t) (t / 48) * 48 * e.qd + t % 48]; for (int i = 0; i < e.qd; i++) y[i * 48] = x[i]; }
        for (int t = 0; t < e.n; t += 8) {
            const int m = std::min(8, e.n - t); auto Y = [&](int r) { return (float *) ((char *) d->data + h * d->nb[2] + (t + r) * d->nb[1]); };
            for (int p = 0; p < e.Tk; p += 48) { lin_n(m, &q[(size_t) p * e.qd], SU(in, t) + h * e.qd, in->nb[1] / 4, e.qd, o); const int u = std::min(48, e.Tk - p); for (int r = 0; r < m; r++) memcpy(Y(r) + p, o + r * 48, u * 4); }
            for (int r = 0; r < m; r++) {
                float * y = Y(r); const float * p = SU(in, t + r) + 2 * e.H * e.qd + h * e.pd;
                for (int i = 0; i < e.pd; i++) { const float w = p[i], * z = &e.pe[((size_t) h * e.pd + i) * L2 + e.n - 1 - (t + r)]; for (int j = 0; j < e.Tk; j++) y[j] += w * z[j]; }
                __m512 mx = _mm512_set1_ps(-1e30f), tp = _mm512_setzero_ps(); for (int j = 0; j < e.Tk; j += 16) { const __mmask16 K = e.Tk - j >= 16 ? 0xffff : (__mmask16) ((1u << (e.Tk - j)) - 1); const __m512 v = _mm512_add_ps(_mm512_maskz_loadu_ps(K, y + j), _mm512_maskz_loadu_ps(K, ma + j)); _mm512_mask_storeu_ps(y + j, K, v); mx = _mm512_mask_max_ps(mx, K, mx, v); }
                mx = _mm512_set1_ps(_mm512_reduce_max_ps(mx)); for (int j = 0; j < e.Tk; j += 16) { const __mmask16 K = e.Tk - j >= 16 ? 0xffff : (__mmask16) ((1u << (e.Tk - j)) - 1); const __m512 v = us16(_mm512_sub_ps(_mm512_maskz_loadu_ps(K, y + j), mx)); _mm512_mask_storeu_ps(y + j, K, v); tp = _mm512_mask_add_ps(tp, K, tp, v); }
                const float c = 1 / _mm512_reduce_add_ps(tp); for (int j = 0; j < e.Tk; j++) y[j] *= c;
            }
        }
    }
}
static void uyg_is(ggml_tensor * d, int ith, int nth, void * ud) {  // weights x values. src: A [Tk, n, H], v [H*vd, Tk] -> [H*vd, n]; ud: number of heads
    const ggml_tensor * A = d->src[0], * v = d->src[1]; const int H = (int) (intptr_t) ud, vd = (int) v->ne[0] / H, Tk = (int) v->ne[1], n = (int) d->ne[1]; int a, b; bolus(n, ith, nth, 8, a, b); static thread_local Vf q; if (q.size() < (size_t) Tk * 48) q.resize((size_t) Tk * 48); alignas(64) float o[384];
    if (a < b) for (int h = 0; h < H; h++) for (int c = 0; c < vd; c += 48) { const int m = std::min(48, vd - c); for (int t = 0; t < Tk; t++) memcpy(&q[(size_t) t * 48], SU(v, t) + h * vd + c, m * 4);
        for (int t = a; t < b; t += 8) { const int r = std::min(8, b - t); lin_n(r, q.data(), (float *) ((char *) A->data + h * A->nb[2] + t * A->nb[1]), A->nb[1] / 4, Tk, o); for (int i = 0; i < r; i++) memcpy(SU(d, t + i) + h * vd + c, o + i * 48, m * 4); } }
}
static void kapi_is(ggml_tensor * d, int ith, int nth, void * ud) { // gate: ud 0: left * sigmoid(right), 1: middle * tanh(left)
    const ggml_tensor * x = d->src[0]; const int C = (int) d->ne[0]; int a, b; bolus((int) d->ne[1], ith, nth, 1, a, b); for (int t = a; t < b; t++) { const float * s = SU(x, t); float * o = SU(d, t); const __m512 bir = _mm512_set1_ps(1.f);
        for (int i = 0; i < C; i += 16) { if (!ud) { const __m512 e = us16(_mm512_sub_ps(_mm512_setzero_ps(), _mm512_loadu_ps(s + C + i))); _mm512_storeu_ps(o + i, _mm512_div_ps(_mm512_loadu_ps(s + i), _mm512_add_ps(bir, e))); }
            else { const __m512 e = us16(_mm512_mul_ps(_mm512_set1_ps(-2.f), _mm512_loadu_ps(s + i))); _mm512_storeu_ps(o + i, _mm512_mul_ps(_mm512_loadu_ps(s + C + i), _mm512_div_ps(_mm512_sub_ps(bir, e), _mm512_add_ps(bir, e)))); } } }
}

struct Fbank {                                                     // kaldi: povey window, pre-emphasis .97, DC removal, 80 mels, 20 Hz - 7600 Hz, log power
    Vf pen, mel; std::vector<int> ilk, son; std::vector<std::complex<float>> dn;
    Fbank() {
        pen.resize(400); for (int i = 0; i < 400; i++) pen[i] = (float) pow(0.5 - 0.5 * cos(2 * 3.14159265358979323846 * i / 399), 0.85);
        dn.resize(256); for (int i = 0; i < 256; i++) dn[i] = std::polar(1.f, (float) (-2 * 3.14159265358979323846 * i / 512));
        auto m = [](double f) { return 1127.0 * log(1 + f / 700); }; const double a = m(20), b = m(7600), d = (b - a) / 81; mel.assign(80 * 257, 0); ilk.assign(80, 257); son.assign(80, 0);
        for (int j = 0; j < 80; j++) { const double l = a + j * d, c = l + d, r = c + d; for (int k = 0; k < 256; k++) { const double x = m(16000.0 / 512 * k); if (x > l && x < r) { mel[j * 257 + k] = (float) (x <= c ? (x - l) / (c - l) : (r - x) / (r - c)); ilk[j] = std::min(ilk[j], k); son[j] = std::max(son[j], k + 1); } } }
    }
    void kare(const float * x, float * o) const {
        std::complex<float> z[512]; float y[400]; double m = 0; for (int i = 0; i < 400; i++) m += x[i]; m /= 400;
        for (int i = 0; i < 400; i++) y[i] = x[i] - (float) m; for (int i = 399; i > 0; i--) y[i] -= .97f * y[i - 1]; y[0] -= .97f * y[0];
        for (int i = 0; i < 512; i++) { int r = 0; for (int b = 0; b < 9; b++) r |= ((i >> b) & 1) << (8 - b); z[r] = i < 400 ? y[i] * pen[i] : 0.f; }
        for (int n = 2; n <= 512; n *= 2) for (int s = 0; s < 512; s += n) for (int k = 0; k < n / 2; k++) { auto t = dn[k * (512 / n)] * z[s + k + n / 2]; z[s + k + n / 2] = z[s + k] - t; z[s + k] += t; }
        for (int j = 0; j < 80; j++) { float e = 0; for (int k = ilk[j]; k < son[j]; k++) e += mel[j * 257 + k] * std::norm(z[k]); o[j] = logf(std::max(e, 1.1920928955078125e-07f)); }
    }
};
static const Fbank FB;

struct Kat { T_ nb, byp, bym; float ns; };
struct Yig { std::vector<Kat> k; Vf ds; T_ comb = nullptr; };
struct Duz { int dc, T, sol, parca; };                             // decoding step (10 ms frames), window, left context, chunk in 20 ms

struct Seda {
    ggml_backend_t be = nullptr; ggml_context * cw = nullptr; ggml_backend_buffer_t bw = nullptr; std::map<std::string, T_> w; std::vector<std::string> sozluk; std::mutex m;
    std::vector<int> nl, ds, H, D, qd, vd, pd, K; int pos = 48, dd = 512, J = 512, cs = 2, V = 0, unk = -1; std::vector<Duz> duz;
    T_ enb; float ens; std::vector<Yig> y; Vf ods, demb, dconv, dpw, dpb, jow, job;
    struct Cizge { ggml_context * c = nullptr; ggml_cgraph * g = nullptr; ggml_gallocr_t ga = nullptr; T_ feat = nullptr, enc = nullptr; std::vector<std::pair<T_, T_>> on; std::vector<T_> pe, mask; };
    std::map<std::string, std::unique_ptr<Lin8>> l8; std::map<std::string, Vf> ham; Kv2 kv[3]; Dw2 d2; std::vector<std::unique_ptr<Dw1>> d1; std::vector<std::unique_ptr<Dag>> dag;
    std::vector<Cizge> ciz; bool prof = false; std::map<std::string, std::pair<double, int>> sure;
    T_ W(const std::string & a) { auto i = w.find(a); if (i == w.end()) { fprintf(stderr, "seda: yok: %s\n", a.c_str()); abort(); } return i->second; }
    Vf F(const std::string & a) { T_ t = W(a); Vf o(ggml_nelements(t)); if (t->type == GGML_TYPE_F32) ggml_backend_tensor_get(t, o.data(), 0, ggml_nbytes(t)); else { std::vector<char> r(ggml_nbytes(t)); ggml_backend_tensor_get(t, r.data(), 0, r.size()); ggml_get_type_traits(t->type)->to_float(r.data(), o.data(), o.size()); } return o; }
};
static Vf yumusak(Vf b) { float m = *std::max_element(b.begin(), b.end()), s = 0; for (auto & x : b) s += x = expf(x - m); for (auto & x : b) x /= s; return b; }

static Vf konum(int pd, int n, int sol) {
    const int L = sol + 2 * n - 1; Vf p((size_t) L * pd); const float c = sqrtf((float) pd), ls = pd / (2 * 3.14159265358979f);
    for (int i = 0; i < L; i++) { const float x = (float) (i - (n + sol - 1)), sg = x > 0 ? 1.f : x < 0 ? -1.f : 0.f, a = atanf(c * sg * (logf(fabsf(x) + c) - logf(c)) / ls); float * r = &p[(size_t) i * pd]; for (int f = 0; f < pd / 2; f++) { r[2 * f] = cosf(a * (f + 1)); r[2 * f + 1] = sinf(a * (f + 1)); } r[pd - 1] = 1; }
    return p;
}
struct Kur {                                                       // encoder graph for one chunk
    Seda & S; ggml_context * c; ggml_cgraph * g; Seda::Cizge & z; const Duz & G;
    T_ oz(T_ a, T_ b, T_ d, ggml_custom_op_t f, void * u, int64_t n0, int64_t n1, int64_t n2, const char * ad) { T_ q[3] = {a, b, d}; T_ r = ggml_custom_4d(c, GGML_TYPE_F32, n0, n1, n2, 1, q, d ? 3 : b ? 2 : 1, f, GGML_N_TASKS_MAX, u); ggml_set_name(r, ad); return r; }
    T_ lin(T_ x, const std::string & a) { auto * l = S.l8.at(a).get(); return oz(x, nullptr, nullptr, l8_is, l, l->oc, x->ne[1], 1, "matris8"); }
    T_ bn(T_ x, T_ b, float s) { return ggml_scale(c, ggml_div(c, x, ggml_sqrt(c, ggml_mean(c, ggml_sqr(c, ggml_sub(c, x, b))))), s); }
    T_ byp(T_ o, T_ x, T_ s) { return ggml_add(c, o, ggml_mul(c, ggml_sub(c, x, o), s)); }
    T_ gor(T_ x, int r, int n) { return ggml_view_2d(c, x, n, x->ne[1], x->nb[1], (size_t) r * 4); }
    T_ ekle(T_ x, int n) {                                         // cache [R, n] + x; the last n columns go to the next chunk
        T_ o = ggml_new_tensor_2d(c, GGML_TYPE_F32, x->ne[0], n); ggml_set_input(o); T_ y = ggml_concat(c, o, x, 1);
        T_ s = ggml_cont(c, ggml_view_2d(c, y, y->ne[0], n, y->nb[1], (y->ne[1] - n) * y->nb[1])); ggml_set_output(s); ggml_build_forward_expand(g, s); z.on.push_back({o, s}); return y;
    }
    T_ kat(int s, const std::string & p, const Kat & L, T_ x, T_ mask, int n, int sol) {
        const int d = S.D[s], H = S.H[s], qd = S.qd[s], vd = S.vd[s], pd = S.pd[s], K = S.K[s], hid = 3 * d / 4, pad = K / 2, Tk = sol + n; T_ o0 = x; auto ffn = [&](int i) { const std::string q = p + "ff" + std::to_string(i); return ggml_add(c, x, lin(lin(x, q + ".in"), q + ".out")); };
        T_ in = lin(x, p + "aw.in"), k = ekle(gor(in, H * qd, H * qd), sol);
        auto D = std::make_unique<Dag>(); D->H = H; D->qd = qd; D->pd = pd; D->n = n; D->Tk = Tk;
        { const Vf e = konum(S.pos, n, sol), & w = S.ham.at(p + "aw.pos.weight"); const int L2 = Tk + n - 1; D->pe.resize((size_t) H * pd * L2); for (int i = 0; i < H * pd; i++) for (int j = 0; j < L2; j++) { float t = 0; for (int q = 0; q < S.pos; q++) t += w[(size_t) i * S.pos + q] * e[(size_t) j * S.pos + q]; D->pe[(size_t) i * L2 + j] = t; } }
        T_ A = oz(in, k, mask, dag_is, D.get(), Tk, n, H, "dikkat"); S.dag.push_back(std::move(D));
        x = ffn(1);
        { T_ t = lin(x, p + "na.in"), xp = ekle(oz(t, nullptr, nullptr, kapi_is, (void *) 1, hid, n, 1, "gecit"), sol); x = ggml_add(c, x, lin(ggml_mul(c, oz(A, xp, nullptr, uyg_is, (void *) 1, hid, n, 1, "uygula"), gor(t, 2 * hid, hid)), p + "na.out")); }
        auto dik = [&](const char * a) { T_ v = ekle(lin(x, p + a + ".in"), sol); return ggml_add(c, x, lin(oz(A, v, nullptr, uyg_is, (void *) (intptr_t) H, H * vd, n, 1, "uygula"), p + a + ".out")); };
        auto ev = [&](int i) {
            const std::string a = p + "cv" + std::to_string(i); auto e = std::make_unique<Dw1>(); e->C = d; e->K = K; auto cev = [&](const std::string & ad, Vf & o) { const Vf & w = S.ham.at(ad); const int k = (int) (w.size() / d); o.resize(w.size()); for (int c = 0; c < d; c++) for (int j = 0; j < k; j++) o[(size_t) j * d + c] = w[(size_t) c * k + j]; };
            cev(a + ".causal.weight", e->cw); cev(a + ".chunk.weight", e->kw); e->cb = S.ham.at(a + ".causal.bias"); e->kb = S.ham.at(a + ".chunk.bias"); GGML_ASSERT((int) e->cw.size() == (pad + 1) * d && d % 32 == 0);
            const Vf & sc = S.ham.at(a + ".chunk_scale"); e->ol.assign((size_t) n * d, 1.f); for (int c = 0; c < d; c++) for (int j = 0; j < K; j++) { if (j < n) e->ol[(size_t) j * d + c] += sc[(size_t) c * K + j]; const int r = n - K + j; if (r >= 0) e->ol[(size_t) r * d + c] += sc[((size_t) d + c) * K + j]; }
            T_ xc = ekle(oz(lin(x, a + ".in"), nullptr, nullptr, kapi_is, nullptr, d, n, 1, "gecit"), pad); T_ r = oz(xc, nullptr, nullptr, dw1_is, e.get(), d, n, 1, "evrisim1"); S.d1.push_back(std::move(e)); return ggml_add(c, x, lin(r, a + ".out")); };
        x = dik("sa1"); x = ev(1); x = ffn(2); x = byp(o0, x, L.bym); x = dik("sa2"); x = ev(2); x = ffn(3);
        return byp(o0, bn(x, L.nb, L.ns), L.byp);
    }
    T_ seyrelt(T_ x, const Vf & w) { T_ a = nullptr; const int n = (int) w.size(); for (int j = 0; j < n; j++) { T_ t = ggml_scale(c, ggml_cont(c, ggml_view_2d(c, x, x->ne[0], x->ne[1] / n, x->nb[1] * n, j * x->nb[1])), w[j]); a = a ? ggml_add(c, a, t) : t; } return a; }
    void kur() {
        z.feat = ggml_new_tensor_3d(c, GGML_TYPE_F32, 1, 80, G.T); ggml_set_input(z.feat); T_ x = z.feat; const int P = G.parca;
        for (int i = 0; i < 3; i++) { auto & k = S.kv[i]; x = oz(x, nullptr, nullptr, kv2_is, &k, k.oc, (x->ne[1] + 2 * k.p0 - 3) / k.s0 + 1, (x->ne[2] - 3) / k.s1 + 1, "evrisim2"); }
        const int Ch = (int) x->ne[0], Fp = (int) x->ne[1]; GGML_ASSERT(x->ne[2] == P + 3);
        T_ ec = ggml_new_tensor_3d(c, GGML_TYPE_F32, Ch, Fp, 3), xc = ggml_concat(c, ec, x, 2); ggml_set_input(ec); T_ es = ggml_cont(c, ggml_view_3d(c, xc, Ch, Fp, 3, xc->nb[1], xc->nb[2], P * xc->nb[2])); ggml_set_output(es); ggml_build_forward_expand(g, es); z.on.push_back({ec, es});
        T_ y = ggml_reshape_2d(c, oz(xc, nullptr, nullptr, dw2_is, &S.d2, Ch, Fp, P, "evrisim7"), Ch, Fp * P); y = ggml_add(c, lin(lin(y, "emb.cnx.pw1"), "emb.cnx.pw2"), ggml_view_2d(c, x, Ch, Fp * P, x->nb[1], 0));
        x = bn(lin(ggml_cont_2d(c, ggml_permute(c, ggml_reshape_3d(c, y, Ch, Fp, P), 1, 0, 2, 3), Fp * Ch, P), "emb.out"), S.enb, S.ens);
        const int n = (int) S.D.size(); std::vector<T_> o(n);
        for (int s = 0; s < n; s++) {
            const int d = S.D[s], ds = S.ds[s], cur = (int) x->ne[0]; x = d == cur ? x : d < cur ? ggml_cont(c, gor(x, 0, d)) : ggml_pad_ext(c, x, 0, d - cur, 0, 0, 0, 0, 0, 0); T_ o0 = x; const int q = P / ds, sol = G.sol / ds; if (ds > 1) x = seyrelt(x, S.y[s].ds);
            T_ ma = ggml_new_tensor_1d(c, GGML_TYPE_F32, sol + q); ggml_set_input(ma); z.mask.push_back(ma);
            for (int l = 0; l < S.nl[s]; l++) x = kat(s, "z." + std::to_string(s) + "." + std::to_string(l) + ".", S.y[s].k[l], x, ma, q, sol);
            if (ds > 1) x = byp(o0, ggml_reshape_2d(c, ggml_repeat_4d(c, ggml_reshape_3d(c, x, d, 1, q), d, ds, q, 1), d, P), S.y[s].comb);
            o[s] = x;
        }
        T_ f = o[n - 1]; int cur = S.D[n - 1]; for (int s = n - 2; s >= 0; s--) if (S.D[s] > cur) { f = ggml_concat(c, f, ggml_cont(c, gor(o[s], cur, S.D[s] - cur)), 0); cur = S.D[s]; }
        z.enc = lin(seyrelt(f, S.ods), "join.encoder_proj"); ggml_set_output(z.enc); ggml_build_forward_expand(g, z.enc);
    }
};

// ---- language model: 2-layer LSTM (Q8_0) + bigram for LODR
struct Dil {
    ggml_context * c = nullptr; std::map<std::string, T_> w; int geri = 0;
    void carp(T_ m, const float * x, float * y, bool ekle) const {
        const int n = (int) m->ne[0], r = (int) m->ne[1]; const auto * k = ggml_get_type_traits_cpu(m->type); static thread_local std::vector<char> q; q.resize(ggml_row_size(k->vec_dot_type, n));
        ggml_get_type_traits_cpu(k->vec_dot_type)->from_float(x, q.data(), n); for (int i = 0; i < r; i++) { float v; k->vec_dot(n, &v, 0, (const char *) m->data + i * m->nb[1], 0, q.data(), 0, 1); y[i] = ekle ? y[i] + v : v; }
    }
    void adim(int t, const Vf & h0, Vf & h, Vf & puan) const {     // h: [layer][h, c]
        const int N = 1024; h.resize(4 * N); Vf x((const float *) w.at("emb")->data + (size_t) t * N, (const float *) w.at("emb")->data + (size_t) (t + 1) * N), g(4 * N);
        for (int k = 0; k < 2; k++) {
            const std::string a = std::to_string(k); const float * hp = &h0[2 * k * N], * cp = hp + N, * b = (const float *) w.at(a + ".b")->data; carp(w.at(a + ".w"), x.data(), g.data(), false); carp(w.at(a + ".r"), hp, g.data(), true);
            float * ho = &h[2 * k * N], * co = ho + N; for (int i = 0; i < N; i++) { auto s = [](float v) { return 1.f / (1.f + expf(-v)); }; const float gi = s(g[i] + b[i]), go = s(g[i + N] + b[i + N]), gf = s(g[i + 2 * N] + b[i + 2 * N]), gc = tanhf(g[i + 3 * N] + b[i + 3 * N]); co[i] = gf * cp[i] + gi * gc; ho[i] = go * tanhf(co[i]); }
            x.assign(ho, ho + N);
        }
        const int V = (int) w.at("out")->ne[1]; puan.resize(V); carp(w.at("out"), x.data(), puan.data(), false); const float * b = (const float *) w.at("out.b")->data; float m = -1e30f, t2 = 0; for (int i = 0; i < V; i++) m = std::max(m, puan[i] += b[i]); for (int i = 0; i < V; i++) t2 += expf(puan[i] - m); t2 = m + logf(t2); for (auto & p : puan) p -= t2;
    }
    bool ok(int s, int l, int & ns, float & a) const { const int * of = (int *) w.at("fst.of")->data, * il = (int *) w.at("fst.il")->data; const int * p = std::lower_bound(il + of[s], il + of[s + 1], l); if (p == il + of[s + 1] || *p != l) return false; ns = ((int *) w.at("fst.ns")->data)[p - il]; a = ((float *) w.at("fst.w")->data)[p - il]; return true; }
    std::map<int, float> ilerle(const std::map<int, float> & d, int l) const {
        std::map<int, float> o; for (auto [s, c] : d) { int q = s; float b = 0; while (true) { int ns; float a; if (ok(q, l, ns, a)) { auto it = o.find(ns); const float v = c + b + a; if (it == o.end() || v < it->second) o[ns] = v; } if (!ok(q, geri, ns, a)) break; b += a; q = ns; } } return o;
    }
    static float puan(const std::map<int, float> & d) { float m = INFINITY; for (auto & x : d) m = std::min(m, x.second); return -m; }
};
static const float DIL_OLCEK = 0.6f, LODR_OLCEK = -0.5f;           // values of sedalib
struct Dugum {                                                     // the LSTM runs once for each token sequence, and only when needed
    std::shared_ptr<Dugum> ust; int t; bool hazir = false; Vf h, p; std::map<int, std::weak_ptr<Dugum>> alt;
    void hesapla(const Dil & D, long & say) { if (hazir) return; if (ust) ust->hesapla(D, say); D.adim(t, ust ? ust->h : Vf(4096, 0.f), h, p); hazir = true; say++; ust.reset(); }
};
struct Hip { std::vector<int> ys; double lp = 0, dl = 0; std::shared_ptr<Dugum> d; std::map<int, float> fst; };

struct Akis {
    int beam = 1; const Dil * D = nullptr; std::vector<Hip> hip; std::shared_ptr<Dugum> kok; long dil_say = 0; std::map<std::pair<int, int>, Vf> decb;
    void isin(const float * e, int n) {                            // sherpa modified_beam_search, shallow language model fusion + LODR
        auto & s = *S; Vf t(s.J); if (hip.empty()) { Hip h; h.ys.assign(s.cs, -1); h.ys.back() = 0; if (D) { kok = std::make_shared<Dugum>(); kok->t = 1; h.d = kok; h.fst[0] = 0; } hip.push_back(h); }
        std::vector<std::pair<float, int>> a;
        for (int f = 0; f < n; f++, e += s.J) {
            a.clear();
            for (size_t i = 0; i < hip.size(); i++) {
                auto & h = hip[i]; const int * u = &h.ys[h.ys.size() - s.cs]; if (decb.size() > 512) decb.clear(); auto & dc = decb[{u[0], u[1]}]; if (dc.empty()) coz(u, dc);
                for (int j = 0; j < s.J; j++) t[j] = tanhf(e[j] + dc[j]); static thread_local Vf l; l.resize(s.V); float m = -1e30f, z = 0;
                for (int v = 0; v < s.V; v++) { float x = s.job[v]; const float * w = &s.jow[(size_t) v * s.J]; for (int j = 0; j < s.J; j++) x += w[j] * t[j]; l[v] = x; m = std::max(m, x); }
                for (int v = 0; v < s.V; v++) z += expf(l[v] - m); z = m + logf(z); const float b = (float) (h.lp + h.dl); for (int v = 0; v < s.V; v++) a.push_back({l[v] - z + b, (int) i * s.V + v});
            }
            const int k = std::min<int>(beam, (int) a.size()); std::partial_sort(a.begin(), a.begin() + k, a.end(), [](auto & x, auto & y) { return x.first > y.first; });
            std::vector<Hip> yeni;
            for (int q = 0; q < k; q++) {
                const Hip & o = hip[a[q].second / s.V]; const int v = a[q].second % s.V; Hip h = o; h.lp = a[q].first - o.dl;
                if (v != 0 && v != s.unk) {
                    h.ys.push_back(v);
                    if (D) { o.d->hesapla(*D, dil_say); h.dl += o.d->p[v] * DIL_OLCEK; h.fst = D->ilerle(o.fst, v); h.dl += (Dil::puan(h.fst) - Dil::puan(o.fst)) * LODR_OLCEK; auto & w = o.d->alt[v]; h.d = w.lock(); if (!h.d) { h.d = std::make_shared<Dugum>(); h.d->ust = o.d; h.d->t = v; w = h.d; } }
                }
                auto it = std::find_if(yeni.begin(), yeni.end(), [&](auto & x) { return x.ys == h.ys; });
                if (it == yeni.end()) yeni.push_back(std::move(h)); else { const double x = std::max(it->lp, h.lp), y = std::min(it->lp, h.lp); it->lp = x + log1p(exp(y - x)); }
            }
            hip.swap(yeni);
        }
        const Hip * en = &hip[0]; for (auto & h : hip) if ((h.lp + h.dl) / h.ys.size() > (en->lp + en->dl) / en->ys.size()) en = &h; hyp = en->ys;
    }
    Seda * S; int dz; Vf pcm, feat; int nk = 0, pos = 0, islenen = 0; std::vector<Vf> on; std::vector<int> hyp; Vf dec; bool bitti = false; long kat = 0;
    void coz(const int * t, Vf & o) {                              // stateless decoder: last cs tokens
        auto & s = *S; const int D = s.dd, gs = (int) (s.dconv.size() / ((size_t) D * s.cs)); Vf h(D); o.assign(s.J, 0);
        for (int i = 0; i < D; i++) { const int g0 = i / gs * gs; float a = 0; for (int q = 0; q < gs; q++) for (int k = 0; k < s.cs; k++) if (t[k] >= 0) a += s.dconv[((size_t) i * gs + q) * s.cs + k] * s.demb[(size_t) t[k] * D + g0 + q]; h[i] = a > 0 ? a : 0; }
        for (int j = 0; j < s.J; j++) { float a = s.dpb[j]; const float * w = &s.dpw[(size_t) j * D]; for (int i = 0; i < D; i++) a += w[i] * h[i]; o[j] = a; }
    }
    void bas() { hyp.assign(S->cs, -1); hyp.back() = 0; coz(&hyp[hyp.size() - S->cs], dec); }
    void ara(const float * e, int n) {                             // sherpa greedy: at most one token per frame
        auto & s = *S; Vf t(s.J);
        for (int f = 0; f < n; f++, e += s.J) {
            for (int j = 0; j < s.J; j++) t[j] = tanhf(e[j] + dec[j]); int en = 0; float em = -1e30f;
            for (int v = 0; v < s.V; v++) { float a = s.job[v]; const float * w = &s.jow[(size_t) v * s.J]; for (int j = 0; j < s.J; j++) a += w[j] * t[j]; if (a > em) { em = a; en = v; } }
            if (en != 0 && en != s.unk) { hyp.push_back(en); coz(&hyp[hyp.size() - s.cs], dec); }
        }
    }
    void kareler(bool son) {                                       // snip_edges=false: frame i, samples [160i-120, 160i+280); mirrored at the edges
        const int n = (int) pcm.size(), hazir = son ? (n + 80) / 160 : n >= 280 ? (n - 280) / 160 + 1 : 0; float x[400];
        for (; nk < hazir; nk++) { for (int i = 0; i < 400; i++) { int j = nk * 160 - 120 + i; while (j < 0 || j >= n) j = j < 0 ? -j - 1 : 2 * n - 1 - j; x[i] = pcm[j]; } feat.resize((size_t) (nk + 1) * 80); FB.kare(x, &feat[(size_t) nk * 80]); }
    }
    bool parcalar(Vf * cik) {
        auto & s = *S; auto & z = s.ciz[dz]; const auto & G = s.duz[dz]; Vf e;
        while (pos + G.T < nk) {
            { std::lock_guard<std::mutex> k(s.m);
              if (on.empty()) for (auto & o : z.on) on.emplace_back(ggml_nelements(o.first), 0.f);
              if (!ggml_gallocr_alloc_graph(z.ga, z.g)) return false;
              ggml_backend_tensor_set(z.feat, &feat[(size_t) pos * 80], 0, ggml_nbytes(z.feat)); for (size_t i = 0; i < on.size(); i++) ggml_backend_tensor_set(z.on[i].first, on[i].data(), 0, on[i].size() * 4);
              for (size_t i = 0; i < z.mask.size(); i++) { const int ds = s.ds[i], sol = G.sol / ds, q = G.parca / ds; Vf m(sol + q, 0.f); for (int j = 0; j < sol; j++) if (j * ds < G.sol - islenen) m[j] = -INFINITY; ggml_backend_tensor_set(z.mask[i], m.data(), 0, m.size() * 4); }
              if (!s.prof) { if (ggml_backend_graph_compute(s.be, z.g) != GGML_STATUS_SUCCESS) return false; }
              else for (int i = 0; i < ggml_graph_n_nodes(z.g); i++) {   // for inspection only: run the nodes one by one
                  ggml_context * c = ggml_init({ggml_graph_overhead_custom(8, false) + 1024, nullptr, true}); ggml_cgraph * g = ggml_new_graph_custom(c, 8, false); T_ t = ggml_graph_node(z.g, i); ggml_graph_add_node(g, t);
                  const int64_t a = ggml_time_us(); ggml_backend_graph_compute(s.be, g); std::string k = ggml_op_desc(t); if (t->op == GGML_OP_MUL_MAT) k += std::string(" ") + ggml_type_name(t->src[0]->type) + (t->src[0]->ne[2] > 1 ? " 3b" : ""); if (t->op == GGML_OP_CUSTOM) k += std::string(" ") + t->name; auto & e = s.sure[k]; e.first += (ggml_time_us() - a) / 1e3; e.second++; ggml_free(c); }
              for (size_t i = 0; i < on.size(); i++) ggml_backend_tensor_get(z.on[i].second, on[i].data(), 0, on[i].size() * 4); e.resize(ggml_nelements(z.enc)); ggml_backend_tensor_get(z.enc, e.data(), 0, e.size() * 4); }
            islenen += G.parca; pos += G.dc; if (cik) cik->insert(cik->end(), e.begin(), e.end()); else if (beam > 1) isin(e.data(), (int) (e.size() / s.J)); else ara(e.data(), (int) (e.size() / s.J));
        }
        return true;
    }
};

API void * seda_yukle(const char * yol, int is_parcacigi) {
    auto S = std::make_unique<Seda>(); S->be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(S->be, is_parcacigi);
    ggml_context * mt = nullptr; gguf_context * f = gguf_init_from_file(yol, {true, &mt}); FILE * d = ggml_fopen(yol, "rb"); if (!f || !d) return nullptr;
    auto dizi = [&](const char * a) { const int64_t k = gguf_find_key(f, a); const int32_t * p = (const int32_t *) gguf_get_arr_data(f, k); return std::vector<int>(p, p + gguf_get_arr_n(f, k)); }; auto say = [&](const char * a) { return (int) gguf_get_val_u32(f, gguf_find_key(f, a)); };
    S->nl = dizi("seda.n_layers"); S->ds = dizi("seda.downsample"); S->H = dizi("seda.n_heads"); S->D = dizi("seda.dims"); S->qd = dizi("seda.qd"); S->vd = dizi("seda.vd"); S->pd = dizi("seda.pd"); S->K = dizi("seda.kernel");
    S->pos = say("seda.pos_dim"); S->dd = say("seda.decoder_dim"); S->J = say("seda.joiner_dim"); S->cs = say("seda.context_size"); S->V = say("seda.vocab_size"); S->unk = say("seda.unk_id");
    { auto a = dizi("seda.decode_chunk"), b = dizi("seda.T"), c = dizi("seda.left"); for (size_t i = 0; i < a.size(); i++) S->duz.push_back({a[i], b[i], c[i], a[i] / 2}); S->duz.push_back({512, 525, 1024, 256});   /* 2: sedalib 'accurate' son geçişi, 5,12 sn */ const int64_t k = gguf_find_key(f, "tokenizer.ggml.tokens"); for (int i = 0; i < S->V; i++) S->sozluk.push_back(gguf_get_arr_str(f, k, i)); }
    const int64_t n = gguf_get_n_tensors(f); S->cw = ggml_init({ggml_tensor_overhead() * (size_t) (n + 1), nullptr, true}); std::map<std::string, std::vector<int64_t>> bic;
    auto son = [](const std::string & a, const char * e) { const size_t k = strlen(e); return a.size() >= k && a.compare(a.size() - k, k, e) == 0; };
    auto ogren = [&](const std::string & a) { return a[0] == 'z' && (a.find(".aw.") != a.npos || a.find(".sa") != a.npos || a.find(".ff") != a.npos || a.find(".na.") != a.npos || a.find(".cv") != a.npos) || a.rfind("emb.c", 0) == 0 || a.rfind("emb.out", 0) == 0 || a.rfind("join.encoder", 0) == 0; };
    auto oku = [&](int64_t i, void * p, size_t b) { _fseeki64(d, (long long) (gguf_get_data_offset(f) + gguf_get_tensor_offset(f, i)), SEEK_SET); return fread(p, 1, b, d) == b; };
    auto paketle = [&](const std::string & a, const Vf & w, int ic, int oc) { auto l = std::make_unique<Lin8>(); l->ic = ic; l->oc = oc; l->ic4 = (ic + 3) / 4; const int op = (oc + 47) / 48 * 48; l->w.assign((size_t) op * l->ic4 * 4, 0); l->ol.assign(op, 0); l->top.assign(op, 0);
        for (int o = 0; o < oc; o++) { const float * x = &w[(size_t) o * ic]; float m = 0; for (int i = 0; i < ic; i++) m = std::max(m, fabsf(x[i])); const float s = m > 0 ? m / 127 : 1; l->ol[o] = s; int t = 0; for (int i = 0; i < ic; i++) { const int v = (int) lrintf(x[i] / s); t += v; l->w[(size_t) (o / 48) * 192 * l->ic4 + (i / 4) * 192 + (o % 48) * 4 + i % 4] = (int8_t) v; } l->top[o] = 128 * t; }
        l->etk = son(a, "ff1.in") || son(a, "ff2.in") || son(a, "ff3.in") || son(a, "pw1") ? 1 : 0; S->l8[a] = std::move(l); };
    for (int64_t i = 0; i < n; i++) {
        const std::string a = gguf_get_tensor_name(f, i); T_ t = ggml_get_tensor(mt, a.c_str());
        if (!ogren(a)) { T_ y = ggml_dup_tensor(S->cw, t); ggml_set_name(y, a.c_str()); S->w[a] = y; continue; }
        std::vector<char> h(ggml_nbytes(t)); if (!oku(i, h.data(), h.size())) return nullptr; Vf v(ggml_nelements(t)); if (t->type == GGML_TYPE_F32) memcpy(v.data(), h.data(), h.size()); else ggml_get_type_traits(t->type)->to_float(h.data(), v.data(), v.size());
        if (son(a, ".weight") && a.find("causal") == a.npos && a.find("chunk") == a.npos && a.find("aw.pos") == a.npos && (a[0] != 'e' || a.find(".pw") != a.npos || a.find("out") != a.npos)) { int ic = (int) t->ne[0], oc = (int) t->ne[1]; if (a.find(".pw") != a.npos) { ic = (int) t->ne[2]; oc = (int) t->ne[3]; } paketle(a.substr(0, a.size() - 7), v, ic, oc); }
        else { S->ham[a] = std::move(v); bic[a] = {t->ne[0], t->ne[1], t->ne[2], t->ne[3]}; }
    }
    for (auto & l : S->l8) { auto b = S->ham.find(l.first + ".bias"); if (b != S->ham.end()) { l.second->b = b->second; l.second->b.resize(l.second->ol.size(), 0); } }
    for (int i = 0; i < 3; i++) { const std::string a = "emb.conv" + std::to_string(i); const Vf & w = S->ham.at(a + ".weight"); auto & q = bic[a + ".weight"]; auto & k = S->kv[i]; k.ic = (int) q[2]; k.oc = (int) q[3]; k.s0 = i ? 2 : 1; k.s1 = i == 1 ? 2 : 1; k.p0 = i ? 0 : 1; k.b = S->ham.at(a + ".bias"); k.b.resize((k.oc + 47) / 48 * 48, 0); const int g = k.ic * 9; k.w.assign((size_t) (k.oc + 47) / 48 * 48 * g, 0);
        for (int o = 0; o < k.oc; o++) for (int c = 0; c < k.ic; c++) for (int j = 0; j < 9; j++) k.w[(size_t) (o / 48) * 48 * g + (j * k.ic + c) * 48 + o % 48] = w[((size_t) o * k.ic + c) * 9 + j]; }
    { const Vf & w = S->ham.at("emb.cnx.dw.weight"); auto & e = S->d2; e.C = (int) S->ham.at("emb.cnx.dw.bias").size(); e.b = S->ham.at("emb.cnx.dw.bias"); GGML_ASSERT((int) w.size() == 49 * e.C); e.w.resize(w.size()); for (int c = 0; c < e.C; c++) for (int j = 0; j < 49; j++) e.w[(size_t) j * e.C + c] = w[(size_t) c * 49 + j]; }
    S->bw = ggml_backend_alloc_ctx_tensors(S->cw, S->be); for (int64_t i = 0; i < n; i++) { auto y = S->w.find(gguf_get_tensor_name(f, i)); if (y != S->w.end() && !oku(i, y->second->data, ggml_nbytes(y->second))) return nullptr; }
    fclose(d); gguf_free(f); ggml_free(mt); auto W = [&](const std::string & a) { return S->W(a); };
    S->enb = W("emb.norm.bias"); S->ens = expf(S->F("emb.norm.log_scale")[0]);
    for (size_t s = 0; s < S->D.size(); s++) {
        Yig y; const std::string sp = "z." + std::to_string(s) + "."; if (S->ds[s] > 1) { y.ds = yumusak(S->F(sp + "ds_bias")); y.comb = W(sp + "combiner"); }
        for (int l = 0; l < S->nl[s]; l++) {
            const std::string p = sp + std::to_string(l) + "."; Kat L;
            L.nb = W(p + "norm.bias"); L.ns = expf(S->F(p + "norm.log_scale")[0]); L.byp = W(p + "bypass"); L.bym = W(p + "bypass_mid"); y.k.push_back(L);
        }
        S->y.push_back(std::move(y));
    }
    S->ods = yumusak(S->F("z.out_ds_bias")); S->demb = S->F("dec.emb.weight"); S->dconv = S->F("dec.conv.weight"); S->dpw = S->F("join.decoder_proj.weight"); S->dpb = S->F("join.decoder_proj.bias"); S->jow = S->F("join.output_linear.weight"); S->job = S->F("join.output_linear.bias");
    S->ciz.resize(S->duz.size());
    for (size_t i = 0; i < S->duz.size(); i++) { auto & z = S->ciz[i]; const int nd = 16384; z.c = ggml_init({ggml_tensor_overhead() * nd + ggml_graph_overhead_custom(nd, false), nullptr, true}); z.g = ggml_new_graph_custom(z.c, nd, false); z.ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(S->be)); Kur{*S, z.c, z.g, z, S->duz[i]}.kur(); }
    S->ham.clear(); return S.release();
}
API void seda_kapat(void * v) { auto * S = (Seda *) v; for (auto & z : S->ciz) { ggml_gallocr_free(z.ga); ggml_free(z.c); } ggml_backend_buffer_free(S->bw); ggml_free(S->cw); ggml_backend_free(S->be); delete S; }
API void seda_bilgi(void * v, int dz, int * o) { auto & S = *(Seda *) v; auto & G = S.duz[dz]; o[0] = G.dc; o[1] = G.T; o[2] = G.sol; o[3] = S.J; o[4] = (int) S.ciz[dz].on.size(); o[5] = ggml_graph_n_nodes(S.ciz[dz].g); }
API const char * seda_soz(void * v, int i) { return ((Seda *) v)->sozluk[i].c_str(); }
API void * seda_dil(const char * yol) {
    auto D = std::make_unique<Dil>(); gguf_context * f = gguf_init_from_file(yol, {false, &D->c}); if (!f) return nullptr; D->geri = (int) gguf_get_val_u32(f, gguf_find_key(f, "fst.geri"));
    for (int64_t i = 0; i < gguf_get_n_tensors(f); i++) { const char * a = gguf_get_tensor_name(f, i); D->w[a] = ggml_get_tensor(D->c, a); } gguf_free(f); return D.release();
}
API void seda_dil_kapat(void * d) { ggml_free(((Dil *) d)->c); delete (Dil *) d; }
API void * seda_ac(void * v, int dz, int beam, void * dil) { auto * a = new Akis; a->S = (Seda *) v; a->dz = dz; a->beam = beam; a->D = (Dil *) dil; a->bas(); return a; }
API int seda_dil_say(void * a) { return (int) ((Akis *) a)->dil_say; }
API void seda_profil(void * v, int ac) { auto & S = *(Seda *) v; if (ac) { S.sure.clear(); S.prof = true; } else { S.prof = false; std::vector<std::pair<double, std::string>> a; for (auto & x : S.sure) a.push_back({x.second.first, x.first + " x" + std::to_string(x.second.second)}); std::sort(a.rbegin(), a.rend()); for (auto & x : a) printf("%8.2f ms  %s\n", x.first, x.second.c_str()); fflush(stdout); } }
API void * seda_kopya(void * a) { return new Akis(*(Akis *) a); }   // try an ending while the original stream goes on
API void seda_birak(void * a) { delete (Akis *) a; }
// adds pcm; son=1: end of input. Returns the number of tokens (-1: error)
API int seda_ver(void * p, const float * x, int n, int son) { auto & a = *(Akis *) p; if (!a.bitti) { a.pcm.insert(a.pcm.end(), x, x + n); a.kareler(son != 0); a.bitti = son != 0; if (!a.parcalar(nullptr)) return -1; } return (int) a.hyp.size() - a.S->cs; }
API void seda_al(void * p, int * o) { auto & a = *(Akis *) p; std::copy(a.hyp.begin() + a.S->cs, a.hyp.end(), o); }
// for checks: features and encoder output
API int seda_ozellik(const float * x, int n, float * o) { Seda * s = nullptr; Akis a; a.S = s; a.pcm.assign(x, x + n); a.kareler(true); if (o) std::copy(a.feat.begin(), a.feat.end(), o); return a.nk; }
API int seda_kodla(void * v, int dz, const float * f, int nk, float * o) { Akis a; a.S = (Seda *) v; a.dz = dz; a.feat.assign(f, f + (size_t) nk * 80); a.nk = nk; Vf e; if (!a.parcalar(&e)) return -1; if (o) std::copy(e.begin(), e.end(), o); return (int) (e.size() / a.S->J); }
