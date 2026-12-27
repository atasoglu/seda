// EMA Lightning with ggml. Three stages: text (letters -> features, durations), sound (aligner + 4-step DiT -> latents), decode (latents -> 48 kHz).
// On the CPU the decoder's convolutions run in our own kernels (ggml_custom_4d); in "duz" (plain) mode and on a graphics card with ggml's own operations.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#define API extern "C" __declspec(dllexport)
typedef ggml_tensor * T_;

static const int RATE[6] = {8, 6, 5, 2, 2, 2}, KER[3] = {3, 5, 9}, DIL[3] = {1, 3, 5};
static const int BLOK = 48, PARCA = 240;          // one kernel call covers 48 samples; pieces of 240 for the cache

struct Evr {                                      // a packed convolution layer
    int ic, oc, k, dil, pad, s = 1, kirp = 0;     // s > 1: upsampling (oc*s phases, 2 taps)
    float egim; bool tanh = false;
    std::vector<float> w, b;                      // w: [group][ic][k][group size]
    std::vector<std::pair<int, int>> grup;        // (first channel, size)
};

#ifdef __AVX512F__
template <int N> static void cekirdek(const float * x, size_t adim, const float * w, int ic, int k, int dil, float * out) {
    __m512 a[N][3];
    for (int n = 0; n < N; n++) for (int j = 0; j < 3; j++) a[n][j] = _mm512_setzero_ps();
    for (int c = 0; c < ic; c++, x += adim) for (int i = 0; i < k; i++, w += N) {
        const float * p = x + i * dil;
        const __m512 x0 = _mm512_loadu_ps(p), x1 = _mm512_loadu_ps(p + 16), x2 = _mm512_loadu_ps(p + 32);
        for (int n = 0; n < N; n++) {
            const __m512 v = _mm512_set1_ps(w[n]);
            a[n][0] = _mm512_fmadd_ps(v, x0, a[n][0]); a[n][1] = _mm512_fmadd_ps(v, x1, a[n][1]); a[n][2] = _mm512_fmadd_ps(v, x2, a[n][2]);
        }
    }
    for (int n = 0; n < N; n++) for (int j = 0; j < 3; j++) _mm512_storeu_ps(out + n * BLOK + j * 16, a[n][j]);
}
#else
template <int N> static void cekirdek(const float * x, size_t adim, const float * w, int ic, int k, int dil, float * out) {
    for (int t = 0; t < BLOK; t += 8) {
        __m256 a[N]; for (int n = 0; n < N; n++) a[n] = _mm256_setzero_ps();
        const float * xx = x + t, * ww = w;
        for (int c = 0; c < ic; c++, xx += adim) for (int i = 0; i < k; i++, ww += N) {
            const __m256 v = _mm256_loadu_ps(xx + i * dil);
            for (int n = 0; n < N; n++) a[n] = _mm256_fmadd_ps(v, _mm256_set1_ps(ww[n]), a[n]);
        }
        for (int n = 0; n < N; n++) _mm256_storeu_ps(out + n * BLOK + t, a[n]);
    }
}
#endif

static void evr_is(ggml_tensor * dst, int ith, int nth, void * ud) {
    const Evr & e = *(const Evr *) ud;
    const ggml_tensor * x = dst->src[0], * art = dst->src[1];
    const int64_t T = x->ne[0], N = T + (e.s > 1), L = dst->ne[0];
    const int64_t pay = ((N + nth - 1) / nth + BLOK - 1) / BLOK * BLOK, bas = std::min(N, pay * ith), son = std::min(N, bas + pay);
    const int hale = (e.k - 1) * e.dil;
    const size_t adim = PARCA + hale + 16;
    static thread_local std::vector<float> kap;
    if (kap.size() < adim * e.ic) kap.resize(adim * e.ic);
    alignas(64) float out[8 * BLOK];
    for (int64_t t0 = bas; t0 < son; t0 += PARCA) {
        const int64_t n = std::min<int64_t>(PARCA, son - t0), ilk = t0 - e.pad, uz = n + hale;
        for (int c = 0; c < e.ic; c++) {
            const float * s = (const float *) ((const char *) x->data + c * x->nb[1]); float * d = kap.data() + c * adim;
            const int64_t a = std::clamp<int64_t>(-ilk, 0, uz), b = std::clamp<int64_t>(T - ilk, a, uz);
            for (int64_t i = 0; i < a; i++) d[i] = 0;
            const float eg = e.egim, * ss = s + ilk;
            for (int64_t i = a; i < b; i++) d[i] = ss[i] > 0 ? ss[i] : ss[i] * eg;
            for (int64_t i = b; i < (int64_t) adim; i++) d[i] = 0;
        }
        const float * w = e.w.data();
        for (auto [c0, g] : e.grup) {
            for (int64_t t = 0; t < n; t += BLOK) {
                const float * xx = kap.data() + t;
                if (g == 8) cekirdek<8>(xx, adim, w, e.ic, e.k, e.dil, out); else if (g == 4) cekirdek<4>(xx, adim, w, e.ic, e.k, e.dil, out);
                else cekirdek<1>(xx, adim, w, e.ic, e.k, e.dil, out);
                const int64_t m = std::min<int64_t>(BLOK, n - t), y0 = t0 + t;
                for (int q = 0; q < g; q++) {
                    const float * o = out + q * BLOK;
                    if (e.s > 1) {
                        const int c = (c0 + q) / e.s, r = (c0 + q) % e.s; float * d = (float *) ((char *) dst->data + c * dst->nb[1]); const float b = e.b[c];
                        for (int64_t i = 0; i < m; i++) { const int64_t j = (y0 + i) * e.s + r - e.kirp; if (j >= 0 && j < L) d[j] = o[i] + b; }
                    } else {
                        float * d = (float *) ((char *) dst->data + (c0 + q) * dst->nb[1]) + y0; const float b = e.b[c0 + q];
                        if (art) { const float * a = (const float *) ((const char *) art->data + (c0 + q) * art->nb[1]) + y0; for (int64_t i = 0; i < m; i++) d[i] = o[i] + b + a[i]; }
                        else if (e.tanh) for (int64_t i = 0; i < m; i++) d[i] = std::tanh(o[i] + b);
                        else for (int64_t i = 0; i < m; i++) d[i] = o[i] + b;
                    }
                }
            }
            w += (size_t) g * e.ic * e.k;
        }
    }
}
static void ort_is(ggml_tensor * dst, int ith, int nth, void *) {
    const int64_t n = ggml_nelements(dst), p = (n / nth + 16) & ~15ll, a = std::min(n, p * ith), b = std::min(n, a + p);
    const float * x = (float *) dst->src[0]->data, * y = (float *) dst->src[1]->data, * z = (float *) dst->src[2]->data; float * d = (float *) dst->data;
    for (int64_t i = a; i < b; i++) d[i] = (x[i] + y[i] + z[i]) * (1.f / 3);
}

// ---- matrix product: x [ic, T] -> [oc, T]; weights in output panels of 48
struct Lin { int ic, oc; std::vector<float> w, b; };
#ifdef __AVX512F__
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
#else
template <int N> static void lin_cek(const float * w, const float * x, size_t xa, int ic, float * out) {
    for (int t = 0; t < 48; t += 8) {
        __m256 a[N]; for (int n = 0; n < N; n++) a[n] = _mm256_setzero_ps();
        for (int i = 0; i < ic; i++) { const __m256 v = _mm256_loadu_ps(w + i * 48 + t); for (int n = 0; n < N; n++) a[n] = _mm256_fmadd_ps(v, _mm256_set1_ps(x[n * xa + i]), a[n]); }
        for (int n = 0; n < N; n++) _mm256_storeu_ps(out + n * 48 + t, a[n]);
    }
}
#endif
static void lin_is(ggml_tensor * dst, int ith, int nth, void * ud) {
    const Lin & e = *(const Lin *) ud; const ggml_tensor * x = dst->src[0]; const int T = (int) x->ne[1], pay = ((T + nth - 1) / nth + 7) & ~7, bas = std::min(T, pay * ith), son = std::min(T, bas + pay);
    const size_t xa = x->nb[1] / 4, da = dst->nb[1] / 4; const float * X = (const float *) x->data; float * D = (float *) dst->data; alignas(64) float out[8 * 48];
    for (int t = bas; t < son; t += 8) {
        const int n = std::min(8, son - t); const float * w = e.w.data(), * xx = X + t * xa;
        for (int o = 0; o < e.oc; o += 48, w += (size_t) 48 * e.ic) {
            switch (n) { case 8: lin_cek<8>(w, xx, xa, e.ic, out); break; case 7: lin_cek<7>(w, xx, xa, e.ic, out); break; case 6: lin_cek<6>(w, xx, xa, e.ic, out); break; case 5: lin_cek<5>(w, xx, xa, e.ic, out); break;
                         case 4: lin_cek<4>(w, xx, xa, e.ic, out); break; case 3: lin_cek<3>(w, xx, xa, e.ic, out); break; case 2: lin_cek<2>(w, xx, xa, e.ic, out); break; default: lin_cek<1>(w, xx, xa, e.ic, out); }
            const int m = std::min(48, e.oc - o);
            for (int q = 0; q < n; q++) { float * d = D + (t + q) * da + o; const float * s = out + q * 48; if (e.b.empty()) for (int i = 0; i < m; i++) d[i] = s[i]; else for (int i = 0; i < m; i++) d[i] = s[i] + e.b[o + i]; }
        }
    }
}
// normalize + scale + shift: (y - mean) / std * (1 + g) + s
static void kip_is(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * y = dst->src[0]; const int C = (int) y->ne[0], T = (int) y->ne[1]; const float * s = (const float *) dst->src[1]->data, * g = (const float *) dst->src[2]->data;
    for (int t = T * ith / nth; t < T * (ith + 1) / nth; t++) {
        const float * x = (const float *) ((const char *) y->data + t * y->nb[1]); float * d = (float *) ((char *) dst->data + t * dst->nb[1]);
        float m = 0, v = 0; for (int i = 0; i < C; i++) m += x[i]; m /= C; for (int i = 0; i < C; i++) v += (x[i] - m) * (x[i] - m); v = 1.f / std::sqrt(v / C + 1e-6f);
        for (int i = 0; i < C; i++) d[i] = (x[i] - m) * v * (1 + g[i]) + s[i];
    }
}
// multi-head attention: qkv [3d, T], angle tables -> [d, T]; the work is split by heads
struct Dik { int h, dh; float * co, * si; };     // co/si [T][dh/2]
static void lin_n(int n, const float * w, const float * x, size_t xa, int ic, float * out) {
    switch (n) { case 8: lin_cek<8>(w, x, xa, ic, out); break; case 7: lin_cek<7>(w, x, xa, ic, out); break; case 6: lin_cek<6>(w, x, xa, ic, out); break; case 5: lin_cek<5>(w, x, xa, ic, out); break;
                 case 4: lin_cek<4>(w, x, xa, ic, out); break; case 3: lin_cek<3>(w, x, xa, ic, out); break; case 2: lin_cek<2>(w, x, xa, ic, out); break; default: lin_cek<1>(w, x, xa, ic, out); }
}
static void dik_is(ggml_tensor * dst, int ith, int nth, void * ud) {
    const Dik & e = *(const Dik *) ud; const ggml_tensor * q = dst->src[0]; const int T = (int) q->ne[1], dh = e.dh, y = dh / 2, d = e.h * dh, Tp = (T + 47) / 48 * 48;
    static thread_local std::vector<float> kap; const size_t ger = (size_t) Tp * dh + (size_t) T * 48 + 8 * (size_t) (dh + Tp) + 16; if (kap.size() < ger) kap.resize(ger);
    float * K = kap.data(), * V = K + (size_t) Tp * dh, * Q = V + (size_t) T * 48, * a = Q + 8 * dh; const float olc = 1.f / std::sqrt((float) dh); alignas(64) float out[8 * 48];
    for (int b = ith; b < e.h; b += nth) {
        auto sat = [&](int t, int k) { return (const float *) ((const char *) q->data + t * q->nb[1]) + k * d + b * dh; };
        for (int t = 0; t < T; t++) {
            const float * x = sat(t, 1), * c = e.co + t * y, * s = e.si + t * y, * v = sat(t, 2); float * k = K + (size_t) (t / 48) * 48 * dh + t % 48;
            for (int i = 0; i < y; i++) { k[i * 48] = x[i] * c[i] - x[i + y] * s[i]; k[(i + y) * 48] = x[i + y] * c[i] + x[i] * s[i]; }
            memcpy(V + t * 48, v, dh * 4); memset(V + t * 48 + dh, 0, (48 - dh) * 4);
        }
        for (int t = 0; t < T; t += 8) {
            const int n = std::min(8, T - t);
            for (int r = 0; r < n; r++) { const float * x = sat(t + r, 0), * c = e.co + (t + r) * y, * s = e.si + (t + r) * y; float * o = Q + r * dh; for (int i = 0; i < y; i++) { o[i] = (x[i] * c[i] - x[i + y] * s[i]) * olc; o[i + y] = (x[i + y] * c[i] + x[i] * s[i]) * olc; } }
            for (int p = 0; p < T; p += 48) { lin_n(n, K + (size_t) p * dh, Q, dh, dh, out); const int m = std::min(48, T - p); for (int r = 0; r < n; r++) memcpy(a + r * Tp + p, out + r * 48, m * 4); }
            for (int r = 0; r < n; r++) {
                float * z = a + r * Tp, m = z[0], top = 0; for (int i = 1; i < T; i++) m = std::max(m, z[i]);
                for (int i = 0; i < T; i++) z[i] = std::exp(z[i] - m); for (int i = 0; i < T; i++) top += z[i];
                top = 1.f / top; for (int i = 0; i < T; i++) z[i] *= top;
            }
            lin_n(n, V, a, Tp, T, out);
            for (int r = 0; r < n; r++) memcpy((float *) ((char *) dst->data + (t + r) * dst->nb[1]) + b * dh, out + r * 48, dh * 4);
        }
    }
}

struct Ema {
    std::map<std::string, std::unique_ptr<Lin>> lins; std::vector<float> co, si; Dik dk{};
    ggml_backend_t be = nullptr; ggml_context * cw = nullptr; ggml_backend_buffer_t bw = nullptr; ggml_gallocr_t ga = nullptr;
    std::map<std::string, T_> w; std::map<std::string, std::unique_ptr<Evr>> evr;
    std::vector<float> times, log_sigma, bias_w; float temp = 1; int d = 224, kat = 6, h = 8; bool duz = false;
    std::mutex m;
    ggml_context * c = nullptr; ggml_cgraph * g = nullptr;
    struct Giris { T_ t; const void * p; }; std::vector<Giris> gir;

    T_ W(const std::string & a) { auto i = w.find(a); if (i == w.end()) { fprintf(stderr, "ema: yok: %s\n", a.c_str()); abort(); } return i->second; }
    void basla(int dugum) { ggml_init_params p{ggml_tensor_overhead() * dugum * 2 + ggml_graph_overhead_custom(dugum, false), nullptr, true}; c = ggml_init(p); g = ggml_new_graph_custom(c, dugum, false); gir.clear(); }
    T_ giris(ggml_type ty, std::vector<int64_t> ne, const void * p) { T_ t = ggml_new_tensor(c, ty, (int) ne.size(), ne.data()); ggml_set_input(t); gir.push_back({t, p}); return t; }
    bool kos(std::vector<std::pair<T_, void *>> cik) {
        for (auto & x : cik) { ggml_set_output(x.first); ggml_build_forward_expand(g, x.first); }
        bool ok = ggml_gallocr_alloc_graph(ga, g);
        if (ok) {
            for (auto & x : gir) if (x.t->buffer) ggml_backend_tensor_set(x.t, x.p, 0, ggml_nbytes(x.t));
            ok = ggml_backend_graph_compute(be, g) == GGML_STATUS_SUCCESS;
            if (ok) for (auto & x : cik) ggml_backend_tensor_get(x.first, x.second, 0, ggml_nbytes(x.first));
        }
        ggml_free(c); c = nullptr; return ok;
    }
    T_ lin(const std::string & a, T_ x, bool b = true) {
        auto it = lins.find(a); if (it != lins.end()) return ggml_custom_4d(c, GGML_TYPE_F32, it->second->oc, x->ne[1], 1, 1, &x, 1, lin_is, GGML_N_TASKS_MAX, it->second.get());
        x = ggml_mul_mat(c, W(a + ".weight"), x); return b ? ggml_add(c, x, W(a + ".bias")) : x; }
    T_ ln(const std::string & a, T_ x) { return ggml_add(c, ggml_mul(c, ggml_norm(c, x, 1e-5f), W(a + ".weight")), W(a + ".bias")); }
    T_ satir(T_ x, int i) { return ggml_view_1d(c, x, x->ne[0], i * x->nb[1]); }
    // x [T, C] -> [T', C']
    T_ evrisim(const std::string & a, T_ x, int pad, int dil) {
        auto it = evr.find(a); if (it != evr.end()) return ggml_custom_4d(c, GGML_TYPE_F32, x->ne[0], it->second->oc, 1, 1, &x, 1, evr_is, GGML_N_TASKS_MAX, it->second.get());
        T_ k = W(a + ".weight"), i = ggml_im2col(c, k, x, 1, 0, pad, 0, dil, 0, false, GGML_TYPE_F32);
        T_ y = ggml_mul_mat(c, i, ggml_reshape_2d(c, k, k->ne[0] * k->ne[1], k->ne[2]));
        return ggml_add(c, y, ggml_reshape_2d(c, W(a + ".bias"), 1, k->ne[2]));
    }
    T_ swiglu(const std::string & a, T_ x) { return lin(a + ".w2", ggml_mul(c, ggml_silu(c, lin(a + ".w1", x, false)), lin(a + ".w3", x, false)), false); }
    T_ dikkat(const std::string & a, T_ x, T_ pos) {
        const int64_t T = x->ne[1], dh = d / h; T_ q = lin(a + ".qkv", x, false);
        if (!duz) return lin(a + ".proj", ggml_custom_4d(c, GGML_TYPE_F32, d, T, 1, 1, &q, 1, dik_is, GGML_N_TASKS_MAX, &dk), false);
        auto parca = [&](int i) { return ggml_view_3d(c, q, dh, h, T, dh * 4, q->nb[1], (size_t) i * d * 4); };
        auto don = [&](T_ y) { return ggml_permute(c, ggml_rope_ext(c, y, pos, nullptr, (int) dh, GGML_ROPE_TYPE_NEOX, 0, 10000.f, 1.f, 0.f, 1.f, 0.f, 0.f), 0, 2, 1, 3); };
        T_ Q = don(parca(0)), K = don(parca(1)), V = ggml_cont(c, ggml_permute(c, parca(2), 1, 2, 0, 3));
        T_ s = ggml_soft_max_ext(c, ggml_mul_mat(c, K, Q), nullptr, 1.f / sqrtf((float) dh), 0.f);
        return lin(a + ".proj", ggml_cont_2d(c, ggml_permute(c, ggml_mul_mat(c, V, s), 0, 2, 1, 3), d, T), false);
    }
    T_ don_elle(T_ x, T_ co, T_ si) {               // x [dh, N, h]; ggml_rope cannot be used because the positions are fractions
        const int64_t y = x->ne[0] / 2;
        T_ a = ggml_view_3d(c, x, y, x->ne[1], x->ne[2], x->nb[1], x->nb[2], 0), b = ggml_view_3d(c, x, y, x->ne[1], x->ne[2], x->nb[1], x->nb[2], y * 4);
        return ggml_add(c, ggml_mul(c, x, co), ggml_mul(c, ggml_concat(c, ggml_neg(c, ggml_cont(c, b)), ggml_cont(c, a), 0), si));
    }
};

static Evr paketle(const std::vector<float> & w, std::vector<float> b, int ic, int oc, int k, int dil, float egim, int s) {
    Evr e; e.ic = ic; e.dil = dil; e.egim = egim; e.b = std::move(b); e.s = s;
    auto al = [&](int q, int i, int j) -> float {
        if (s == 1) return w[((size_t) q * ic + i) * k + j];
        const int o = q / s, r = q % s; return w[((size_t) i * oc + o) * k + r + (1 - j) * s];   // j=0: x[t-1], j=1: x[t]
    };
    e.oc = oc * s; e.k = s == 1 ? k : 2; e.pad = s == 1 ? (k * dil - dil) / 2 : 1; e.kirp = s == 1 ? 0 : (k - s) / 2;
    for (int q = 0; q < e.oc;) { int g = e.oc - q >= 8 ? 8 : e.oc - q >= 4 ? 4 : 1; e.grup.push_back({q, g}); for (int i = 0; i < ic; i++) for (int j = 0; j < e.k; j++) for (int n = 0; n < g; n++) e.w.push_back(al(q + n, i, j)); q += g; }
    return e;
}

API void * ema_yukle(const char * yol, int cuda, int duz, int is_parcacigi) {
    auto E = std::make_unique<Ema>(); E->duz = duz || cuda;
    if (cuda) { auto * dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU); E->be = dev ? ggml_backend_dev_init(dev, nullptr) : nullptr; }
    else { E->be = ggml_backend_cpu_init(); if (E->be) ggml_backend_cpu_set_n_threads(E->be, is_parcacigi); }
    if (!E->be) return nullptr;
    ggml_context * mt = nullptr; gguf_context * gf = gguf_init_from_file(yol, {true, &mt}); FILE * f = ggml_fopen(yol, "rb");
    if (!gf || !f) return nullptr;
    const int64_t n = gguf_get_n_tensors(gf); E->cw = ggml_init({ggml_tensor_overhead() * (size_t) (n + 1), nullptr, true});
    auto oku = [&](int64_t i, void * p, size_t b) { _fseeki64(f, (long long) (gguf_get_data_offset(gf) + gguf_get_tensor_offset(gf, i)), SEEK_SET); return fread(p, 1, b, f) == b; };
    { int64_t k = gguf_find_key(gf, "ema.times"); const float * p = (const float *) gguf_get_arr_data(gf, k); E->times.assign(p, p + gguf_get_arr_n(gf, k)); }
    std::map<std::string, std::vector<float>> coz;
    for (int64_t i = 0; i < n; i++) {
        std::string ad = gguf_get_tensor_name(gf, i); T_ t = ggml_get_tensor(mt, ad.c_str());
        const bool lm = ad.size() > 7 && t->ne[1] > 1 && ad.compare(ad.size() - 7, 7, ".weight") == 0 && (ad.find(".attn.") != std::string::npos || ad.find(".ff.") != std::string::npos || ad.find(".pw") != std::string::npos || ad.find("aligner.") != std::string::npos);
        const bool lb = ad.find(".pw") != std::string::npos && !lm;
        if (!E->duz && (ad[0] == 'd' || lm || lb || ad.find("chardur.net.0") != std::string::npos || ad.find("chardur.net.4") != std::string::npos)) { auto & v = coz[ad]; v.resize(ggml_nelements(t)); if (!oku(i, v.data(), ggml_nbytes(t))) return nullptr; }
        else { T_ y = ggml_dup_tensor(E->cw, t); ggml_set_name(y, ad.c_str()); E->w[ad] = y; }
    }
    E->bw = ggml_backend_alloc_ctx_tensors(E->cw, E->be); std::vector<char> b;
    for (int64_t i = 0; i < n; i++) {
        std::string ad = gguf_get_tensor_name(gf, i); auto it = E->w.find(ad); if (it == E->w.end()) continue;
        b.resize(ggml_nbytes(it->second)); if (!oku(i, b.data(), b.size())) return nullptr; ggml_backend_tensor_set(it->second, b.data(), 0, b.size());
        const float * p = (const float *) b.data();
        if (ad == "a.aligner.log_sigma") E->log_sigma.assign(p, p + 4); if (ad == "a.aligner.bias_w") E->bias_w.assign(p, p + 4); if (ad == "a.aligner.log_temp") E->temp = expf(p[0]);
    }
    if (!E->duz) {
        auto koy = [&](const std::string & a, int ic, int oc, int k, int dil, float eg, int s) { E->evr[a] = std::make_unique<Evr>(paketle(coz.at("d." + a + ".weight"), coz.at("d." + a + ".bias"), ic, oc, k, dil, eg, s)); };
        koy("pre", 64, 256, 7, 1, 1.f, 1);
        for (int i = 0; i < 6; i++) {
            const int o = 256 >> (i + 1); koy("ups." + std::to_string(i), o * 2, o, 2 * RATE[i], 1, .1f, RATE[i]);
            for (int j = 0; j < 3; j++) for (int q = 0; q < 3; q++) { std::string a = "blocks." + std::to_string(i * 3 + j); koy(a + ".convs1." + std::to_string(q), o, o, KER[j], DIL[q], .1f, 1); koy(a + ".convs2." + std::to_string(q), o, o, KER[j], 1, .1f, 1); }
        }
        for (auto & x : coz) if (x.first[0] == 'a' && x.first.find("chardur") == std::string::npos && x.first.compare(x.first.size() - 7, 7, ".weight") == 0) {
            const std::string a = x.first.substr(0, x.first.size() - 7); T_ t = ggml_get_tensor(mt, x.first.c_str()); auto L = std::make_unique<Lin>(); L->ic = (int) t->ne[0]; L->oc = (int) t->ne[1];
            L->w.assign((size_t) (L->oc + 47) / 48 * 48 * L->ic, 0.f); for (int o = 0; o < L->oc; o++) for (int i = 0; i < L->ic; i++) L->w[(size_t) (o / 48) * 48 * L->ic + i * 48 + o % 48] = x.second[(size_t) o * L->ic + i];
            auto b = coz.find(a + ".bias"); if (b != coz.end()) L->b = b->second; E->lins[a] = std::move(L);
        }
        for (int i = 0; i < 2; i++) { const std::string a = std::string("a.chardur.net.") + (i ? "4" : "0"); E->evr[a] = std::make_unique<Evr>(paketle(coz.at(a + ".weight"), coz.at(a + ".bias"), i ? 256 : 224, 256, 3, 1, 1.f, 1)); }
        koy("post", 4, 1, 7, 1, .01f, 1); E->evr["post"]->tanh = true;
    }
    fclose(f); gguf_free(gf); ggml_free(mt); E->ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(E->be));
    return E.release();
}
API void ema_kapat(void * v) { auto * E = (Ema *) v; ggml_gallocr_free(E->ga); ggml_backend_buffer_free(E->bw); ggml_free(E->cw); ggml_backend_free(E->be); delete E; }
API void ema_is(void * v, int n) { auto * E = (Ema *) v; std::lock_guard<std::mutex> k(E->m); if (ggml_backend_is_cpu(E->be)) ggml_backend_cpu_set_n_threads(E->be, n); }
API const char * ema_bilgi() { static std::string s = std::string("ggml AVX2=") + std::to_string(ggml_cpu_has_avx2()) + " AVX512=" + std::to_string(ggml_cpu_has_avx512()) +
#ifdef __AVX512F__
    " cekirdek=AVX512"; return s.c_str(); }
#else
    " cekirdek=AVX2"; return s.c_str(); }
#endif

// ids [L] -> h [L][d], dur [L]
API int ema_metin(void * v, const int32_t * ids, int L, float * h, float * dur) {
    auto & E = *(Ema *) v; std::lock_guard<std::mutex> k(E.m); E.basla(512); auto * c = E.c;
    T_ x = ggml_get_rows(c, E.W("a.text.emb.weight"), E.giris(GGML_TYPE_I32, {L}, ids));
    for (int i = 0; i < 4; i++) {
        std::string a = "a.text.conv." + std::to_string(i); T_ w = E.W(a + ".dw.weight"), p = ggml_pad_ext(c, x, 0, 0, 3, 3, 0, 0, 0, 0), y = nullptr;
        for (int j = 0; j < 7; j++) { T_ z = ggml_mul(c, ggml_view_2d(c, p, E.d, L, p->nb[1], j * p->nb[1]), E.satir(w, j)); y = y ? ggml_add(c, y, z) : z; }
        y = E.ln(a + ".norm", ggml_add(c, y, E.W(a + ".dw.bias")));
        x = ggml_add(c, x, ggml_mul(c, E.lin(a + ".pw2", ggml_gelu_erf(c, E.lin(a + ".pw1", y))), E.W(a + ".gamma")));
    }
    x = E.ln("a.text.norm", x);
    T_ y = ggml_cont(c, ggml_transpose(c, x));
    for (int i = 0; i < 2; i++) {
        std::string a = "a.chardur.net."; y = ggml_silu(c, E.evrisim(a + (i ? "4" : "0"), y, 1, 1)); std::string g = a + (i ? "6" : "2"); const int64_t C = y->ne[1];
        y = ggml_reshape_2d(c, ggml_norm(c, ggml_reshape_1d(c, y, L * C), 1e-5f), L, C);
        y = ggml_add(c, ggml_mul(c, y, ggml_reshape_2d(c, E.W(g + ".weight"), 1, C)), ggml_reshape_2d(c, E.W(g + ".bias"), 1, C));
    }
    y = E.lin("a.chardur.out", ggml_cont(c, ggml_transpose(c, y)));
    if (!E.kos({{x, h}, {y, dur}})) return -1;
    for (int i = 0; i < L; i++) dur[i] = std::max(1e-3f, expm1f(std::min(6.f, dur[i])));
    return 0;
}

// noise [4][T][64] -> lat [T][64]
API int ema_ses(void * v, const float * h, const float * cg, const float * fg, const int32_t * cw, const int32_t * fw, int L, int T, const float * noise, float * lat) {
    auto & E = *(Ema *) v; std::lock_guard<std::mutex> kl(E.m); const int H = 4, dh = E.d / H; const float PS = 4.f;
    std::vector<float> ck(dh * L), sk(dh * L), cq(dh * T), sq(dh * T), mas((size_t) L * T * H), te(256 * 4); std::vector<int32_t> pos(T);
    auto aci = [&](const float * p, int n, std::vector<float> & co, std::vector<float> & si) { for (int i = 0; i < n; i++) for (int j = 0; j < dh / 2; j++) { float a = p[i] * PS * (1.f / powf(10000.f, (float) j / (dh / 2))); co[i * dh + j] = co[i * dh + j + dh / 2] = cosf(a); si[i * dh + j] = si[i * dh + j + dh / 2] = sinf(a); } };
    aci(cg, L, ck, sk); aci(fg, T, cq, sq);
    for (int q = 0; q < H; q++) { const float s = expf(E.log_sigma[q]), z = E.bias_w[q] / (2 * s * s); for (int t = 0; t < T; t++) for (int l = 0; l < L; l++) { const float u = fg[t] - cg[l]; mas[((size_t) q * T + t) * L + l] = abs(cw[l] - fw[t]) <= 1 ? -z * u * u : -INFINITY; } }
    for (int i = 0; i < 4; i++) for (int j = 0; j < 128; j++) { float a = E.times[i] * 1000.f * expf(-logf(10000.f) * j / 128); te[i * 256 + j] = cosf(a); te[i * 256 + 128 + j] = sinf(a); }
    for (int i = 0; i < T; i++) pos[i] = i;
    { const int dk = E.d / E.h, y = dk / 2; E.co.resize(T * y); E.si.resize(T * y); for (int t = 0; t < T; t++) for (int j = 0; j < y; j++) { const float a = t * (1.f / powf(10000.f, (float) j / y)); E.co[t * y + j] = cosf(a); E.si[t * y + j] = sinf(a); } E.dk = {E.h, dk, E.co.data(), E.si.data()}; }
    E.basla(4096); auto * c = E.c; const std::string A = "a.aligner.";
    T_ hh = E.giris(GGML_TYPE_F32, {E.d, L}, h), nz = E.giris(GGML_TYPE_F32, {64, T, 4}, noise), P = E.giris(GGML_TYPE_I32, {T}, pos.data()), M = E.giris(GGML_TYPE_F32, {L, T, H}, mas.data()), TE = E.giris(GGML_TYPE_F32, {256, 4}, te.data());
    T_ q = ggml_reshape_3d(c, E.lin(A + "q", ggml_reshape_1d(c, E.W(A + "frame_q"), E.d), false), dh, 1, H);
    q = E.don_elle(ggml_repeat_4d(c, q, dh, T, H, 1), E.giris(GGML_TYPE_F32, {dh, T}, cq.data()), E.giris(GGML_TYPE_F32, {dh, T}, sq.data()));
    T_ k = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, E.lin(A + "k", hh, false), dh, H, L), 0, 2, 1, 3));
    k = E.don_elle(k, E.giris(GGML_TYPE_F32, {dh, L}, ck.data()), E.giris(GGML_TYPE_F32, {dh, L}, sk.data()));
    T_ val = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, E.lin(A + "v", hh, false), dh, H, L), 1, 2, 0, 3));
    T_ s = ggml_soft_max_ext(c, ggml_mul_mat(c, k, q), M, E.temp / sqrtf((float) dh), 0.f);
    T_ cond = E.lin(A + "o", ggml_cont_2d(c, ggml_permute(c, ggml_mul_mat(c, val, s), 0, 2, 1, 3), E.d, T), false);
    auto adim = [&](int i) { return ggml_view_2d(c, nz, 64, T, nz->nb[1], i * nz->nb[2]); };
    T_ x = adim(0), x1 = nullptr;
    for (int i = 0; i < 4; i++) {
        T_ ce = E.lin("a.t_embed.mlp.2", ggml_silu(c, E.lin("a.t_embed.mlp.0", E.satir(TE, i)))), ca = ggml_silu(c, ce);
        T_ bc = ggml_reshape_2d(c, E.lin("a.ada_shared.1", ca), E.d, 6), y = ggml_add(c, E.lin("a.in_proj", x), cond);
        for (int b = 0; b < E.kat; b++) {
            std::string a = "a.blocks." + std::to_string(b); T_ p = ggml_add(c, bc, E.W(a + ".ada_offset"));
            auto kip = [&](int o) { if (!E.duz) { T_ ar[3] = {y, E.satir(p, o), E.satir(p, o + 1)}; return ggml_custom_4d(c, GGML_TYPE_F32, E.d, T, 1, 1, ar, 3, kip_is, GGML_N_TASKS_MAX, nullptr); } T_ n = ggml_norm(c, y, 1e-6f); return ggml_add(c, ggml_add(c, n, ggml_mul(c, n, E.satir(p, o + 1))), E.satir(p, o)); };
            y = ggml_add(c, y, ggml_mul(c, E.dikkat(a + ".attn", kip(0), P), E.satir(p, 2)));
            y = ggml_add(c, y, ggml_mul(c, E.swiglu(a + ".ff", kip(3)), E.satir(p, 5)));
        }
        T_ o = ggml_reshape_2d(c, E.lin("a.ada_out.1", ca), E.d, 2), n = ggml_norm(c, y, 1e-6f);
        y = E.lin("a.out_proj", ggml_add(c, ggml_add(c, n, ggml_mul(c, n, E.satir(o, 1))), E.satir(o, 0)));
        const float t = E.times[i]; x1 = ggml_add(c, x, ggml_scale(c, y, 1 - t));
        if (i < 3) x = ggml_add(c, ggml_scale(c, adim(i + 1), 1 - E.times[i + 1]), ggml_scale(c, x1, E.times[i + 1]));
    }
    return E.kos({{x1, lat}}) ? 0 : -1;
}

// lat [T][64] -> audio [T*1920]
API int ema_coz(void * v, const float * lat, int T, float * ses) {
    auto & E = *(Ema *) v; std::lock_guard<std::mutex> k(E.m); E.basla(1024); auto * c = E.c;
    T_ x = ggml_cont(c, ggml_transpose(c, E.giris(GGML_TYPE_F32, {64, T}, lat)));
    auto ev = [&](const std::string & a, T_ z, T_ art) { Evr * e = E.evr.at(a).get(); T_ ar[2] = {z, art}; const int64_t L = e->s > 1 ? (z->ne[0] + 1) * e->s - 2 * e->kirp : z->ne[0]; return ggml_custom_4d(c, GGML_TYPE_F32, L, e->oc / e->s, 1, 1, ar, art ? 2 : 1, evr_is, GGML_N_TASKS_MAX, e); };
    x = E.duz ? E.evrisim("d.pre", x, 3, 1) : ev("pre", x, nullptr);
    for (int i = 0; i < 6; i++) {
        std::string u = "ups." + std::to_string(i);
        if (E.duz) {
            const int p = RATE[i] - RATE[i] / 2 - (RATE[i] % 2); T_ y = ggml_conv_transpose_1d(c, E.W("d." + u + ".weight"), ggml_leaky_relu(c, x, .1f, false), RATE[i], 0, 1);
            y = ggml_cont(c, ggml_view_2d(c, y, y->ne[0] - 2 * p, y->ne[1], y->nb[1], p * 4)); x = ggml_add(c, y, ggml_reshape_2d(c, E.W("d." + u + ".bias"), 1, y->ne[1]));
        } else x = ev(u, x, nullptr);
        T_ r[3];
        for (int j = 0; j < 3; j++) {
            std::string a = "blocks." + std::to_string(i * 3 + j); T_ y = x;
            for (int q = 0; q < 3; q++) {
                std::string s = "." + std::to_string(q);
                if (E.duz) { T_ z = E.evrisim("d." + a + ".convs1" + s, ggml_leaky_relu(c, y, .1f, false), (KER[j] - 1) * DIL[q] / 2, DIL[q]); y = ggml_add(c, y, E.evrisim("d." + a + ".convs2" + s, ggml_leaky_relu(c, z, .1f, false), (KER[j] - 1) / 2, 1)); }
                else y = ev(a + ".convs2" + s, ev(a + ".convs1" + s, y, nullptr), y);
            }
            r[j] = y;
        }
        x = E.duz ? ggml_scale(c, ggml_add(c, ggml_add(c, r[0], r[1]), r[2]), 1.f / 3) : ggml_custom_4d(c, GGML_TYPE_F32, r[0]->ne[0], r[0]->ne[1], 1, 1, r, 3, ort_is, GGML_N_TASKS_MAX, nullptr);
    }
    x = E.duz ? ggml_tanh(c, E.evrisim("d.post", ggml_leaky_relu(c, x, .01f, false), 3, 1)) : ev("post", x, nullptr);
    return E.kos({{ggml_cont(c, ggml_view_1d(c, x, (int64_t) T * 1920, 0)), ses}}) ? 0 : -1;
}
