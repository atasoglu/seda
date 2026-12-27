// One persistent thread pool per module. Without it ggml creates and joins threads for every graph.
#include "ggml-cpu.h"
#include <algorithm>
static ggml_threadpool * pool = nullptr; static int size = 0;
extern "C" {
ggml_cplan __real_ggml_graph_plan(const ggml_cgraph *, int, ggml_threadpool *);
ggml_cplan __wrap_ggml_graph_plan(const ggml_cgraph * g, int n, ggml_threadpool * t) { if (!t && pool) { t = pool; n = std::min(n, size); } return __real_ggml_graph_plan(g, n, t); }
int audio_pool(int n, int poll) {               // call once before loading; n includes the calling thread
    if (pool) ggml_threadpool_free(pool); pool = nullptr; size = n; if (n < 2) return 0;
    ggml_threadpool_params p = ggml_threadpool_params_default(n); p.poll = poll; pool = ggml_threadpool_new(&p); return pool ? 0 : -1;
}
}

// ggml's WebAssembly quantize_row_q8_0 drops the fraction instead of rounding to nearest, which costs accuracy in every
// matrix product with 8-bit weights. Same block format, rounded. Linked in with --wrap; the ggml tree is unchanged.
#include <wasm_simd128.h>
#include "ggml.h"
struct Block { ggml_fp16_t d; int8_t q[32]; };
extern "C" void __wrap_quantize_row_q8_0(const float * x, void * out, int64_t k) {
    Block * y = (Block *) out;
    for (int64_t b = 0; b < k / 32; b++, x += 32) {
        v128_t v[8], m = wasm_f32x4_const_splat(0); for (int i = 0; i < 8; i++) { v[i] = wasm_v128_load(x + 4 * i); m = wasm_f32x4_max(m, wasm_f32x4_abs(v[i])); }
        const float a = std::max(std::max(wasm_f32x4_extract_lane(m, 0), wasm_f32x4_extract_lane(m, 1)), std::max(wasm_f32x4_extract_lane(m, 2), wasm_f32x4_extract_lane(m, 3))), d = a / 127;
        const v128_t s = wasm_f32x4_splat(d ? 1.f / d : 0.f); y[b].d = ggml_fp32_to_fp16(d); for (int i = 0; i < 8; i++) v[i] = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(v[i], s)));
        for (int i = 0; i < 2; i++) wasm_v128_store(y[b].q + 16 * i, wasm_i8x16_narrow_i16x8(wasm_i16x8_narrow_i32x4(v[4 * i], v[4 * i + 1]), wasm_i16x8_narrow_i32x4(v[4 * i + 2], v[4 * i + 3])));
    }
}
