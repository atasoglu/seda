// The seda formatter (4-layer BERT with punctuation, casing and apostrophe heads per word) with ggml, on the CPU.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>
#define API extern "C" __declspec(dllexport)
struct Bicim { ggml_context * w = nullptr; gguf_context * g = nullptr; int kat, kafa, is; float eps; std::vector<uint8_t> alan, is_alani; ggml_gallocr_t ay = nullptr; };
API void bicim_kapat(Bicim * m) { if (!m) return; if (m->ay) ggml_gallocr_free(m->ay); if (m->g) gguf_free(m->g); if (m->w) ggml_free(m->w); delete m; }
API Bicim * bicim_yukle(const char * yol, int is) {
    ggml_cpu_init(); auto * m = new Bicim; gguf_init_params p = { false, &m->w }; m->g = gguf_init_from_file(yol, p); if (!m->g) { delete m; return nullptr; }
    auto u = [&](const char * k) { return gguf_find_key(m->g, k); }; m->kat = gguf_get_val_u32(m->g, u("bicim.katman")); m->kafa = gguf_get_val_u32(m->g, u("bicim.kafa")); m->eps = gguf_get_val_f32(m->g, u("bicim.eps")); m->is = is;
    m->alan.resize(ggml_tensor_overhead() * 512 + ggml_graph_overhead()); m->ay = ggml_gallocr_new(ggml_backend_cpu_buffer_type()); return m;
}
// ids[n] (n <= 128) -> cik[n * 18]: 7 punctuation, 3 casing, 8 apostrophe scores. Call from one thread.
API int bicim_kos(Bicim * m, const int32_t * ids, int n, float * cik) {
    if (n < 1 || n > 128) return -1;
    ggml_context * c = ggml_init({ m->alan.size(), m->alan.data(), true }); if (!c) return -2;
    auto W = [&](const std::string & s) { ggml_tensor * t = ggml_get_tensor(m->w, s.c_str()); GGML_ASSERT(t); return t; };
    auto dog = [&](ggml_tensor * x, const std::string & a) { return ggml_add(c, ggml_mul_mat(c, W(a + ".w"), x), W(a + ".b")); };
    auto ln = [&](ggml_tensor * x, const std::string & a) { return ggml_add(c, ggml_mul(c, ggml_norm(c, x, m->eps), W(a + ".w")), W(a + ".b")); };
    ggml_tensor * id = ggml_new_tensor_1d(c, GGML_TYPE_I32, n); ggml_set_input(id); ggml_tensor * pe = W("emb.pos"); const int E = (int) pe->ne[0], K = m->kafa, d = E / K;
    ggml_tensor * x = ln(ggml_add(c, ggml_get_rows(c, W("emb.word"), id), ggml_view_2d(c, pe, E, n, pe->nb[1], 0)), "emb.ln");
    for (int i = 0; i < m->kat; i++) {
        const std::string k = "k" + std::to_string(i) + "."; auto bol = [&](const char * a) { return ggml_permute(c, ggml_reshape_3d(c, dog(x, k + a), d, K, n), 0, 2, 1, 3); };
        ggml_tensor * q = bol("q"), * a = bol("k"), * v = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, dog(x, k + "v"), d, K, n), 1, 2, 0, 3));
        ggml_tensor * s = ggml_soft_max(c, ggml_scale(c, ggml_mul_mat(c, a, q), 1.f / std::sqrt((float) d))), * y = ggml_cont_2d(c, ggml_permute(c, ggml_mul_mat(c, v, s), 0, 2, 1, 3), E, n);
        x = ln(ggml_add(c, x, dog(y, k + "o")), k + "ln1"); x = ln(ggml_add(c, x, dog(ggml_gelu_erf(c, dog(x, k + "f1")), k + "f2")), k + "ln2");
    }
    x = dog(x, "bas"); ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, x);
    if (!ggml_gallocr_alloc_graph(m->ay, g)) { ggml_free(c); return -3; } memcpy(id->data, ids, 4 * n); ggml_cplan p = ggml_graph_plan(g, m->is, nullptr);
    if (m->is_alani.size() < p.work_size) m->is_alani.resize(p.work_size); p.work_data = m->is_alani.data();
    const int r = ggml_graph_compute(g, &p); if (r == GGML_STATUS_SUCCESS) memcpy(cik, x->data, sizeof(float) * n * x->ne[0]); ggml_free(c); return r;
}
