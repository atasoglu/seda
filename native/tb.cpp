// One Gemma, one context, continuous batching. Every step decodes all sequences that generate, plus a piece of the prompts that
// wait, in one batch. The LoRA is scaled per sequence (llama_set_lora_seq_scale, see llama.cpp.patch): 1 for the Talker's, 0 for the
// others. tg_baglam does not open a context of its own but a group of sequences in the shared one.
// Prompt cache: a group also has sequences that only keep the head of an earlier prompt. llama_memory_seq_cp shares the cells, so
// keeping and taking up a head copies no data. A kept head holds its own window of the sliding-window layers (see llama.cpp.patch).
#include "llama.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <cstring>
#define API extern "C" __declspec(dllexport)

static thread_local std::string g_hata;
static std::string g_log; static std::mutex g_log_m;
static void log_cb(ggml_log_level l, const char * t, void *) {
    if (l < GGML_LOG_LEVEL_WARN && !strstr(t, "buffer size") && !strstr(t, "model size")) return;
    std::lock_guard<std::mutex> k(g_log_m); if (g_log.size() < 200000) g_log += t;
}
using Gomme = std::shared_ptr<std::vector<float>>;                 // encoded media
using Satirlar = std::vector<std::pair<llama_token, float *>>;     // input rows: a token or an embedding
static size_t ortak_bas(const Satirlar & a, const Satirlar & b) { size_t k = 0; const size_t n = std::min(a.size(), b.size()); while (k < n && a[k] == b[k]) k++; return k; }

struct Is {
    std::string metin; std::vector<float> ses; uint64_t anahtar = 0; int azami = 0; float sicaklik = 0; uint32_t tohum = 0;
    std::mutex m; std::condition_variable cv; std::deque<int> cikan; bool bitti = false; std::string hata;
    std::atomic<bool> iptal{false};
    llama_sampler * s = nullptr; int dizi = -1, uretilen = 0; llama_pos konum = 0; llama_token son = 0;
    Satirlar girdi; std::vector<Gomme> tut; size_t bas = 0; long kyer = -1; std::vector<float> karar;   // kyer: the row that the router reads (last <turn|>)
    size_t sakla = 0;                                              // keep the head: first its bytes, then its rows; 0: no or done
    ~Is() { if (s) llama_sampler_free(s); }
    void ver(int t) { { std::lock_guard<std::mutex> k(m); cikan.push_back(t); } cv.notify_all(); }
    void bitir(const std::string & h = "") { { std::lock_guard<std::mutex> k(m); bitti = true; hata = h; } cv.notify_all(); }
};
using IsP = std::shared_ptr<Is>;

struct Motor;
struct Gemma {
    Motor * mo = nullptr;
    llama_model * model = nullptr; llama_adapter_lora * lora = nullptr; std::atomic<mtmd_context *> mt{nullptr}; const llama_vocab * v = nullptr;
    std::mutex ses_m; std::deque<std::pair<std::string, Gomme>> bellek; std::atomic<int> kodlama{0};

    Gomme kodla(const mtmd_input_chunk * c, uint64_t anahtar, size_t sira) {
        std::string a = std::to_string(anahtar) + ":" + std::to_string(sira);
        std::lock_guard<std::mutex> k(ses_m);                      // a second request for the same media waits here and takes the finished embedding
        for (auto & p : bellek) if (p.first == a) return p.second;
        if (mtmd_encode_chunk(mt, c) != 0) return nullptr;
        size_t n = mtmd_input_chunk_get_n_tokens(c) * (size_t) llama_model_n_embd_inp(model);
        float * e = mtmd_get_output_embd(mt);
        auto g = std::make_shared<std::vector<float>>(e, e + n); ++kodlama;
        bellek.emplace_back(a, g); if (bellek.size() > 8) bellek.pop_front();
        return g;
    }
};

// i->ses holds the bytes of an image file: the first 4 are the length
static mtmd_bitmap * goruntu_ac(mtmd_context * mt, const std::vector<float> & s) { uint32_t n; memcpy(&n, s.data(), 4); return mtmd_helper_bitmap_init_from_buf(mt, (const unsigned char *) (s.data() + 1), n, false, mtmd_helper_init_opt_default()).bitmap; }

// Picks the first 64 candidates straight from the logits: far cheaper than sorting 262 thousand, with the same result.
static llama_token sec(IsP & i, llama_context * c, int idx, int nv) {
    const float * l = llama_get_logits_ith(c, idx); static thread_local std::vector<llama_token_data> a; a.clear();
    if (i->sicaklik <= 0) { int e = 0; float m = l[0]; for (int k = 0; k < nv; k += 16) { float y = l[k]; const int s = std::min(nv, k + 16); for (int q = k; q < s; q++) y = l[q] > y ? l[q] : y; if (y > m) { m = y; for (int q = k; q < s; q++) if (l[q] == y) { e = q; break; } } } return e; }
    float es = -INFINITY; auto bu = [](const llama_token_data & x, const llama_token_data & y) { return x.logit > y.logit; };
    for (int k = 0; k < nv; k += 16) {
        const int s = std::min(nv, k + 16); float y = l[k]; for (int q = k; q < s; q++) y = l[q] > y ? l[q] : y; if (y <= es) continue;
        for (int q = k; q < s; q++) if (l[q] > es) a.push_back({q, l[q], 0.f});
        if (a.size() >= 512) { std::nth_element(a.begin(), a.begin() + 63, a.end(), bu); es = a[63].logit; a.resize(64); }
    }
    if (a.size() > 64) { std::nth_element(a.begin(), a.begin() + 63, a.end(), bu); a.resize(64); }
    llama_token_data_array d{a.data(), a.size(), -1, false}; llama_sampler_apply(i->s, &d); const llama_token t = d.data[d.selected].id; llama_sampler_accept(i->s, t); return t;
}

struct Sakli { int dizi; Satirlar girdi; std::vector<Gomme> tut; long son = 0; };   // a kept head; son: when it was last used
struct Motor;
struct Baglam {                                                    // a group of sequences
    Motor * mo; int ilk, n_dizi, n_ctx; bool lora; std::vector<Sakli> sakli; std::thread hazirlik; std::mutex m; std::condition_variable cv; std::deque<IsP> sira; bool dur = false;
    void dongu();
    std::string oku(const std::string & metin, Is & i, mtmd_bitmap * b, Satirlar & o);
};
struct Motor {
    Gemma * g; llama_context * c = nullptr; int n_ubatch = 512, parca = 512, ip = 4; float olcek = 0; std::vector<Baglam *> gruplar;
    std::thread is; std::mutex m; std::condition_variable cv; std::deque<std::pair<IsP, Baglam *>> hazir; bool dur = false;
    int kkat = 0; llama_token kson = 0; std::vector<float> kA, kb;                                    // router: layer, <turn|>, weights [n_embd][class]
    std::vector<std::pair<IsP, Baglam *>> etkin; std::vector<bool> dolu; std::atomic<long> adim{0}, ortak{0}, okunan{0}, alinan{0}; long saat = 0; int hucre = 0, n_swa = 0; std::atomic<int64_t> us_model{0}, us_ornek{0};

    bool baslat() {                                                // at the first request or with tg_hazir
        std::lock_guard<std::mutex> k(m); if (c) return true;
        int n = 0, top = 0; std::vector<float> o; for (auto * b : gruplar) { b->ilk = n; n += b->n_dizi; for (auto & s : b->sakli) s.dizi = n++; top += b->n_ctx * b->n_dizi; o.resize(n, b->lora ? 1.f : 0.f); if (b->lora) olcek = 1; }
        hucre = top; n_swa = llama_model_n_swa(g->model);
        auto p = llama_context_default_params(); p.n_ctx = top; p.n_seq_max = n; p.n_batch = p.n_ubatch = n_ubatch; p.n_threads = p.n_threads_batch = ip; p.kv_unified = true;
        p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; p.no_perf = true; p.n_outputs_max = n; p.swa_full = false;
        c = llama_init_from_model(g->model, p); if (!c) { g_hata = "could not open the context"; return false; }
        if (olcek != 0 && (llama_set_adapters_lora(c, &g->lora, 1, &olcek) || llama_set_lora_seq_scale(c, o.data(), o.size()))) { g_hata = "could not set the LoRA scale"; return false; }
        if (kkat) llama_set_embeddings_layer_inp(c, kkat, true);
        dolu.assign(n, false); is = std::thread([this] { dongu(); });
        for (auto * b : gruplar) b->hazirlik = std::thread([b] { b->dongu(); });
        return true;
    }
    void birak(IsP & i, const std::string & h = "") { llama_memory_seq_rm(llama_get_memory(c), i->dizi, -1, -1); dolu[i->dizi] = false; i->bitir(h); }
    // --- prompt cache; only the decoding thread uses it
    bool yeter(int dizi, size_t n) { return llama_memory_seq_pos_min(llama_get_memory(c), dizi) <= std::max(0, (int) n - n_swa + 1); }   // is the window before row n still there?
    void unut(Sakli & s) { llama_memory_seq_rm(llama_get_memory(c), s.dizi, -1, -1); s.girdi.clear(); s.tut.clear(); s.son = 0; }
    void al(Is & i, Baglam * gr) {                                 // start from the kept head that covers most of the prompt
        size_t ust = i.azami ? i.girdi.size() - 1 : i.girdi.size(), n = 0; Sakli * en = nullptr; if (i.kyer >= 0) ust = std::min(ust, (size_t) i.kyer);   // these rows have to be decoded
        for (auto & s : gr->sakli) if (const size_t k = std::min(ust, ortak_bas(s.girdi, i.girdi)); k > n && yeter(s.dizi, k)) { n = k; en = &s; }
        if (en) { llama_memory_seq_cp(llama_get_memory(c), en->dizi, i.dizi, 0, (llama_pos) n); en->son = ++saat; i.bas = n; i.konum = (llama_pos) n; alinan += (long) n; }
    }
    void sakla(Is & i, Baglam * gr) {                              // the head has been decoded: keep it in place of a shorter version of it, or of the one unused for longest
        const size_t n = i.sakla; i.sakla = 0; Sakli * en = nullptr; size_t uz = 0;
        for (auto & s : gr->sakli) { const size_t k = ortak_bas(s.girdi, i.girdi); if (s.girdi.size() == n && k == n) { s.son = ++saat; return; } if (k == s.girdi.size() && k < n && k > uz) { en = &s; uz = k; } }
        if (!en) for (auto & s : gr->sakli) if (!en || s.son < en->son) en = &s;
        if (!en) return;
        unut(*en); llama_memory_seq_cp(llama_get_memory(c), i.dizi, en->dizi, 0, (llama_pos) n); if (!yeter(en->dizi, n)) { unut(*en); return; }
        en->girdi.assign(i.girdi.begin(), i.girdi.begin() + n); en->tut = i.tut; en->son = ++saat;
    }
    void yer_ac() {                                                // running requests come first: kept heads give up their cells when they could be needed
        while (true) {
            size_t n = 0; Sakli * en = nullptr; for (auto & [i, gr] : etkin) n += std::min(i->konum + parca, gr->n_ctx);
            for (auto * gr : gruplar) for (auto & s : gr->sakli) if (!s.girdi.empty()) { n += s.girdi.size(); if (!en || s.son < en->son) en = &s; }
            if (!en || n <= (size_t) hucre) return;
            unut(*en);
        }
    }
    void dongu() {
        auto * b = llama_batch_ext_init(c); const int ne = llama_model_n_embd_inp(g->model);
        while (true) {
            {
                std::unique_lock<std::mutex> k(m); if (etkin.empty()) cv.wait(k, [&] { return dur || !hazir.empty(); });
                if (dur) break;
                for (size_t q = 0; q < hazir.size();) {
                    auto [i, gr] = hazir[q]; int d = -1; for (int x = gr->ilk; x < gr->ilk + gr->n_dizi; x++) if (!dolu[x]) { d = x; break; }
                    for (auto & [x, g2] : etkin) if (g2 == gr && !x->azami && ortak_bas(x->girdi, i->girdi) == x->girdi.size()) d = -1;   // its head is being read: wait for that
                    if (i->iptal) i->bitir(); else if (d < 0) { q++; continue; } else {
                        dolu[d] = true; i->dizi = d; al(*i, gr);
                        if (!i->azami && i->bas == i->girdi.size()) birak(i); else if (gr->lora) etkin.insert(etkin.begin(), {i, gr}); else etkin.push_back({i, gr});
                    }
                    hazir.erase(hazir.begin() + q);
                }
            }
            for (size_t k = 0; k < etkin.size();) { if (etkin[k].first->iptal) { birak(etkin[k].first); etkin.erase(etkin.begin() + k); } else k++; }
            if (etkin.empty()) continue;
            yer_ac(); llama_batch_ext_clear(b); std::vector<std::pair<IsP, int>> kr; int n = 0, ureten = 0; std::vector<int> idx(etkin.size(), -1); bool kotu = false;
            auto ekle = [&](IsP & i, int32_t x, bool cik) { if (x < 0) { kotu = true; return; } llama_pos p = i->konum++; llama_batch_ext_set_pos(b, x, &p); llama_batch_ext_set_output_logits(b, x, cik); n++; };
            for (size_t k = 0; k < etkin.size(); k++) { auto & i = etkin[k].first; if (i->bas == i->girdi.size()) { idx[k] = n; ekle(i, llama_batch_ext_add_token(b, i->dizi, i->son), true); ureten++; } }
            int kota = (ureten ? parca : n_ubatch) - n;
            for (size_t k = 0; k < etkin.size() && kota > 0; k++) {
                auto & i = etkin[k].first;
                for (; idx[k] < 0 && i->bas < i->girdi.size() && kota > 0; kota--) {
                    auto [t, e] = i->girdi[i->bas++]; const bool son = i->azami && i->bas == i->girdi.size(); okunan++; if (son) idx[k] = n; if ((long) i->bas - 1 == i->kyer) kr.push_back({i, n});
                    ekle(i, e ? llama_batch_ext_add_embd(b, i->dizi, llama_embd{e, 1, (size_t) ne}) : llama_batch_ext_add_token(b, i->dizi, t), son);
                }
            }
            const int64_t z0 = llama_time_us(); int r = kotu ? -99 : llama_process(c, LLAMA_PROCESS_TYPE_DECODE, b); if (!r) llama_synchronize(c); const int64_t z1 = llama_time_us(); us_model += z1 - z0; adim++; if (etkin.size() > 1) ortak++;
            if (r) { for (auto & i : etkin) birak(i.first, "llama_process " + std::to_string(r)); etkin.clear(); for (auto * gr : gruplar) for (auto & s : gr->sakli) unut(s); continue; }
            for (auto & [i, gr] : etkin) if (i->sakla && i->bas >= i->sakla) sakla(*i, gr);
            for (auto & x : kr) {                                      // the router reads a middle layer while the prompt is decoded
                const float * h = llama_get_embeddings_layer_inp(c, kkat) + (size_t) x.second * ne; const int S = (int) kb.size(); std::vector<float> p(kb);
                for (int q = 0; q < ne; q++) for (int s = 0; s < S; s++) p[s] += h[q] * kA[(size_t) q * S + s];
                float m = *std::max_element(p.begin(), p.end()), t = 0; for (auto & v : p) t += v = std::exp(v - m); for (auto & v : p) v /= t;
                std::lock_guard<std::mutex> l(x.first->m); x.first->karar = p;
            }
            std::vector<std::pair<IsP, Baglam *>> kalan;
            for (size_t k = 0; k < etkin.size(); k++) {
                auto & i = etkin[k].first; bool surer = i->azami || i->bas < i->girdi.size();
                if (idx[k] >= 0) { llama_token t = sec(i, c, idx[k], llama_vocab_n_tokens(g->v)); i->son = t; i->ver(t); surer = !(llama_vocab_is_eog(g->v, t) || ++i->uretilen >= i->azami); }
                if (surer) kalan.push_back(etkin[k]); else birak(i);
            }
            etkin.swap(kalan); us_ornek += llama_time_us() - z1;
        }
        for (auto & i : etkin) i.first->bitir("closed"); llama_batch_ext_free(b);
    }
};
std::string Baglam::oku(const std::string & metin, Is & i, mtmd_bitmap * b, Satirlar & o) {   // text -> rows; returns the error
    auto * g = mo->g;
    if (!g->mt) {                                                  // no media encoder loaded: text only
        std::vector<llama_token> v(metin.size() + 8); const int n = llama_tokenize(g->v, metin.data(), (int) metin.size(), v.data(), (int) v.size(), true, true);
        if (n < 0) return "could not tokenize the prompt"; for (int q = 0; q < n; q++) o.push_back({v[q], nullptr}); return "";
    }
    mtmd_input_text t{metin.c_str(), metin.size(), true, true}; mtmd_input_chunks * p = mtmd_input_chunks_init(); const mtmd_bitmap * bl[1] = {b}; size_t medya = 0; std::string h;
    if (int r = mtmd_tokenize(g->mt, p, &t, bl, b ? 1 : 0)) h = "could not tokenize the prompt " + std::to_string(r);
    const size_t ne = llama_model_n_embd_inp(g->model);
    for (size_t k = 0; k < mtmd_input_chunks_size(p) && h.empty(); k++) {
        auto * x = mtmd_input_chunks_get(p, k); size_t n = 0;
        if (mtmd_input_chunk_get_type(x) == MTMD_INPUT_CHUNK_TYPE_TEXT) { auto * tk = mtmd_input_chunk_get_tokens_text(x, &n); for (size_t q = 0; q < n; q++) o.push_back({tk[q], nullptr}); }
        else if (auto e = g->kodla(x, i.anahtar, medya++)) { i.tut.push_back(e); for (size_t q = 0; q < e->size() / ne; q++) o.push_back({0, e->data() + q * ne}); } else h = "could not encode the media";
    }
    mtmd_input_chunks_free(p); return h;
}
void Baglam::dongu() {                                             // prepares the input (tokens, media); the decoding loop does not wait for it
    auto * g = mo->g;
    while (true) {
        IsP i; { std::unique_lock<std::mutex> k(m); cv.wait(k, [&] { return dur || !sira.empty(); }); if (dur) return; i = sira.front(); sira.pop_front(); }
        if (i->iptal) { i->bitir(); continue; }
        auto sp = llama_sampler_chain_default_params(); sp.no_perf = true; i->s = llama_sampler_chain_init(sp);
        if (i->sicaklik <= 0) llama_sampler_chain_add(i->s, llama_sampler_init_greedy());
        else { llama_sampler_chain_add(i->s, llama_sampler_init_top_k(64)); llama_sampler_chain_add(i->s, llama_sampler_init_top_p(0.95f, 0));
               llama_sampler_chain_add(i->s, llama_sampler_init_temp(i->sicaklik)); llama_sampler_chain_add(i->s, llama_sampler_init_dist(i->tohum)); }
        mtmd_bitmap * b = nullptr; std::string h;
        if (!i->ses.empty() && !(b = g->mt ? goruntu_ac(g->mt, i->ses) : nullptr)) h = "could not open the image";
        if (h.empty()) h = oku(i->metin, *i, b, i->girdi);
        if (i->sakla && h.empty()) {                               // where the head ends in rows: tokens may join across its end
            const std::string bas = i->metin.substr(0, i->sakla); Satirlar r; const bool medya = b && bas.find(mtmd_get_marker(g->mt)) != std::string::npos;
            i->sakla = oku(bas, *i, medya ? b : nullptr, r).empty() ? ortak_bas(r, i->girdi) : 0;
        }
        if (b) mtmd_bitmap_free(b);
        if (mo->kkat && i->kyer == -2) { i->kyer = -1; for (size_t q = 0; q < i->girdi.size(); q++) if (!i->girdi[q].second && i->girdi[q].first == mo->kson) i->kyer = (long) q; }
        if ((int) i->girdi.size() + 16 > n_ctx) h = "the prompt does not fit the context"; else i->azami = std::min(i->azami, n_ctx - (int) i->girdi.size());
        if (!h.empty() || i->iptal || i->girdi.empty()) { i->bitir(h); continue; }
        { std::lock_guard<std::mutex> k(mo->m); mo->hazir.push_back({i, this}); } mo->cv.notify_all();
    }
}

API int tg_parca(Gemma * g, int t, char * o, int n) { return llama_token_to_piece(g->v, t, o, n, 0, true); }   // token -> UTF-8 piece
API const char * tg_hata() { return g_hata.c_str(); }
API int tg_log(char * o, int n) { std::lock_guard<std::mutex> k(g_log_m); int u = (int) std::min((size_t) n - 1, g_log.size()); memcpy(o, g_log.data(), u); o[u] = 0; return (int) g_log.size(); }
// call before tg_yukle. 1: the table of per-layer embeddings (1.9 GB) stays on disk, and a token reads one 7 KB row of it
static bool g_diskten = false;
API void tg_diskten(int acik) { g_diskten = acik != 0; }
API Gemma * tg_yukle(const char * model, const char * backend_klasoru) {
    llama_log_set(log_cb, nullptr); mtmd_helper_log_set(log_cb, nullptr); ggml_backend_load_all_from_path(backend_klasoru); llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 99;
    if (g_diskten) mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    auto * g = new Gemma; g->model = llama_model_load_from_file(model, mp);
    if (!g->model) { g_hata = "could not load the model"; delete g; return nullptr; }
    g->v = llama_model_get_vocab(g->model); return g;
}
API int tg_lora(Gemma * g, const char * yol) { g->lora = llama_adapter_lora_init(g->model, yol); return g->lora ? 0 : 1; }
API int tg_ses(Gemma * g, const char * yol, int is_parcacigi, int token) {
    auto p = mtmd_context_params_default(); p.use_gpu = true; p.n_threads = is_parcacigi; p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; p.print_timings = false; if (token) p.image_min_tokens = p.image_max_tokens = token;
    auto * mt = mtmd_init_from_file(yol, g->model, p); if (!mt) { g_hata = "could not load the image encoder"; return 1; } g->mt = mt; return 0;
}
API const char * tg_isaret(Gemma * g) { return mtmd_get_marker(g->mt); }
API int tg_kodlama(Gemma * g) { return g->kodlama; }
API Baglam * tg_baglam(Gemma * g, int n_ctx, int n_dizi, int n_ubatch, int is_parcacigi, float lora, int n_sakli) {
    if (!g->mo) { g->mo = new Motor; g->mo->g = g; } auto * o = g->mo; if (o->c) { g_hata = "no group can be added after the context is open"; return nullptr; } if (lora != 0 && !g->lora) { g_hata = "no LoRA"; return nullptr; }
    o->n_ubatch = o->parca = n_ubatch; o->ip = is_parcacigi; auto * b = new Baglam; b->mo = o; b->n_dizi = n_dizi; b->n_ctx = n_ctx; b->lora = lora != 0; b->sakli.resize(n_sakli); o->gruplar.push_back(b); return b;
}
// router; call before tg_hazir. A: [n_embd][class], b: [class]
API int tg_baslik(Gemma * g, int katman, int son_token, const float * A, const float * b, int sinif) { auto * o = g->mo; if (!o || o->c) return 1; o->kkat = katman; o->kson = son_token; o->kA.assign(A, A + (size_t) sinif * llama_model_n_embd_inp(g->model)); o->kb.assign(b, b + sinif); return 0; }
API int tg_karar(IsP * p, float * o, int n) { auto & i = **p; std::lock_guard<std::mutex> k(i.m); if (i.karar.empty()) return 0; for (int q = 0; q < n && q < (int) i.karar.size(); q++) o[q] = i.karar[q]; return (int) i.karar.size(); }
API int tg_hazir(Gemma * g, int parca) { if (parca > 0) g->mo->parca = parca; return g->mo->baslat() ? 0 : 1; }
API void tg_sayac(Gemma * g, long * a, long * o) { *a = g->mo->adim; *o = g->mo->ortak; }
API void tg_sure(Gemma * g, double * model_ms, double * ornek_ms) { *model_ms = g->mo->us_model / 1e3; *ornek_ms = g->mo->us_ornek / 1e3; }
// prompt rows that were decoded, and those taken from a kept head
API void tg_okunan(Gemma * g, long * okunan, long * alinan) { *okunan = g->mo->okunan; *alinan = g->mo->alinan; }
// bas: bytes of the prompt's head to keep for later requests of the group. azami 0: only read the prompt.
API IsP * tg_iste(Baglam * b, const char * metin, const float * ses, int n_ses, uint64_t anahtar, int azami, float sicaklik, uint32_t tohum, int karar, int bas) {
    if (!b->mo->baslat()) return nullptr;
    auto i = std::make_shared<Is>(); i->metin = metin; if (karar) i->kyer = -2; if (n_ses) i->ses.assign(ses, ses + n_ses); i->anahtar = anahtar; i->azami = azami; i->sicaklik = sicaklik; i->tohum = tohum; i->sakla = bas;
    { std::lock_guard<std::mutex> k(b->m); b->sira.push_back(i); } b->cv.notify_all(); return new IsP(i);
}
// Hands out finished tokens. >0: how many, 0: timed out, -1: finished, -2: error (tg_hata)
API int tg_al(IsP * p, int * o, int n, int ms) {
    auto & i = **p; std::unique_lock<std::mutex> k(i.m); i.cv.wait_for(k, std::chrono::milliseconds(ms), [&] { return !i.cikan.empty() || i.bitti; });
    int a = 0; while (a < n && !i.cikan.empty()) { o[a++] = i.cikan.front(); i.cikan.pop_front(); }
    if (a) return a; if (!i.bitti) return 0; if (!i.hata.empty()) { g_hata = i.hata; return -2; } return -1;
}
API void tg_birak(IsP * p) { (*p)->iptal = true; delete p; }
API void tg_kapat(Baglam **, int, Gemma * g) {
    if (auto * o = g->mo) {
        for (auto * b : o->gruplar) { { std::lock_guard<std::mutex> l(b->m); b->dur = true; } b->cv.notify_all(); if (b->hazirlik.joinable()) b->hazirlik.join(); }
        { std::lock_guard<std::mutex> l(o->m); o->dur = true; } o->cv.notify_all(); if (o->is.joinable()) o->is.join(); if (o->c) llama_free(o->c); for (auto * b : o->gruplar) delete b; delete o;
    }
    if (g->mt) mtmd_free(g->mt); if (g->model) llama_model_free(g->model); delete g;
}
