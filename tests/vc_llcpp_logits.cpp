// salmon-engine vision 的旁證：llama.cpp（mtmd + qwen4exp）對帶圖 prompt 的 logits，與 salmon-engine 用「同一份 image embedding」比 KL。
// llama.cpp 用自己的前處理與 mmproj 算出 image embedding，這裡把它寫出來（salmon-engine 的 build/run SALMON_VIS 用 file: 讀同一份），
// 再用 mtmd_helper_decode_image_chunk 把這份 embedding 餵進文字模型（M-RoPE 位置、PLE 的圖片 token 由 llama.cpp 決定）。
//
// build（Spark）：L=~/salmon-engine-ref/llama.cpp
//   g++ -O2 -std=c++17 tests/vc_llcpp_logits.cpp -I$L/include -I$L/ggml/include -I$L/tools/mtmd \
//       -L$L/build/bin -lmtmd -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin -o <out>/vc_llcpp_logits
// 用法：vc_llcpp_logits <main.gguf> <mmproj.gguf> <輸出前綴> <ngen> <prompt 檔> [圖 …]
//   prompt 檔：UTF-8 文字（含 chat template 的特殊 token 字串），每個 <__media__> 換成下一張圖（llama.cpp 會自己包 vision_start / end）。
//   寫出：<前綴>.ids（逗號分隔的 token；圖片位置填 248056）、<前綴>.case（給 SALMON_VIS 的一行：名稱 ids r0,gh,gw,file:… …）、
//         <前綴>.img<i>.emb_f32（[n][2048]）、<前綴>.lg（prompt 最後的 logits，FP32 [V]，接著 ngen 步 greedy 的 logits）、<前綴>.gen
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 6) { fprintf(stderr, "usage: %s main.gguf mmproj.gguf out_prefix ngen prompt.txt [image ...]\n", argv[0]); return 2; }
    const std::string out = argv[3];
    const int ngen = atoi(argv[4]);
    std::string prompt;
    { FILE * f = fopen(argv[5], "rb"); if (!f) return 1; char b[4096]; size_t k; while ((k = fread(b, 1, sizeof b, f)) > 0) prompt.append(b, k); fclose(f); }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load model failed\n"); return 1; }
    llama_context_params cpar = llama_context_default_params();
    cpar.n_ctx = 8192;
    cpar.n_batch = 2048;
    cpar.n_ubatch = 512;
    llama_context * lctx = llama_init_from_model(model, cpar);
    if (!lctx) { fprintf(stderr, "context failed\n"); return 1; }
    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = true;
    cp.warmup = false;
    cp.n_threads = 16;
    mtmd_context * ctx = mtmd_init_from_file(argv[2], model, cp);
    if (!ctx) { fprintf(stderr, "mtmd init failed\n"); return 1; }
    const int n_embd = llama_model_n_embd_inp(model);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int V = llama_vocab_n_tokens(vocab);
    std::vector<mtmd_helper_bitmap_wrapper> bws;
    std::vector<const mtmd_bitmap *> bms;
    for (int a = 6; a < argc; a++) {
        mtmd_helper_init_opt opt{};
        bws.push_back(mtmd_helper_bitmap_init_from_file(ctx, argv[a], false, opt));
        if (!bws.back().bitmap) { fprintf(stderr, "load image %s failed\n", argv[a]); return 1; }
        bms.push_back(bws.back().bitmap);
    }
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    mtmd_input_text txt{prompt.c_str(), prompt.size(), false, true};
    if (mtmd_tokenize(ctx, chunks, &txt, bms.data(), bms.size()) != 0) { fprintf(stderr, "tokenize failed\n"); return 1; }
    std::vector<int32_t> ids;
    std::string cs = out.substr(out.find_last_of('/') + 1) + " " + out + ".ids";
    llama_pos n_past = 0;
    const size_t nch = mtmd_input_chunks_size(chunks);
    int ni = 0;
    for (size_t i = 0; i < nch; i++) {
        const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, i);
        const bool last = i + 1 == nch;
        if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t nt = 0;
            const llama_token * t = mtmd_input_chunk_get_tokens_text(ch, &nt);
            ids.insert(ids.end(), t, t + nt);
            if (mtmd_helper_eval_chunk_single(ctx, lctx, ch, n_past, 0, cpar.n_batch, last, &n_past)) { fprintf(stderr, "eval text failed\n"); return 1; }
            continue;
        }
        const mtmd_image_tokens * it = mtmd_input_chunk_get_tokens_image(ch);
        const size_t nt = mtmd_input_chunk_get_n_tokens(ch);
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
        const int nx = (int) mtmd_image_tokens_get_nx(it), ny = (int) mtmd_image_tokens_get_ny(it);
#pragma GCC diagnostic pop
        if ((size_t) nx * ny != nt) { fprintf(stderr, "image tokens %zu != %d x %d\n", nt, ny, nx); return 1; }
        if (mtmd_encode_chunk(ctx, ch)) { fprintf(stderr, "encode failed\n"); return 1; }
        std::vector<float> e(mtmd_get_output_embd(ctx), mtmd_get_output_embd(ctx) + nt * (size_t) n_embd);
        const std::string ep = out + ".img" + std::to_string(ni++) + ".emb_f32";
        FILE * f = fopen(ep.c_str(), "wb");
        fwrite(e.data(), sizeof(float), e.size(), f);
        fclose(f);
        cs += " " + std::to_string(ids.size()) + "," + std::to_string(ny) + "," + std::to_string(nx) + ",file:" + ep;
        ids.insert(ids.end(), nt, 248056);
        llama_pos np0 = n_past;
        if (mtmd_helper_decode_image_chunk(ctx, lctx, ch, e.data(), n_past, 0, cpar.n_batch, &n_past, nullptr, nullptr)) { fprintf(stderr, "decode image failed\n"); return 1; }
        fprintf(stderr, "image %d: %d x %d = %zu tokens, positions %d -> %d\n", ni - 1, ny, nx, nt, (int) np0, (int) n_past);
        if (last) { fprintf(stderr, "prompt must not end with an image\n"); return 1; }
    }
    { FILE * f = fopen((out + ".ids").c_str(), "w"); for (size_t i = 0; i < ids.size(); i++) fprintf(f, "%d%s", ids[i], i + 1 < ids.size() ? "," : "\n"); fclose(f); }
    { FILE * f = fopen((out + ".case").c_str(), "w"); fprintf(f, "%s\n", cs.c_str()); fclose(f); }
    FILE * fl = fopen((out + ".lg").c_str(), "wb");
    FILE * fg = fopen((out + ".gen").c_str(), "w");
    llama_batch b = llama_batch_init(1, 0, 1);
    for (int k = 0; k <= ngen; k++) {
        const float * lg = llama_get_logits_ith(lctx, -1);
        fwrite(lg, sizeof(float), V, fl);
        int best = 0;
        for (int v = 1; v < V; v++) if (lg[v] > lg[best]) best = v;
        fprintf(fg, "%d%s", best, k < ngen ? "," : "\n");
        if (k == ngen) break;
        b.n_tokens = 1; b.token[0] = best; b.pos[0] = n_past++; b.n_seq_id[0] = 1; b.seq_id[0][0] = 0; b.logits[0] = 1;
        if (llama_decode(lctx, b)) { fprintf(stderr, "decode failed\n"); return 1; }
    }
    fclose(fl);
    fclose(fg);
    printf("prompt %zu tokens, n_past %d, V %d\n", ids.size(), (int) n_past, V);
    llama_batch_free(b);
    mtmd_input_chunks_free(chunks);
    for (auto & w : bws) mtmd_bitmap_free(w.bitmap);
    mtmd_free(ctx);
    llama_free(lctx);
    llama_model_free(model);
    return 0;
}
