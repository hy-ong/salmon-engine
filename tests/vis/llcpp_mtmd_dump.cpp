// llama.cpp (b12973) mtmd side evidence for salmon-engine vision: encode one image with llama.cpp's own pipeline
// (stb_image decode, its smart_resize + Pillow-style bicubic, clip graph with the mmproj) and dump the image
// embeddings.  The text model is opened vocab-only (mtmd only needs its hparams), so the 59 GB weights are not loaded.
//
// build (Spark): g++ -O2 -std=c++17 tests/vis/llcpp_mtmd_dump.cpp -I$L/include -I$L/ggml/include -I$L/tools/mtmd \
//                  -L$L/build/bin -lmtmd -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin -o build/llcpp_mtmd_dump
// usage: llcpp_mtmd_dump <main.gguf> <mmproj.gguf> <min_tokens> <max_tokens> <out_dir> <image>...
//   writes <out_dir>/<image basename>.emb_f32 ([n_tokens][n_embd] float32) and prints "name nx ny n_tokens n_pos"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

int main(int argc, char ** argv) {
    if (argc < 7) { fprintf(stderr, "usage: %s main.gguf mmproj.gguf min_tok max_tok out_dir image...\n", argv[0]); return 2; }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load model failed\n"); return 1; }
    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = getenv("LLCPP_CPU") ? false : true;
    cp.print_timings = true;
    cp.warmup = false;
    cp.image_min_tokens = atoi(argv[3]);
    cp.image_max_tokens = atoi(argv[4]);
    cp.n_threads = 16;
    mtmd_context * ctx = mtmd_init_from_file(argv[2], model, cp);
    if (!ctx) { fprintf(stderr, "mtmd init failed\n"); return 1; }
    // vocab_only skips the text hparams (n_embd_inp reads 0); Qwen4-35B-A3B's text hidden size is 2048
    const int n_embd = llama_model_n_embd_inp(model) > 0 ? llama_model_n_embd_inp(model) : 2048;
    fprintf(stderr, "n_embd used: %d\n", n_embd);
    for (int a = 6; a < argc; a++) {
        const char * path = argv[a];
        const char * base = strrchr(path, '/') ? strrchr(path, '/') + 1 : path;
        mtmd_helper_init_opt opt{};
        mtmd_helper_bitmap_wrapper bw = mtmd_helper_bitmap_init_from_file(ctx, path, false, opt);
        if (!bw.bitmap) { printf("%s ERROR load\n", base); fflush(stdout); continue; }
        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        std::string prompt = mtmd_default_marker();
        mtmd_input_text txt{prompt.c_str(), prompt.size(), false, true};
        const mtmd_bitmap * bms[1] = {bw.bitmap};
        if (mtmd_tokenize(ctx, chunks, &txt, bms, 1) != 0) { printf("%s ERROR tokenize\n", base); continue; }
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) {
            const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, i);
            if (mtmd_input_chunk_get_type(ch) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
            const mtmd_image_tokens * it = mtmd_input_chunk_get_tokens_image(ch);
            size_t nt = mtmd_input_chunk_get_n_tokens(ch);
            if (mtmd_encode_chunk(ctx, ch) != 0) { printf("%s ERROR encode\n", base); break; }
            float * e = mtmd_get_output_embd(ctx);
            std::string op = std::string(argv[5]) + "/" + base + ".emb_f32";
            FILE * f = fopen(op.c_str(), "wb");
            fwrite(e, sizeof(float), nt * (size_t) n_embd, f);
            fclose(f);
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
            printf("%s %zu %zu %zu %d\n", base, mtmd_image_tokens_get_nx(it), mtmd_image_tokens_get_ny(it), nt,
                   (int) mtmd_input_chunk_get_n_pos(ch));
#pragma GCC diagnostic pop
            fflush(stdout);
        }
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bw.bitmap);
    }
    mtmd_free(ctx);
    llama_model_free(model);
    return 0;
}
