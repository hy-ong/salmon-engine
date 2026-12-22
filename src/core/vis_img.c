// engine.h 的 vision API 裡不需要 GPU 的部分：sm_vis_strerror / set_max_pixels / probe / prep / img_info / img_free（任何執行緒）
#include "vis_img.h"
#include "plat.h"
#include <stdlib.h>
#include <string.h>

_Static_assert((int)SM_VIS_E_ARG == (int)VIS_E_ARG && (int)SM_VIS_E_FORMAT == (int)VIS_E_FORMAT && (int)SM_VIS_E_16BIT == (int)VIS_E_16BIT &&
                   (int)SM_VIS_E_DECODE == (int)VIS_E_DECODE && (int)SM_VIS_E_TOO_LARGE == (int)VIS_E_TOO_LARGE && (int)SM_VIS_E_ASPECT == (int)VIS_E_ASPECT &&
                   (int)SM_VIS_E_NOMEM == (int)VIS_E_NOMEM,
               "SM_VIS_E_* 與 vis_pre.h 的 VIS_E_* 同值");

const char *sm_vis_strerror(int err) {
    if (err == SM_VIS_E_NOVIS) return "this model has no vision weights (no *Vision.strata / mmproj in the model directory)";
    if (err == SM_VIS_E_UNSUPPORTED) return "image input is not supported by this engine backend yet (the model has vision weights, but they are not used)";
    if (err == SM_VIS_E_GPU) return "vision encoder failed on the GPU (weights, memory or kernel)";
    if (err == SM_VIS_E_ARG) return "invalid image argument (max_tokens must be 64..16384)";
    return vis_strerror(err);
}

static long long max_src_pixels; // sm_vis_set_max_pixels（0 = vis_pre 的預設）
void sm_vis_set_max_pixels(long long n) { max_src_pixels = n > 0 ? n : 0; }

static bool opts_of(int max_tokens, vis_pre_opts *o) {
    *o = (vis_pre_opts){0};
    o->max_src_pixels = max_src_pixels;
    if (max_tokens <= 0) max_tokens = SM_VIS_MAX_TOKENS;
    if (max_tokens < SM_VIS_MIN_TOKENS || max_tokens > SM_VIS_MAX_TOKENS) return false;
    o->min_tokens = SM_VIS_MIN_TOKENS;
    o->max_tokens = max_tokens;
    return true;
}

int sm_vis_probe(const void *buf, size_t len, int max_tokens, int *gh, int *gw) {
    vis_pre_opts o;
    vis_image im;
    if (!opts_of(max_tokens, &o) || !gh || !gw) return SM_VIS_E_ARG;
    const int rc = vis_pre_probe(buf, len, &o, &im);
    if (rc) return rc;
    *gh = im.gh / VIS_MERGE;
    *gw = im.gw / VIS_MERGE;
    return im.n_tokens;
}

int sm_vis_prep(const void *buf, size_t len, int max_tokens, sm_vis_img **out) {
    vis_pre_opts o;
    if (!out) return SM_VIS_E_ARG;
    *out = NULL;
    if (!opts_of(max_tokens, &o)) return SM_VIS_E_ARG;
    sm_vis_img *p = calloc(1, sizeof *p);
    if (!p) return SM_VIS_E_NOMEM;
    const int rc = vis_pre_load(buf, len, &o, &p->im);
    if (rc) { free(p); return rc; }
    const double t0 = sm_now();
    vis_image_sha256(&p->im, p->sha);
    p->ms_sha = (sm_now() - t0) * 1e3;
    *out = p;
    return 0;
}

void sm_vis_img_info(const sm_vis_img *p, int *gh, int *gw, uint8_t sha[32]) {
    if (!p) return;
    if (gh) *gh = p->im.gh / VIS_MERGE;
    if (gw) *gw = p->im.gw / VIS_MERGE;
    if (sha) memcpy(sha, p->sha, 32);
}

void sm_vis_img_free(sm_vis_img *p) {
    if (!p) return;
    vis_image_free(&p->im);
    free(p);
}
