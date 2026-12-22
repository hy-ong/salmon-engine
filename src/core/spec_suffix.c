// qwenark: imported from qwental v1.8.0 (src/engine.c 的 sm_engine_generate_ex 後綴猜測段落，tag v1.8.0 = 7ca8eec). Changes for qwenark are marked "qwenark:".
// 後綴猜測與「後綴 / DFlash2」的取捨；用法見 spec_suffix.h
#include "spec_suffix.h"
#include <stdlib.h>

void sm_suf_cfg_env(sm_suf_cfg *c) {
    c->on = getenv("SALMON_SUFFIX") ? atoi(getenv("SALMON_SUFFIX")) != 0 : true;
    c->m = getenv("SALMON_SUF_M") ? atoi(getenv("SALMON_SUF_M")) : 8;
    c->lng = getenv("SALMON_SUF_LONG") ? atoi(getenv("SALMON_SUF_LONG")) : 20;
    c->skip_on = !getenv("SALMON_DF_NOSKIP");
}

void sm_suf_find(const sm_suf_cfg *c, const int32_t *seq, int ns, sm_suf *s) {
    int best_i = -1, best_m = 0, ks = 0;
    if (c->on && ns >= 4) {
        for (int i = ns - 2; i >= 2 && best_m < 32; i--) { // 最近的匹配優先；匹配長度最多量到 32
            if (seq[i] != seq[ns - 1] || seq[i - 1] != seq[ns - 2] || seq[i - 2] != seq[ns - 3]) continue;
            int m = 3;
            while (m < 32 && i - m >= 0 && seq[i - m] == seq[ns - 1 - m]) m++;
            if (m > best_m) { best_m = m; best_i = i; }
            if (best_m >= c->m) break;
        }
        if (best_i >= 0)
            while (ks < SM_SPEC_VBMAX - 1 && best_i + 1 + ks < ns) { s->sf[ks] = seq[best_i + 1 + ks]; ks++; }
    }
    s->best_i = best_i;
    s->best_m = best_m;
    s->ks = ks;
    // 照抄：匹配很長（≥ SALMON_SUF_LONG，預設 20）且後綴給得出一整輪。離線量過（code / edit）這時後綴猜中的比 DFlash2 多
    s->copy = ks == SM_SPEC_VBMAX - 1 && best_m >= c->lng;
}

bool sm_suf_use(const sm_suf_cfg *c, const sm_suf *s, int32_t *dr, int *nd) {
    // 照抄時 DFlash2 給滿一整輪又與後綴不同，多半是要改的地方（離線量過 edit：DFlash2 平均接受 6.4、後綴 3.4），用 DFlash2
    bool agree = true;
    for (int i = 0; s->copy && i < *nd && agree; i++) agree = s->sf[i] == dr[i];
    const bool copy_ok = s->copy && (*nd < SM_SPEC_VBMAX - 1 || agree);
    // 用後綴：照抄、或後綴提出的比 DFlash2 多且（匹配 ≥ SALMON_SUF_M、DFlash2 這輪沒把握（< 2 個）、或兩者第一個 token 一致）
    if (s->ks >= 2 && (copy_ok || (s->ks > *nd && (s->best_m >= c->m || *nd < 2 || s->sf[0] == dr[0])))) {
        for (int i = 0; i < s->ks; i++) dr[i] = s->sf[i];
        *nd = s->ks;
        return true;
    }
    return false;
}

bool sm_suf_df_skip(const sm_suf_cfg *c, const sm_suf *s, bool used, bool gacc) {
    return gacc && c->skip_on && used && s->copy;
}
