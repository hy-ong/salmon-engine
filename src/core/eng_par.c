// engine.h 的 par_* 裡只動 host 端狀態的（兩個後端共用；要碰 buffer 的用 sm_host_* 交給後端）
#include "eng_slots.h"

static sm_host *host(sm_engine *e) { return (sm_host *)e; } // SM_HOST 是 struct sm_engine 的第一個成員

void sm_engine_par_tag(sm_engine *e, int sid, int id) { sm_slot_meta *S = sm_host_slot(e, sid); if (S) S->tag = id; }
void sm_engine_par_persist(sm_engine *e, const int *pos, int n) {
    sm_host *h = host(e);
    h->npersist = h->npin_at = 0;
    for (int i = 0; i < n && i < 8; i++) h->persist[h->npersist++] = pos[i];
}
void sm_engine_par_snapat(sm_engine *e, const int *pos, int n) {
    sm_host *h = host(e);
    h->npin_at = 0;
    for (int i = 0; i < n && i < SM_PAR_SNAPAT_MAX; i++) h->snapat[h->npin_at++] = pos[i];
}
int sm_engine_par_copied(sm_engine *e) { return e ? host(e)->xs_n : 0; }
