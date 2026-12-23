#include "eng_slots.h"
#include <string.h>

void sm_snap_rm(sm_slot_meta *S, int i) {
    memmove(&S->snaps[i], &S->snaps[i + 1], sizeof S->snaps[0] * (size_t)(S->nsnap - i - 1));
    S->snaps[--S->nsnap] = (sm_snap_meta){0};
}
