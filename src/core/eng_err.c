#include "eng_err.h"
#include <stdarg.h>
#include <stdio.h>

static __thread char g_err[1024];
const char *eng_err(void) { return g_err; }
bool eng_fail(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_err, sizeof g_err, fmt, ap);
    va_end(ap);
    return false;
}
void eng_err_clear(void) { g_err[0] = 0; }
