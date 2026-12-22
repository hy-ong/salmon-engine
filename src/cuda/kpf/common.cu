// kpf 的共用部分：錯誤訊息。
#include "kpf.h"
#include <cuda_runtime.h>

extern "C" const char *kpf_err_str(int err) {
    switch (err) {
    case 0: return "ok";
    case KPF_EARG: return "kpf: invalid argument";
    case KPF_ETYPE: return "kpf: unsupported weight type";
    case KPF_EALIGN: return "kpf: misaligned pointer";
    default: return err > 0 ? cudaGetErrorString((cudaError_t)err) : "kpf: unknown error";
    }
}
