// kpf：prefill（一次 T 個 token）用的 kernel。decode 用的在 src/cuda/kops（非 matvec）與 src/cuda/kq（量化 matvec / GEMM）。
//
// 共通約定（與 kops.h 相同的部分不再重複）
//   - 所有指標都是裝置記憶體；函式只送 kernel，不同步、不配置記憶體（暫存由呼叫端給，大小用 *_ws_bytes 查），可以放進 CUDA Graph。
//   - activation 預設 FP32、列優先，第 t 個 token 是第 t 列；T 是這段的 token 數（1…KPF_TMAX）。
//   - 權重是模型檔原樣（Strata 的 S_K 與 BF16，型別編號同 kq.h）；kpf_gemm 另外可選 INT8 / FP8 / FP4 的影子權重（kpf_gemm.h）。
//   - 狀態的格式跟 decode（kops.h）完全一樣：DeltaNet 的 S 與 conv 狀態、KV cache（kops_kv）、PLE 的 conv 狀態。
//     prefill 寫完就能直接接 kops 的 decode。
//   - 回傳 0 = 成功，負值 = 參數錯誤（kpf_err_str），正值 = cudaError_t。
//
// 各部分的 API 在子標頭：
//   kpf_gemm.h  FP16 tensor core GEMM（權重在 kernel 內解碼；另有 INT8 / FP8 / FP4 activation 與影子權重）
//   kpf_gdn.h   chunked Gated DeltaNet（WY、chunk 64、tensor core），含 conv1d / 衰減 / β over T
//   kpf_q4.h    Qwen4（Strata Ultra）：S_K 權重的精確 INT8 GEMM、routed expert、HC、PLE、router、QSA attention
//   kpf_ms.h    多序列 prefill 一次 launch 做所有序列（PLE、rope、QSA 的序列表版；用的人自己 include）
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CUstream_st *kpf_stream; // = cudaStream_t

enum {
    KPF_TMAX = 32768, // 一段最多幾個 token
};

enum {
    KPF_EARG = -1,   // 參數不合法
    KPF_ETYPE = -2,  // 不支援的權重型別
    KPF_EALIGN = -3, // 對齊不符
};
const char *kpf_err_str(int err);

#ifdef __cplusplus
}
#endif

#include "kpf_gemm.h"
#include "kpf_gdn.h"
#include "kpf_q4.h"
