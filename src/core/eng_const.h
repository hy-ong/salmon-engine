// 兩個後端的引擎層共用的常數（模型的維度在 model.h）
#pragma once

enum {
    SM_NLIN = 30, SM_NATT = 10, // DeltaNet、attention 的層數
    SM_EOS = 248044,            // <|endoftext|>
    SM_KV_ALIGN = 4096,         // KV 容量的對齊（token）
    SM_SNAP_MAX = 8,            // 一個 slot 最多幾份快照
    SM_CK = 64,                 // 檢查點的對齊（token）：跨請求能用的狀態都在它的倍數
    // SM_PF：單獨跑的長 prompt 每幾個 token 問一次讓不讓（pf_yield）；讓出的分段之後剩 SM_PF_TAIL 以內的尾巴併進前一段
    SM_PF = 6144, SM_PF_TAIL = SM_PF / 8,
};
