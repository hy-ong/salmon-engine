// qwenark: Strata 的 .strata 容器（v1.x，16 KiB 版面）讀取器：檔頭、section 表、S0 manifest（zstd JSON）、
// S1 trunk tensor 表、S3 expert 目錄；S1 與 S4 做成 st_file 區域（mmap，src_path / src_off 指向原檔，給 wload.c 用 O_DIRECT 讀）。
//
// 版面與檢查規則依 Strata 原始碼（engine/include/strata/artifact/strata_layout.hpp、engine/src/artifact/strata_reader.cpp、
// engine/src/q4lite/q4_file.cpp 的 validate_directory），以 C 重寫。原始碼的授權：
//   MIT License — Copyright (c) 2026 Niko1221 and the Strata contributors
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation
//   files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy,
//   modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software
//   is furnished to do so, subject to the following conditions: The above copyright notice and this permission notice shall be
//   included in all copies or substantial portions of the Software.
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
//   OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
//   LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR
//   IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//
// 容器：
//   檔頭 16 KiB：0x00 magic "STRATA\0\x01"、0x08 u32 flags、0x0C u16 profile、0x0E u16 num_sections（6）、0x10 u16 tile_layout_id、
//   0x20 起 6 筆 64 B 的 section 表 {u64 file_offset, u64 byte_length, u8 sha256[32], u32 section_id, u32 flags, u64 reserved}。
//   （舊的 4 KiB 版面：表在 0x10、4 KiB 對齊；也認，但 S3 的筆數照位元組長度算）
//   S0 manifest：一個 zstd frame（後面可能有 skippable frame 補頁，只解第一個），JSON。
//   S1 trunk：manifest.trunk_tensors[] = {name, format, shape, offset（相對 S1）, bytes}。
//   S3 expert 目錄：每筆 32 B（sm_strata_expert），索引 = 層 × 256 + expert_id。
//   S4 expert slab：body_offset 相對 S4，16 KiB 對齊。S2（預取提示）、S5（selfcheck）forward 用不到。
//
// 權重格式（Strata 自有，不是 ggml）：superblock = 256 個權重，檔頭 6 B（fp16 D + 4 個 u8 子 scale u[g]，eff[g] = D·u[g]/255，
// 各管 64 個權重），w[i] = (q[i] − half)·eff[i >> 6]。各格式的位元組數見 sm_sq_sb_bytes，解碼見 Strata 的 q4_codec.hpp。
// S_K 矩陣（dense 與 expert）存的是 W·H（H = 沿 K 軸每 128 一塊的正規化 Walsh–Hadamard），計算時對 activation 做 FWHT-128。
#pragma once
#include "json.h"
#include "st.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// 格式碼：1–8 = Strata 的 S_K 編碼（與 S3 目錄的 gu_code / dn_code 相同）；其餘是一般 dtype（qwenark 自訂，不在檔案裡）
enum {
    SQ_S1_5 = 1, SQ_S2_K = 2, SQ_S3_K = 3, SQ_S4_K = 4, SQ_S5_K = 5, SQ_S6_K = 6, SQ_S2_E8P = 7, SQ_S8_K = 8,
    SQ_F32 = 32, SQ_F16 = 33, SQ_BF16 = 34, SQ_U8 = 35, SQ_I16 = 36, SQ_BIN = 37,
    SQ_Q8_0 = 40,  // qwenark: ggml Q8_0（GGUF 原生載入，model_gguf.c）：每 32 個值一塊 34 B = fp16 d + 32 個 int8，w = d·q；沒有 FWHT 旋轉
    SQ_SB = 256,   // 每個 superblock 的權重數
    SQ_FWHT = 128, // FWHT 區塊
};
// 一個 superblock 的位元組數（S_K）；其他格式回傳 0
size_t sm_sq_sb_bytes(int code);
// numel 個元素的位元組數（S_K：numel 要是 256 的倍數）；不認得回傳 0
uint64_t sm_sq_bytes(int code, uint64_t numel);
const char *sm_sq_name(int code);
int sm_sq_code(const char *name); // manifest 的 format 字串 → 格式碼；不認得回傳 0

typedef struct {
    uint64_t off, len; // 檔案中的位元組位置與長度
    uint32_t id, flags;
} sm_strata_sec;

typedef struct {
    char *name;
    int fmt;           // SQ_*
    int ndim;
    int64_t shape[4];
    uint64_t off;      // 相對 S1
    uint64_t bytes;
} sm_strata_tensor;

// S3 目錄的一筆（32 B，小端序；與 Strata 的 StrataExpertEntry 相同）
typedef struct __attribute__((packed)) {
    uint16_t expert_id;
    uint8_t gu_code, dn_code; // SQ_S*：gate+up 與 down 的格式
    uint16_t cluster_id, flags;
    uint64_t body_offset;     // slab 在 S4 內的位置（16 KiB 對齊）
    uint32_t body_bytes;      // slab 位元組（補到 16 KiB）
    uint32_t dn_offset;       // W_dn 在 slab 內的起點
    uint32_t aux[2];
} sm_strata_expert;
_Static_assert(sizeof(sm_strata_expert) == 32, "StrataExpertEntry 是 32 B");

typedef struct {
    char *path;
    int fd;
    uint64_t fsize;
    uint32_t flags;
    uint16_t profile, nsec, tile_layout;
    bool page16k;            // 16 KiB 版面（表在 0x20）
    sm_strata_sec sec[6];
    char *manifest;          // S0 解開的 JSON 文字（NUL 結尾）
    size_t manifest_len;
    js *man;                 // 解析後的 manifest
    sm_strata_tensor *t;     // trunk_tensors（依名稱排序）
    int nt;
    sm_strata_expert *dir;   // S3（ndir 筆；開檔時不讀，sm_strata_load_dir 才讀）
    int ndir;
} sm_strata;

// 開檔：檔頭、section 表、S0 manifest、trunk tensor 表（檢查每個 tensor 在 S1 裡、位元組數與格式 × 形狀相符）。不讀 S1 / S4 的內容
sm_strata *sm_strata_open(const char *path, char *err, size_t errlen);
void sm_strata_close(sm_strata *s);
const sm_strata_tensor *sm_strata_find(const sm_strata *s, const char *name);

// 讀 S3 的前 n 筆（n = 層數 × 每層 expert 數，由呼叫端依 manifest 給），並照 Strata 的 validate_directory 檢查：
// expert_id 對得上、slab 16 KiB 對齊且在 S4 內、dn_offset = 前綴 + gu 的位元組數、body_bytes 是 slab 補到 16 KiB、所有 slab 剛好鋪滿 S4。
// rows_gu / k_gu（gate+up 的列數與 K）、rows_dn / k_dn（down）。前綴（slab 開頭的 fp16 S_xd[k_dn]）由檔案決定，
// 所有 expert 要一致：*sxd_bytes = 2·k_dn（Ultra）或 0（MTP）
bool sm_strata_load_dir(sm_strata *s, int n, int rows_gu, int k_gu, int rows_dn, int k_dn, uint32_t *sxd_bytes, char *err, size_t errlen);

// 一個 section 做成 st_file 區域：mmap [off 往下對齊到 page, off + len)，src_path / src_off 指向原檔（GPU loader 從這裡 O_DIRECT 讀）。
// *base 寫入 section 起點在區域內的位元組位置（page 對齊多出來的部分）。tensors 由呼叫端加
st_file *sm_strata_region(const sm_strata *s, int sec, const char *tag, uint64_t *base, char *err, size_t errlen);

// 從檔案讀 n 位元組（一般 pread）
bool sm_strata_pread(const sm_strata *s, uint64_t off, void *dst, size_t n);
