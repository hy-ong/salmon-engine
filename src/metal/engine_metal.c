// engine.h 的 Metal 實作。Qwen4 的 Metal 引擎還沒寫：這裡只有不需要引擎就有答案的部分，沒有假的替代品，
// 所以 qwenark-serve 與 run 在 macOS 連結會失敗，連結器列出的 undefined symbol 就是還要在這裡（或 src/metal/ 的其他檔）實作的函式。
// 不用再寫的（src/core 已經有）：
//   engine_cpu.c：qw_engine_sample、qw_engine_spec_accept、qw_engine_par_clip
//   vis_img.c：qw_vis_strerror、qw_vis_set_max_pixels、qw_vis_probe、qw_vis_prep、qw_vis_img_info、qw_vis_img_free
//   gpu_metal.m：gpu_api.h 的全部
#include "engine.h"

const char *qw_engine_backend_name(void) { return "metal"; }
