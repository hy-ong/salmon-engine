// 前處理好的圖（engine.h 的 sm_vis_img）：後端的 vision encoder 直接讀 im.rgb
#pragma once
#include "engine.h"
#include "vis_pre.h"

struct sm_vis_img {
    vis_image im;
    uint8_t sha[32];
    double ms_sha;
};
