# CUDA 後端：在 DGX Spark（GB10，aarch64 Linux）上建置。C 用 gcc / clang 的 C23，CUDA 用 nvcc -arch=sm_121a。
# 依 docs/SPARK.md：固定 CUDA 13.0（/usr/local/cuda-13.0），不用 /usr/local/cuda 這個 symlink；cudart 靜態連結。
CC      ?= gcc
CUDA    ?= /usr/local/cuda-13.0
NVCC    ?= $(CUDA)/bin/nvcc
ARCH    ?= sm_121a
CSTD    := $(shell $(CC) -std=c23 -E -x c /dev/null >/dev/null 2>&1 && echo c23 || echo c2x)
CFLAGS  ?= -O2
CFLAGS  += -std=$(CSTD) -Wall -Wextra -fopenmp -D_GNU_SOURCE -Isrc -Isrc/core -Isrc/plat -Isrc/plat/linux -Isrc/cuda -Itools -I$(BUILD) -I$(CUDA)/include
NVFLAGS ?= -O3 -lineinfo
NVFLAGS += -std=c++17 -arch=$(ARCH) -Isrc -Isrc/core -Isrc/cuda -Xcompiler -Wall
# 一次 forward 最多幾列（預設 128，見 kops.h 的 SM_BMAX；範圍 64–128）。改了要用另一個 BUILD 目錄（物件檔不會因為它重編）：make BMAX=72 BUILD=build-b72
ifdef BMAX
CFLAGS  += -DSM_BMAX=$(BMAX)
NVFLAGS += -DSM_BMAX=$(BMAX)
endif
LDLIBS  := -fopenmp -L$(CUDA)/lib64 -lcudart_static -lstdc++ -ldl -lrt -lpthread -lm -lzstd
LDCPU   := -fopenmp -ldl -lpthread -lm -lzstd
# vision 的 JPEG 解碼：系統的 libjpeg-turbo（libjpeg.so.8；標頭在 src/third_party/libjpeg-turbo）。用到的目標才檢查，
# 找不到或不是 libjpeg-turbo 就停（逐位元對上 HF 只驗證過 libjpeg-turbo）。理由見 src/third_party/README.md
JPEG_SO := $(shell $(CC) -print-file-name=libjpeg.so.8)
LDJPEG   = $(if $(shell grep -qs "libjpeg-turbo version" "$(JPEG_SO)" && echo y),$(JPEG_SO),$(error libjpeg.so.8 of libjpeg-turbo not found (got "$(JPEG_SO)"); vision JPEG decoding needs it (Ubuntu package libjpeg-turbo8)))
BUILD   := build
MODEL   ?= models/qwen4-ultra
GPU_LOCK ?= $(HOME)/salmon-engine-gpu.lock

.PHONY: all clean test test-model load-bench refcmp q4-verify
all: $(BUILD)/salmon-serve $(BUILD)/run $(BUILD)/refcmp $(BUILD)/tokcheck $(BUILD)/chatcheck $(BUILD)/chattest $(BUILD)/serve_sched_unit \
     $(BUILD)/diagcheck $(BUILD)/sysstatcheck $(BUILD)/gpu_smoke $(BUILD)/strataload $(BUILD)/nfcheck $(BUILD)/eng_slots_unit $(BUILD)/spec_policy_unit $(BUILD)/spec_suffix_unit $(BUILD)/sched_calc_unit $(BUILD)/ssd_index_unit $(BUILD)/think_loop_unit

$(BUILD) $(BUILD)/obj:
	mkdir -p $@

# ---- 物件檔
HDRS := $(wildcard src/core/*.h) $(wildcard src/cuda/*.h) $(wildcard src/plat/*.h) $(wildcard src/plat/linux/*.h) src/cuda/kops/kops.h src/cuda/kq/kq.h $(wildcard src/cuda/kpf/*.h) src/cuda/kdraft/kdraft.h src/cuda/kvis/kvis.h
$(BUILD)/obj/%.o: src/core/%.c $(HDRS) | $(BUILD)/obj
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD)/obj/%.o: src/cuda/%.c $(HDRS) | $(BUILD)/obj
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD)/obj/%.o: src/plat/%.c $(HDRS) | $(BUILD)/obj
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD)/obj/%.o: src/plat/linux/%.c $(HDRS) | $(BUILD)/obj
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD)/obj/gpu_cuda.o: src/cuda/gpu_cuda.cu src/cuda/gpu.h src/core/gpu_api.h | $(BUILD)/obj
	$(NVCC) $(NVFLAGS) -c $< -o $@
$(BUILD)/obj/eng_k.o: src/cuda/eng_k.cu src/cuda/eng.h src/cuda/kops/kops.h | $(BUILD)/obj
	$(NVCC) $(NVFLAGS) -c $< -o $@
$(BUILD)/obj/eng_hc.o: src/cuda/eng_hc.cu src/cuda/eng.h src/cuda/kops/kops.h | $(BUILD)/obj
	$(NVCC) $(NVFLAGS) -c $< -o $@
$(BUILD)/obj/eng_nf.o: src/cuda/eng_nf.cu src/cuda/eng_nf.h src/cuda/eng.h | $(BUILD)/obj
	$(NVCC) $(NVFLAGS) -c $< -o $@
$(BUILD)/obj/eng_mtp_k.o: src/cuda/eng_mtp_k.cu src/cuda/eng_mtp_k.h | $(BUILD)/obj
	$(NVCC) $(NVFLAGS) -c $< -o $@
$(BUILD)/obj/eng_mtp4_k.o: src/cuda/eng_mtp4_k.cu src/cuda/eng_mtp4_k.h src/cuda/kops/common.cuh | $(BUILD)/obj
	$(NVCC) $(NVFLAGS) -c $< -o $@

O := $(BUILD)/obj
include mk/kops.mk
include mk/kq.mk
include mk/kpf.mk
include mk/kdraft.mk
CORE   := $(O)/plat.o $(O)/plat_posix.o
TOK    := $(O)/tok.o
CHAT   := $(O)/chat.o $(O)/json.o
MODELO := $(O)/model.o $(O)/model_gguf.o $(O)/st.o $(O)/strata.o $(O)/gguf.o $(O)/ggml_dq.o
MODELO += $(O)/vis_load.o
include mk/kvis.mk
# Qwen4 第 1 階段：推測解碼（eng_spec.c 的 SM_SPEC_QWEN38：DFlash2 的 kdraft、MTP 的 eng_mtp*）、
# HC 的 FP8 影子（eng_hc.cu）都不建進 engine（之後的階段重做）
# vision：eng_vis（圖片 → embedding）、vis_dev（權重載進 GPU）、vis_img / vis_pre（前處理，連結要 $(LDJPEG)）、libkvis（encoder）
ENGINE := $(O)/engine_cuda.o $(O)/eng_core.o $(O)/eng_kv.o $(O)/qwc_io.o $(O)/eng_bench.o $(O)/eng_k.o $(O)/eng_nf.o $(O)/eng_pf.o $(O)/eng_spec.o $(O)/eng_mtp4.o $(O)/eng_mtp4_k.o $(O)/eng_vr.o $(O)/eng_err.o $(O)/eng_stub.o \
          $(O)/eng_vis.o $(O)/vis_dev.o $(O)/vis_img.o $(O)/vis_pre.o \
          $(O)/spec_policy.o $(O)/spec_suffix.o $(O)/kq.o $(O)/kq_gemm_i8.o $(O)/kq_cpu.o $(KPF_LIB) $(KVIS_LIB) $(KOPS_LIB) $(O)/engine_cpu.o $(O)/wload.o $(MODELO) $(TOK) $(CHAT) $(CORE) $(O)/gpu_cuda.o
ENGINE += $(O)/sched_calc.o $(O)/ssd_index.o $(O)/think_loop.o

# dashboard.html → 位元組清單（gcc 13 沒有 #embed；serve.c 在有 #embed 的編譯器上直接 #embed）
$(BUILD)/dashboard_html.inc: src/core/dashboard.html | $(BUILD)
	od -An -v -tu1 $< | awk '{for (i = 1; i <= NF; i++) printf "%s,", $$i; print ""}' > $@
# slot 與快照的 metadata、策略（兩個後端共用）
ENGINE += $(O)/eng_slots.o $(O)/eng_par.o

# ---- 執行檔
$(BUILD)/salmon-serve: src/core/serve.c src/plat/diag.h src/plat/linux/sysstat.h $(BUILD)/dashboard_html.inc $(ENGINE) $(HDRS)
	$(CC) $(CFLAGS) -rdynamic src/core/serve.c $(ENGINE) -o $@ $(LDJPEG) $(LDLIBS)

$(BUILD)/refcmp: tools/refcmp.c $(ENGINE) $(HDRS)
	$(CC) $(CFLAGS) tools/refcmp.c $(ENGINE) -o $@ $(LDJPEG) $(LDLIBS)

$(BUILD)/run: src/core/run.c $(O)/run_vis.o $(ENGINE) $(HDRS)
	$(CC) $(CFLAGS) src/core/run.c $(O)/run_vis.o $(ENGINE) -o $@ $(LDJPEG) $(LDLIBS)

# serve.c 的排程 / 進場控制單元測試（#include serve.c；engine 只是連結進來，不會開）
$(BUILD)/serve_sched_unit: tests/serve_sched_unit.c src/core/serve.c src/plat/diag.h src/plat/linux/sysstat.h $(BUILD)/dashboard_html.inc $(ENGINE) $(HDRS)
	$(CC) $(CFLAGS) -O1 -rdynamic tests/serve_sched_unit.c $(ENGINE) -o $@ $(LDJPEG) $(LDLIBS)

$(BUILD)/tokcheck: tools/tokcheck.c $(TOK) $(O)/json.o $(O)/gguf.o $(CORE) $(HDRS)
	$(CC) $(CFLAGS) tools/tokcheck.c $(TOK) $(O)/json.o $(O)/gguf.o $(CORE) -o $@ $(LDCPU)

$(BUILD)/chatcheck: tools/chatcheck.c $(CHAT) $(HDRS)
	$(CC) $(CFLAGS) tools/chatcheck.c $(CHAT) -o $@ $(LDCPU)

# chat.c 的單元測試（不用 GPU；給 GGUF 路徑時另外測 tokenizer，只讀 metadata）
$(BUILD)/chattest: tools/chattest.c $(CHAT) $(TOK) $(HDRS)
	$(CC) $(CFLAGS) tools/chattest.c $(CHAT) $(TOK) -o $@ $(LDCPU)

$(BUILD)/diagcheck: tools/diagcheck.c src/plat/diag.h $(CORE)
	$(CC) $(CFLAGS) -rdynamic tools/diagcheck.c $(CORE) -o $@ $(LDCPU)

$(BUILD)/sysstatcheck: tools/sysstatcheck.c src/plat/linux/sysstat.h src/plat/sysstat_common.h $(CORE)
	$(CC) $(CFLAGS) tools/sysstatcheck.c $(CORE) -o $@ $(LDCPU)

$(BUILD)/gpu_smoke: tests/gpu_smoke.c $(CORE) $(O)/gpu_cuda.o src/cuda/gpu.h
	$(CC) $(CFLAGS) tests/gpu_smoke.c $(CORE) $(O)/gpu_cuda.o -o $@ $(LDLIBS)

# 非有限值防護的 GPU 單元測試（不用模型）
$(BUILD)/nfcheck: tests/nfcheck.c $(O)/eng_nf.o $(KPF_LIB) $(HDRS)
	$(CC) $(CFLAGS) tests/nfcheck.c $(O)/eng_nf.o $(KPF_LIB) -o $@ $(LDLIBS)

# slot 與快照的策略（純 CPU）
$(BUILD)/eng_slots_unit: tests/eng_slots_unit.c $(O)/eng_slots.o $(HDRS)
	$(CC) $(CFLAGS) tests/eng_slots_unit.c $(O)/eng_slots.o -o $@ $(LDCPU)

# 推測解碼的視窗策略、後綴猜測（純 CPU）
$(BUILD)/spec_policy_unit: tests/spec_policy_unit.c $(O)/spec_policy.o $(HDRS)
	$(CC) $(CFLAGS) tests/spec_policy_unit.c $(O)/spec_policy.o -o $@ $(LDCPU)
$(BUILD)/spec_suffix_unit: tests/spec_suffix_unit.c $(O)/spec_suffix.o $(HDRS)
	$(CC) $(CFLAGS) tests/spec_suffix_unit.c $(O)/spec_suffix.o -o $@ $(LDCPU)
# 兩個後端共用的排程計算（純 CPU）
$(BUILD)/sched_calc_unit: tests/sched_calc_unit.c $(O)/sched_calc.o $(HDRS)
	$(CC) $(CFLAGS) tests/sched_calc_unit.c $(O)/sched_calc.o -o $@ $(LDCPU)
# SSD 快取的索引（純 CPU）
$(BUILD)/ssd_index_unit: tests/ssd_index_unit.c $(O)/ssd_index.o $(HDRS)
	$(CC) $(CFLAGS) tests/ssd_index_unit.c $(O)/ssd_index.o -o $@ $(LDCPU)
# 思考的迴圈：偵測、歷史的切點、剪過之後快照還在不在（純 CPU）
$(BUILD)/think_loop_unit: tests/think_loop_unit.c $(O)/think_loop.o $(O)/eng_slots.o $(O)/sched_calc.o $(HDRS)
	$(CC) $(CFLAGS) tests/think_loop_unit.c $(O)/think_loop.o $(O)/eng_slots.o $(O)/sched_calc.o -o $@ $(LDCPU)

# vision 前處理對 HF transformers 的檢查（純 CPU；第二個參數給 HF 傾印目錄時另外拆解 JPEG 的誤差，見 tests/vis/README.md）
$(BUILD)/pre_test: tests/vis/pre_test.c src/core/vis_pre.c src/core/vis_pre.h src/third_party/stb_image.h $(wildcard src/third_party/libjpeg-turbo/*.h) $(CORE) | $(BUILD)
	$(CC) $(CFLAGS) tests/vis/pre_test.c $(CORE) -o $@ $(LDJPEG) $(LDCPU)

# Strata 模型目錄的檢查（manifest、對應、expert 目錄、PLE 表、抽查；--load 才用 GPU）
$(BUILD)/strataload: tools/strataload.c $(O)/vis_dev.o $(MODELO) $(O)/json.o $(O)/wload.o $(CORE) $(O)/gpu_cuda.o $(HDRS)
	$(CC) $(CFLAGS) tools/strataload.c $(O)/vis_dev.o $(MODELO) $(O)/json.o $(O)/wload.o $(CORE) $(O)/gpu_cuda.o -o $@ $(LDLIBS)

# MTP drafter 的傾印與量測（tests/gguf/mtp_ref.py 的輸入；#include eng_mtp4.c，所以連結時不帶 eng_mtp4.o）
$(BUILD)/mtp_dump: tests/gguf/mtp_dump.c src/cuda/eng_mtp4.c $(ENGINE) $(HDRS)
	$(CC) $(CFLAGS) tests/gguf/mtp_dump.c $(filter-out $(O)/eng_mtp4.o,$(ENGINE)) -o $@ $(LDJPEG) $(LDLIBS)

clean:
	rm -rf $(BUILD)

# ---- 測試
# 不用模型的：chat 單元測試、chat template 黃金檔、serve 排程、diag、sysstat、GPU 冒煙
test: all
test: $(BUILD)/pre_test
	./$(BUILD)/chattest
	sh tests/chat_golden.sh $(BUILD)/chatcheck
	./$(BUILD)/serve_sched_unit
	./$(BUILD)/diagcheck
	./$(BUILD)/sysstatcheck $(BUILD) 500
	./$(BUILD)/gpu_smoke
	./$(BUILD)/nfcheck
	./$(BUILD)/eng_slots_unit
	./$(BUILD)/spec_policy_unit
	./$(BUILD)/spec_suffix_unit
	./$(BUILD)/sched_calc_unit
	./$(BUILD)/ssd_index_unit $(BUILD)
	./$(BUILD)/think_loop_unit
	PRE_TEST_NO_TIMING=1 ./$(BUILD)/pre_test tests/vis

# 要模型的：GGUF tokenizer（與 v1.8.0 的 token id 比對）、chattest 的 tokenizer 部分、Strata 模型目錄的對應
test-model: all
	sh tests/tok_check.sh $(BUILD)/tokcheck $(MODEL)
	./$(BUILD)/chattest $(MODEL)
	./$(BUILD)/strataload $(MODEL)

# 權重載進 GPU 並量時間（一次只能一個載模型的工作：flock build/gpu.lock）
# 與 v1.8.0 的黃金參考比對（tests/ref；refs/ 在 Spark 上）
refcmp: $(BUILD)/refcmp
	flock $(GPU_LOCK) ./$(BUILD)/refcmp --gguf $(MODEL)

# 與官方 Strata（strata-q4-lite）比 greedy / teacher-forced KL，以及 batch == alone（Spark 上；Q4_NB="16 32" 另加大 batch）
q4-verify: all
	BUILD=$(BUILD) MODEL=$(MODEL) tests/q4_vs_strata.sh

load-bench: $(BUILD)/strataload
	flock $(GPU_LOCK) ./$(BUILD)/strataload --no-check --load --verify 8 $(MODEL)
