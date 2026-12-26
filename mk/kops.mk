# kops：decode 用的非 matvec kernel（src/cuda/kops/）與測試（tests/kops/）。由 Makefile 引入。
KOPS_NVX ?=
KOPS_CU  := $(wildcard src/cuda/kops/*.cu)
KOPS_HDR := $(wildcard src/cuda/kops/*.h) $(wildcard src/cuda/kops/*.cuh) src/cuda/kq/kq.h src/cuda/kq/kq_qact.cuh src/cuda/kq/pdl_early.cuh # common.cuh 引入 kq_qact.cuh（producer 的量化）
KOPS_OBJ := $(patsubst src/cuda/kops/%.cu,$(BUILD)/obj/kops/%.o,$(KOPS_CU)) $(BUILD)/obj/kops/ple_cpu.o
KOPS_LIB := $(BUILD)/libkops.a

$(BUILD)/obj/kops:
	mkdir -p $@
$(BUILD)/obj/kops/%.o: src/cuda/kops/%.cu $(KOPS_HDR) | $(BUILD)/obj/kops
	$(NVCC) $(NVFLAGS) $(KOPS_NVX) -Isrc/cuda/kops -c $< -o $@
# -ffp-contract=off：查表的解量化與 FWHT-128 不併成 FMA（與 GPU 查表逐位元相同）
$(BUILD)/obj/kops/ple_cpu.o: src/cuda/kops/ple_cpu.c src/cuda/kops/kops.h | $(BUILD)/obj/kops
	$(CC) $(CFLAGS) -O3 -ffp-contract=off -Isrc/cuda/kops -c $< -o $@
$(KOPS_LIB): $(KOPS_OBJ)
	ar rcs $@ $^

# 測試工具：tests/kops/kops_*.cu 各編一個執行檔（只編存在的，任何一個 commit 都建得起來）
KOPS_TOOLS := $(patsubst tests/kops/%.cu,$(BUILD)/%,$(wildcard tests/kops/kops_*.cu))
$(BUILD)/kops_%: tests/kops/kops_%.cu $(KOPS_LIB) $(KOPS_HDR)
	$(NVCC) $(NVFLAGS) $(KOPS_NVX) -Isrc/cuda/kops $< $(KOPS_LIB) -o $@ -lpthread

.PHONY: kops kops-test kops-test-synth kops-bench
kops: $(KOPS_LIB) $(KOPS_TOOLS)
# numpy 參考：合成權重（Strata 官方 Qwen4-35B-A3B 的 tensor 名稱、形狀、型別與慣例，不需要模型）。需要 KOPS_PY（有 numpy 的 python；numpy 在 user site 時用 KOPS_PY=python3，不加 -I）
KOPS_PY ?= python3 -I
KOPS_LOCK ?= $(HOME)/salmon-engine-gpu.lock
kops-test-synth: kops
	flock $(KOPS_LOCK) $(KOPS_PY) tests/kops/kops_check.py --run $(BUILD)/kops_run --dir $(BUILD)/kops_test
# 同上，另加真實的 PLE 表（KOPS_PLE = Strata 的 Qwen4-35B-A3B-PLE-Q8_0.gguf）的雜湊 / 查表抽查（只讀用到的幾列）
KOPS_PLE ?=
kops-test: kops
	flock $(KOPS_LOCK) $(KOPS_PY) tests/kops/kops_check.py --run $(BUILD)/kops_run --dir $(BUILD)/kops_test --ple $(KOPS_PLE)
kops-bench: kops
	flock $(KOPS_LOCK) ./$(BUILD)/kops_bench
