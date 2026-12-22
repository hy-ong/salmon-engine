# kdraft：DFlash2 drafter 的 CUDA 版（src/cuda/kdraft/）與測試（tests/kdraft/）。由 Makefile 引入；用 libkops 的 kops_embed。
KDRAFT_CU  := $(wildcard src/cuda/kdraft/*.cu)
KDRAFT_HDR := $(wildcard src/cuda/kdraft/*.h) $(wildcard src/cuda/kdraft/*.cuh) src/cuda/kops/kops.h
KDRAFT_OBJ := $(patsubst src/cuda/kdraft/%.cu,$(BUILD)/obj/kdraft/%.o,$(KDRAFT_CU))
KDRAFT_LIB := $(BUILD)/libkdraft.a
KDRAFT_NVX ?=

$(BUILD)/obj/kdraft:
	mkdir -p $@
$(BUILD)/obj/kdraft/%.o: src/cuda/kdraft/%.cu $(KDRAFT_HDR) | $(BUILD)/obj/kdraft
	$(NVCC) $(NVFLAGS) $(KDRAFT_NVX) -c $< -o $@
$(KDRAFT_LIB): $(KDRAFT_OBJ)
	ar rcs $@ $^

$(BUILD)/kd_test: tests/kdraft/kd_test.cu $(KDRAFT_LIB) $(KOPS_LIB) $(KDRAFT_HDR)
	$(NVCC) $(NVFLAGS) $< $(KDRAFT_LIB) $(KOPS_LIB) -o $@ -lpthread

# 黃金資料（Mac 上 tests/kdraft/gen_golden.sh 產生）：KDRAFT_REF 目錄裡的 <p>.taps、<p>.dfdump
KDRAFT_PACK  ?= models/dflash2-incoai/qwen3.8-flash-next-dflash2.q4_0-selq4.pack
KDRAFT_VOCAB ?= models/dflash2-incoai/draft_vocab.bin
KDRAFT_REF   ?= refs/kdraft
KDRAFT_LOCK  ?= $(HOME)/qwenark/build/gpu.lock
KDRAFT_PY    ?= python3

.PHONY: kdraft kdraft-test kdraft-ref kdraft-bench
kdraft: $(KDRAFT_LIB) $(BUILD)/kd_test
# 對照 qwental（Metal）的 DFlash2：path、前 16 名、平均猜中數
kdraft-test: kdraft
	for p in p1_zh p2_en p3_code; do \
	  flock $(KDRAFT_LOCK) ./$(BUILD)/kd_test --pack $(KDRAFT_PACK) --vocab $(KDRAFT_VOCAB) --gguf $(MODEL) --taps $(KDRAFT_REF)/$$p.taps \
	    --npr $$(tr ',' '\n' < tests/ref/prompts/$$p.ids | grep -c .) --ref $(KDRAFT_REF)/$$p.dfdump || exit 1; done
# 對照 numpy 參考（tests/kdraft/kd_ref.py；需要有 numpy 的 KDRAFT_PY）：p2_en 的第一塊
kdraft-ref: kdraft
	n=$$(tr ',' '\n' < tests/ref/prompts/p2_en.ids | grep -c .); \
	flock $(KDRAFT_LOCK) ./$(BUILD)/kd_test --pack $(KDRAFT_PACK) --vocab $(KDRAFT_VOCAB) --gguf $(MODEL) --taps $(KDRAFT_REF)/p2_en.taps \
	  --npr $$n --max 4 --dump $(BUILD)/kdraft_dump --dump-s $$((n + 2)) && \
	$(KDRAFT_PY) -I tests/kdraft/kd_ref.py $(KDRAFT_PACK) $(KDRAFT_VOCAB) $(MODEL) $(KDRAFT_REF)/p2_en.taps $$((n + 2)) $(BUILD)/kdraft_dump
kdraft-bench: kdraft
	flock $(KDRAFT_LOCK) ./$(BUILD)/kd_test --pack $(KDRAFT_PACK) --vocab $(KDRAFT_VOCAB) --gguf $(MODEL) --bench 200
