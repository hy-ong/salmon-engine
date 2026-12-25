# kq：GGUF 量化權重的 dequant / matvec / MoE kernel（src/cuda/kq）與測試（tests/kq）
#   make kq              建 build/kq_test、build/kq_bench
#   make kq-test         不用模型：隨機區塊的 dequant 逐位元比對、隨機權重的 matvec / MoE 對 FP64
#   make kq-test-model   用 $(MODEL)：真實 tensor 的 dequant 逐位元比對、matvec / MoE 對 FP64、gguf 套件交叉檢查
#   make kq-bench        真實 tensor 形狀的 µs 與 GB/s（stream 與 CUDA Graph）
# GPU 工作都在 flock $(KQ_LOCK) 底下跑（與其他 agent 共用）
KQ_LOCK ?= $(HOME)/salmon-engine-gpu.lock
KQ_OBJ  := $(O)/kq.o $(O)/kq_gemm_i8.o $(O)/kq_cpu.o
KQ_HDRS := src/cuda/kq/kq.h src/cuda/kq/kq_dec.cuh src/cuda/kq/kq_mv.cuh src/cuda/kq/kq_tables.h src/cuda/kq/kq_cpu.h src/cuda/kq/kq_sxmoe.cuh src/cuda/kq/kq_qact.cuh src/cuda/kq/pdl_early.cuh src/cuda/kops/common.cuh

.PHONY: kq kq-test kq-test-model kq-bench kq-test-strata kq-bench-synth
kq: $(BUILD)/kq_test $(BUILD)/kq_bench

$(O)/kq.o: src/cuda/kq/kq.cu $(KQ_HDRS) | $(BUILD)/obj
	$(NVCC) $(NVFLAGS) -Isrc/cuda/kq -c $< -o $@
$(O)/kq_gemm_i8.o: src/cuda/kq/kq_gemm_i8.cu src/cuda/kq/kq.h src/cuda/kq/kq_qact.cuh src/cuda/kq/pdl_early.cuh | $(BUILD)/obj
	$(NVCC) $(NVFLAGS) -Isrc/cuda/kq -c $< -o $@
# CPU 參考解碼不可以合併乘加（才會跟 GPU 逐位元相同）
$(O)/kq_cpu.o: src/cuda/kq/kq_cpu.c $(KQ_HDRS) src/core/ggml_dq.h | $(BUILD)/obj
	$(CC) $(CFLAGS) -ffp-contract=off -Isrc/cuda/kq -c $< -o $@

$(BUILD)/kq_test: tests/kq/kq_test.cu tests/kq/kq_common.h $(KQ_OBJ) $(O)/ggml_dq.o $(KQ_HDRS)
	$(NVCC) $(NVFLAGS) -Isrc/cuda/kq -Xcompiler -fopenmp tests/kq/kq_test.cu $(KQ_OBJ) $(O)/ggml_dq.o -o $@ -lgomp
$(BUILD)/kq_bench: tests/kq/kq_bench.cu tests/kq/kq_common.h $(KQ_OBJ) $(O)/ggml_dq.o $(KQ_HDRS)
	$(NVCC) $(NVFLAGS) -Isrc/cuda/kq -Xcompiler -fopenmp tests/kq/kq_bench.cu $(KQ_OBJ) $(O)/ggml_dq.o -o $@ -lgomp

kq-test: $(BUILD)/kq_test
	flock $(KQ_LOCK) ./$(BUILD)/kq_test

kq-test-model: $(BUILD)/kq_test
	flock $(KQ_LOCK) ./$(BUILD)/kq_test --model $(MODEL)
	python3 tests/kq/gguf_check.py $(MODEL) $(BUILD)/kq_test

kq-bench: $(BUILD)/kq_bench
	flock $(KQ_LOCK) ./$(BUILD)/kq_bench $(MODEL)

# Strata（.strata）：STRATA = Ultra 檔（第 0、4 層），STRATA_MTP = MTP 檔（第 0 層，可省略）；只讀選到的 expert slab
kq-test-strata: $(BUILD)/kq_test
	flock $(KQ_LOCK) ./$(BUILD)/kq_test --no-random --strata $(STRATA) 0,4 $(if $(STRATA_MTP),--strata $(STRATA_MTP) 0)

kq-bench-synth: $(BUILD)/kq_bench
	flock $(KQ_LOCK) ./$(BUILD)/kq_bench --synthetic

# kq_sxmoe（Strata routed expert）的量測：STRATA 檔第 4 層的真實權重，NB 1…72 的 µs、下限與效率（正確性在 kq-test、kq-test-strata）
$(BUILD)/kq_sxmoe_bench: tests/kq/kq_sxmoe_bench.cu tests/kq/kq_common.h $(KQ_OBJ) $(O)/ggml_dq.o $(KQ_HDRS)
	$(NVCC) $(NVFLAGS) -Isrc/cuda/kq tests/kq/kq_sxmoe_bench.cu $(KQ_OBJ) $(O)/ggml_dq.o -o $@
.PHONY: kq-sxmoe-bench
kq-sxmoe-bench: $(BUILD)/kq_sxmoe_bench
	flock $(KQ_LOCK) ./$(BUILD)/kq_sxmoe_bench $(STRATA) 4

# S8_K 的 INT8 tensor core GEMM（kq_gemm、kq_matvec 的 NB > 8）：對照 matvec 的誤差、lm_head 的 logits KL、µs / TFLOPS / GB/s
#   make kq-gemm-test [STRATA=Ultra檔]（有 STRATA 時 lm_head 用真實權重）
$(BUILD)/kq_gemm_test: tests/kq/kq_gemm_test.cu tests/kq/kq_common.h $(KQ_OBJ) $(O)/ggml_dq.o $(O)/strata.o $(O)/st.o $(O)/json.o $(KQ_HDRS)
	$(NVCC) $(NVFLAGS) -Isrc/cuda/kq -Xcompiler -fopenmp tests/kq/kq_gemm_test.cu $(KQ_OBJ) $(O)/ggml_dq.o $(O)/strata.o $(O)/st.o $(O)/json.o -o $@ -lzstd -lgomp

.PHONY: kq-gemm-test kq-q8-test
kq-gemm-test: $(BUILD)/kq_gemm_test
	flock $(KQ_LOCK) ./$(BUILD)/kq_gemm_test $(if $(STRATA),--strata $(STRATA))
# Q8_0（GGUF）dense：每條 kernel 路徑、M = 1…72 對 CPU 整數參考逐位元（GGUF = 模型目錄時另外切真實 tensor 跑）
kq-q8-test: $(BUILD)/kq_gemm_test
	flock $(KQ_LOCK) ./$(BUILD)/kq_gemm_test --q8 $(if $(GGUF),--gguf $(GGUF))
