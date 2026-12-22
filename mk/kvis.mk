# kvis：vision encoder 的 kernel（src/cuda/kvis/）與測試工具（tests/kvis/）。由 Makefile 引入。
KVIS_CU  := $(wildcard src/cuda/kvis/*.cu)
KVIS_HDR := $(wildcard src/cuda/kvis/*.h) $(wildcard src/cuda/kvis/*.cuh)
KVIS_OBJ := $(patsubst src/cuda/kvis/%.cu,$(BUILD)/obj/kvis/%.o,$(KVIS_CU))
KVIS_LIB := $(BUILD)/libkvis.a

$(BUILD)/obj/kvis:
	mkdir -p $@
$(BUILD)/obj/kvis/%.o: src/cuda/kvis/%.cu $(KVIS_HDR) | $(BUILD)/obj/kvis
	$(NVCC) $(NVFLAGS) -c $< -o $@
$(KVIS_LIB): $(KVIS_OBJ)
	ar rcs $@ $^

# 測試工具：kvis_run（單一 kernel / 整條 encoder；權重映像的版面用 vis_load 的）
$(BUILD)/obj/kvis/kvis_run.o: tests/kvis/kvis_run.cu $(KVIS_HDR) src/core/vis_load.h | $(BUILD)/obj/kvis
	$(NVCC) $(NVFLAGS) -c $< -o $@
$(BUILD)/kvis_run: $(BUILD)/obj/kvis/kvis_run.o $(KVIS_LIB) $(MODELO) $(O)/json.o $(O)/wload.o $(CORE) $(O)/gpu_cuda.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDLIBS)

.PHONY: kvis
kvis: $(KVIS_LIB) $(BUILD)/kvis_run
