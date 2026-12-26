# kpf：prefill（多 token）用的 kernel（src/cuda/kpf/）與測試（tests/kpf/）。由 Makefile 引入。
#   src/cuda/kpf/*.cu       → build/libkpf.a
#   tests/kpf/<x>.cu   → build/kpf_<x>（連 libkpf.a 與 libkops.a）
#   tests/kpf/*.py     numpy 參考；KPF_PY 要有 numpy 與 gguf（Spark 上是 ~/salmon-engine-pf/venv/bin/python）
KPF_NVX ?=
KPF_CU  := $(wildcard src/cuda/kpf/*.cu)
KPF_HDR := $(wildcard src/cuda/kpf/*.h) $(wildcard src/cuda/kpf/*.cuh) src/cuda/kops/kops.h $(wildcard src/cuda/kops/*.cuh) # pfms.cu 用 kops 的查表與 prep 本體
KPF_OBJ := $(patsubst src/cuda/kpf/%.cu,$(BUILD)/obj/kpf/%.o,$(KPF_CU))
KPF_LIB := $(BUILD)/libkpf.a
KPF_TST := $(patsubst tests/kpf/%.cu,$(BUILD)/kpf_%,$(wildcard tests/kpf/*.cu))

$(BUILD)/obj/kpf:
	mkdir -p $@
$(BUILD)/obj/kpf/%.o: src/cuda/kpf/%.cu $(KPF_HDR) | $(BUILD)/obj/kpf
	$(NVCC) $(NVFLAGS) $(KPF_NVX) -Isrc/cuda/kpf -c $< -o $@
$(KPF_LIB): $(KPF_OBJ)
	rm -f $@ && ar rcs $@ $^
$(BUILD)/kpf_%: tests/kpf/%.cu $(KPF_LIB) $(KOPS_LIB) $(KPF_HDR) $(wildcard tests/kpf/*.cuh)
	$(NVCC) $(NVFLAGS) $(KPF_NVX) -Isrc/cuda/kpf -Isrc/cuda/kops -Itests/kpf $< $(KPF_LIB) $(KOPS_LIB) -o $@ -lpthread

.PHONY: kpf
kpf: $(KPF_LIB) $(KPF_TST)
KPF_PY   ?= python3

# kpf_q8_test（GGUF 原生路徑的單元測試與量測）：CPU 參考用 OpenMP，host 不併 FMA（與 GPU 的式子逐位元）
$(BUILD)/kpf_q8_test: tests/kpf/q8_test.cu $(KPF_LIB) $(KOPS_LIB) $(KPF_HDR)
	$(NVCC) $(NVFLAGS) $(KPF_NVX) -Xcompiler -fopenmp,-ffp-contract=off -Isrc/cuda/kpf -Isrc/cuda/kops -Itests/kpf $< $(KPF_LIB) $(KOPS_LIB) -o $@ -lpthread -lgomp
