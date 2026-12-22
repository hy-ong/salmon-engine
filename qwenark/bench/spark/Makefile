# Build the GB10 characterization suite with one CUDA toolkit.
#   make TK=13.0      -> build/13.0/*
#   make TK=13.5      -> build/13.5/*
TK    ?= 13.0
CUDA  := /usr/local/cuda-$(TK)
NVCC  := $(CUDA)/bin/nvcc
ARCH  ?= sm_121f
OUT   := build/$(TK)
FLAGS := -O3 -std=c++17 -lineinfo -Xlinker -rpath=$(CUDA)/lib64
DEPS  := common.cuh alloc.cuh

BINS := info membw launch pingpong matvec reduce sustained mmapio cublaslt \
        compute_sm121 compute_sm121a compute_sm121f matvec_sm121a

all: $(addprefix $(OUT)/,$(BINS)) build/cpubw

$(OUT)/%: %.cu $(DEPS) | $(OUT)
	$(NVCC) $(FLAGS) -arch=$(ARCH) -o $@ $<

$(OUT)/cublaslt: cublaslt.cu $(DEPS) | $(OUT)
	$(NVCC) $(FLAGS) -arch=$(ARCH) -o $@ $< -lcublasLt

$(OUT)/compute_sm121: compute.cu $(DEPS) | $(OUT)
	$(NVCC) $(FLAGS) -arch=sm_121 -o $@ $<
$(OUT)/compute_sm121a: compute.cu $(DEPS) | $(OUT)
	$(NVCC) $(FLAGS) -arch=sm_121a -o $@ $<
$(OUT)/compute_sm121f: compute.cu $(DEPS) | $(OUT)
	$(NVCC) $(FLAGS) -arch=sm_121f -o $@ $<
$(OUT)/matvec_sm121a: matvec.cu $(DEPS) | $(OUT)
	$(NVCC) $(FLAGS) -arch=sm_121a -o $@ $<

build/cpubw: cpubw.c
	@mkdir -p build
	gcc -O3 -ffast-math -mcpu=native -fopenmp -o $@ $<

$(OUT):
	mkdir -p $@

clean:
	rm -rf build

.PHONY: all clean
