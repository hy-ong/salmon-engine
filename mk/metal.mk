# Metal 後端（Apple silicon）：server、命令列工具、硬體上限量測、不用模型的 CPU 工具與單元測試
# Homebrew 的 zstd、jpeg-turbo、libomp（與 Linux 的系統套件相同的用法）
CC      := clang
BREW    ?= $(shell brew --prefix)
INC     := -Isrc -Isrc/core -Isrc/plat -Isrc/plat/macos -Isrc/metal
OMP     := -Xpreprocessor -fopenmp -I$(BREW)/opt/libomp/include
CFLAGS  := -std=c23 -O2 -Wall -Wextra $(OMP) $(INC) -I$(BREW)/opt/zstd/include
OBJC    := -O2 -Wall -Wextra -fobjc-arc $(INC)
LDPLAT  := -framework IOKit -framework CoreFoundation
LDLIBS  := -framework Metal -framework Foundation $(LDPLAT)
LDOMP   := -L$(BREW)/opt/libomp/lib -lomp
LDZSTD  := -L$(BREW)/opt/zstd/lib -lzstd
# vision 的 JPEG 解碼：libjpeg-turbo（jpeg8 ABI；標頭在 src/third_party/libjpeg-turbo，理由見 src/third_party/README.md）
LDJPEG  := $(BREW)/opt/jpeg-turbo/lib/libjpeg.8.dylib
O       := $(BUILD)/obj

CORE_O  := $(patsubst src/core/%.c,$(O)/%.o,$(wildcard src/core/*.c))
PLAT_O  := $(O)/plat.o $(O)/plat_posix.o
METAL_O := $(O)/gpu_metal.o $(patsubst src/metal/%.c,$(O)/%.o,$(wildcard src/metal/*.c))
HDRS    := $(wildcard src/core/*.h) $(wildcard src/metal/*.h) $(wildcard src/plat/*.h) $(wildcard src/plat/macos/*.h)

.PHONY: all core clean ceiling test
all: core $(METAL_O) $(addprefix $(BUILD)/,salmon-serve run ceiling ceiling2 dispatch mslc q4test stinspect tokcheck chatcheck chattest diagcheck sysstatcheck eng_slots_unit spec_policy_unit spec_suffix_unit sched_calc_unit ssd_index_unit think_loop_unit pre_test)
core: $(CORE_O) $(PLAT_O)

$(BUILD) $(O):
	mkdir -p $@

$(O)/%.o: src/core/%.c $(HDRS) | $(O)
	$(CC) $(CFLAGS) -c $< -o $@
$(O)/%.o: src/plat/%.c $(HDRS) | $(O)
	$(CC) $(CFLAGS) -c $< -o $@
$(O)/%.o: src/plat/macos/%.c $(HDRS) | $(O)
	$(CC) $(CFLAGS) -c $< -o $@
$(O)/%.o: src/metal/%.c $(HDRS) | $(O)
	$(CC) $(CFLAGS) -c $< -o $@
$(O)/gpu_metal.o: src/metal/gpu_metal.m src/metal/gpu.h src/core/gpu_api.h | $(O)
	$(CC) $(OBJC) -c $< -o $@
$(O)/serve.o: src/core/dashboard.html
$(O)/eng_core.o: $(wildcard src/metal/kernels/q4_*.metal)

# server 與命令列工具
ENGINE  := $(filter-out $(O)/serve.o $(O)/run.o,$(CORE_O)) $(PLAT_O) $(METAL_O)
$(BUILD)/salmon-serve: $(O)/serve.o $(ENGINE)
	$(CC) $^ -o $@ $(LDJPEG) $(LDZSTD) $(LDOMP) $(LDLIBS)
$(BUILD)/run: $(O)/run.o $(ENGINE)
	$(CC) $^ -o $@ $(LDJPEG) $(LDZSTD) $(LDOMP) $(LDLIBS)

# 硬體上限量測與 kernel 編譯檢查
$(BUILD)/ceiling $(BUILD)/ceiling2 $(BUILD)/dispatch: $(BUILD)/%: bench/metal/%.c $(O)/gpu_metal.o $(PLAT_O) $(wildcard src/metal/kernels/ceiling_*.metal) $(HDRS)
	$(CC) $(CFLAGS) $< $(O)/gpu_metal.o $(PLAT_O) -o $@ $(LDLIBS)
ceiling: $(BUILD)/ceiling
	./$(BUILD)/ceiling
$(BUILD)/mslc: tools/mslc.c $(O)/gpu_metal.o $(PLAT_O) $(HDRS)
	$(CC) $(CFLAGS) $< $(O)/gpu_metal.o $(PLAT_O) -o $@ $(LDLIBS)

# q4 kernel 對 FP64 參考的檢查（執行要用 GPU，不在 make test 裡）
Q4_KERNELS := $(addprefix src/metal/kernels/q4_,$(addsuffix .metal,base dense hc gdn ple moe attn mm))
$(BUILD)/q4test: tools/q4test.c $(O)/gpu_metal.o $(PLAT_O) $(Q4_KERNELS) $(HDRS)
	$(CC) $(CFLAGS) $< $(O)/gpu_metal.o $(PLAT_O) -o $@ $(LDLIBS)

# 不用 GPU、不用模型的工具
$(BUILD)/stinspect: tools/stinspect.c $(O)/st.o $(HDRS)
	$(CC) $(CFLAGS) $< $(O)/st.o -o $@
$(BUILD)/tokcheck: tools/tokcheck.c $(O)/tok.o $(O)/json.o $(O)/gguf.o $(PLAT_O) $(HDRS)
	$(CC) $(CFLAGS) $< $(O)/tok.o $(O)/json.o $(O)/gguf.o $(PLAT_O) -o $@ $(LDPLAT)
$(BUILD)/chatcheck: tools/chatcheck.c $(O)/chat.o $(O)/json.o $(HDRS)
	$(CC) $(CFLAGS) $< $(O)/chat.o $(O)/json.o -o $@
$(BUILD)/chattest: tools/chattest.c $(O)/chat.o $(O)/json.o $(O)/tok.o $(HDRS)
	$(CC) $(CFLAGS) $< $(O)/chat.o $(O)/json.o $(O)/tok.o -o $@
$(BUILD)/diagcheck: tools/diagcheck.c $(PLAT_O) $(HDRS)
	$(CC) $(CFLAGS) $< $(PLAT_O) -o $@ $(LDPLAT)
$(BUILD)/sysstatcheck: tools/sysstatcheck.c $(PLAT_O) $(HDRS)
	$(CC) $(CFLAGS) $< $(PLAT_O) -o $@ $(LDPLAT)
$(BUILD)/eng_slots_unit: tests/eng_slots_unit.c $(O)/eng_slots.o $(HDRS)
	$(CC) $(CFLAGS) $< $(O)/eng_slots.o -o $@
$(BUILD)/spec_policy_unit: tests/spec_policy_unit.c $(O)/spec_policy.o $(HDRS)
	$(CC) $(CFLAGS) $< $(O)/spec_policy.o -o $@
$(BUILD)/spec_suffix_unit: tests/spec_suffix_unit.c $(O)/spec_suffix.o $(HDRS)
	$(CC) $(CFLAGS) $< $(O)/spec_suffix.o -o $@
$(BUILD)/sched_calc_unit: tests/sched_calc_unit.c $(O)/sched_calc.o $(HDRS)
	$(CC) $(CFLAGS) $< $(O)/sched_calc.o -o $@
$(BUILD)/ssd_index_unit: tests/ssd_index_unit.c $(O)/ssd_index.o $(HDRS)
	$(CC) $(CFLAGS) $< $(O)/ssd_index.o -o $@
$(BUILD)/think_loop_unit: tests/think_loop_unit.c $(O)/think_loop.o $(O)/eng_slots.o $(O)/sched_calc.o $(HDRS)
	$(CC) $(CFLAGS) $< $(O)/think_loop.o $(O)/eng_slots.o $(O)/sched_calc.o -o $@
# vision 前處理對 HF transformers 的檢查（#include vis_pre.c）
$(BUILD)/pre_test: tests/vis/pre_test.c src/core/vis_pre.c $(PLAT_O) $(HDRS)
	$(CC) $(CFLAGS) $< $(PLAT_O) -o $@ $(LDJPEG) $(LDOMP) $(LDPLAT)

# 不用 GPU、不用模型的測試
test: all
	./$(BUILD)/chattest
	sh tests/chat_golden.sh $(BUILD)/chatcheck
	./$(BUILD)/diagcheck
	./$(BUILD)/sysstatcheck $(BUILD) 500
	./$(BUILD)/eng_slots_unit
	./$(BUILD)/spec_policy_unit
	./$(BUILD)/spec_suffix_unit
	./$(BUILD)/sched_calc_unit
	./$(BUILD)/ssd_index_unit $(BUILD)
	./$(BUILD)/think_loop_unit
	PRE_TEST_NO_TIMING=1 ./$(BUILD)/pre_test tests/vis

clean:
	rm -rf $(BUILD)
