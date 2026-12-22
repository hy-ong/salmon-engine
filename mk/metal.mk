# Metal 後端（Apple silicon）。Qwen4 引擎還沒寫：目前只有 Metal 後端、硬體上限量測、與不用模型的 CPU 工具
CC      := clang
INC     := -Isrc -Isrc/core -Isrc/plat/macos -Isrc/metal
CFLAGS  := -std=c23 -O2 -Wall -Wextra $(INC)
OBJC    := -O2 -Wall -Wextra -fobjc-arc $(INC)
LDLIBS  := -framework Metal -framework Foundation -framework IOKit
O       := $(BUILD)/obj

# 後端無關層裡 macOS 已經編得過的部分（還缺：model、model_gguf 等 vis_load.h 與 posix_fadvise；strata 等 zstd；vis_pre 等 sys/auxv.h 與 libjpeg；serve、run 等引擎）
CORE_O  := $(addprefix $(O)/,chat.o engine_cpu.o ggml_dq.o gguf.o json.o spec_policy.o spec_suffix.o st.o tok.o)
HDRS    := $(wildcard src/core/*.h) $(wildcard src/metal/*.h) $(wildcard src/plat/macos/*.h)

.PHONY: all core clean ceiling
all: core $(addprefix $(BUILD)/,ceiling ceiling2 dispatch mslc stinspect tokcheck chatcheck chattest diagcheck sysstatcheck)
core: $(CORE_O)

$(BUILD) $(O):
	mkdir -p $@

$(O)/%.o: src/core/%.c $(HDRS) | $(O)
	$(CC) $(CFLAGS) -c $< -o $@
$(O)/gpu_metal.o: src/metal/gpu_metal.m src/metal/gpu.h | $(O)
	$(CC) $(OBJC) -c $< -o $@

# 硬體上限量測與 kernel 編譯檢查
$(BUILD)/ceiling $(BUILD)/ceiling2 $(BUILD)/dispatch: $(BUILD)/%: bench/metal/%.c $(O)/gpu_metal.o $(wildcard src/metal/kernels/ceiling_*.metal) $(HDRS)
	$(CC) $(CFLAGS) $< $(O)/gpu_metal.o -o $@ $(LDLIBS)
ceiling: $(BUILD)/ceiling
	./$(BUILD)/ceiling
$(BUILD)/mslc: tools/mslc.c $(O)/gpu_metal.o $(HDRS)
	$(CC) $(CFLAGS) $< $(O)/gpu_metal.o -o $@ $(LDLIBS)

# 不用 GPU、不用模型的工具
$(BUILD)/stinspect: tools/stinspect.c $(O)/st.o $(HDRS)
	$(CC) $(CFLAGS) $< $(O)/st.o -o $@
$(BUILD)/tokcheck: tools/tokcheck.c $(O)/tok.o $(O)/json.o $(O)/gguf.o $(O)/gpu_metal.o $(HDRS)
	$(CC) $(CFLAGS) $< $(O)/tok.o $(O)/json.o $(O)/gguf.o $(O)/gpu_metal.o -o $@ $(LDLIBS)
$(BUILD)/chatcheck: tools/chatcheck.c $(O)/chat.o $(O)/json.o $(HDRS)
	$(CC) $(CFLAGS) $< $(O)/chat.o $(O)/json.o -o $@
$(BUILD)/chattest: tools/chattest.c $(O)/chat.o $(O)/json.o $(O)/tok.o $(HDRS)
	$(CC) $(CFLAGS) $< $(O)/chat.o $(O)/json.o $(O)/tok.o -o $@
$(BUILD)/diagcheck: tools/diagcheck.c $(HDRS)
	$(CC) $(CFLAGS) $< -o $@
$(BUILD)/sysstatcheck: tools/sysstatcheck.c $(HDRS)
	$(CC) $(CFLAGS) $< -o $@ -framework IOKit -framework CoreFoundation

clean:
	rm -rf $(BUILD)
