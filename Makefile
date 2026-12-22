CC      := clang
CFLAGS  := -std=c23 -O2 -Wall -Wextra -Isrc
OBJC    := -O2 -Wall -Wextra -fobjc-arc -Isrc
LDLIBS  := -framework Metal -framework Foundation -framework IOKit

BUILD := build

.PHONY: all clean ceiling
all: $(BUILD)/ceiling $(BUILD)/ceiling2 $(BUILD)/dispatch $(BUILD)/mslc $(BUILD)/stinspect $(BUILD)/tokcheck $(BUILD)/chatcheck $(BUILD)/chattest $(BUILD)/diagcheck $(BUILD)/sysstatcheck

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/gpu_metal.o: src/gpu_metal.m src/gpu.h | $(BUILD)
	$(CC) $(OBJC) -c $< -o $@

$(BUILD)/ceiling: bench/ceiling.c $(BUILD)/gpu_metal.o $(wildcard kernels/ceiling_*.metal) src/gpu.h | $(BUILD)
	$(CC) $(CFLAGS) bench/ceiling.c $(BUILD)/gpu_metal.o -o $@ $(LDLIBS)

ceiling: $(BUILD)/ceiling
	./$(BUILD)/ceiling

clean:
	rm -rf $(BUILD)

$(BUILD)/mslc: tools/mslc.c $(BUILD)/gpu_metal.o src/gpu.h | $(BUILD)
	$(CC) $(CFLAGS) tools/mslc.c $(BUILD)/gpu_metal.o -o $@ $(LDLIBS)

$(BUILD)/stinspect: tools/stinspect.c src/st.c src/st.h | $(BUILD)
	$(CC) $(CFLAGS) tools/stinspect.c src/st.c -o $@

$(BUILD)/ceiling2: bench/ceiling2.c $(BUILD)/gpu_metal.o kernels/ceiling_mm2.metal kernels/ceiling_mem.metal src/gpu.h | $(BUILD)
	$(CC) $(CFLAGS) bench/ceiling2.c $(BUILD)/gpu_metal.o -o $@ $(LDLIBS)

$(BUILD)/tokcheck: tools/tokcheck.c src/tok.c src/tok.h src/unicode_tab.h $(BUILD)/gpu_metal.o | $(BUILD)
	$(CC) $(CFLAGS) tools/tokcheck.c src/tok.c $(BUILD)/gpu_metal.o -o $@ $(LDLIBS)

$(BUILD)/chatcheck: tools/chatcheck.c src/chat.c src/chat.h src/json.c src/json.h | $(BUILD)
	$(CC) $(CFLAGS) tools/chatcheck.c src/chat.c src/json.c -o $@

# chat.c 的單元測試（不用 GPU；給 GGUF 路徑時另外測 tokenizer，只讀 metadata）
$(BUILD)/chattest: tools/chattest.c src/chat.c src/chat.h src/json.c src/json.h src/tok.c src/tok.h src/unicode_tab.h | $(BUILD)
	$(CC) $(CFLAGS) tools/chattest.c src/chat.c src/json.c src/tok.c -o $@

# tools/diag.h 的測試（送 signal 給子程序，看遺言與結束狀態；不用 GPU / 模型）
$(BUILD)/diagcheck: tools/diagcheck.c tools/diag.h | $(BUILD)
	$(CC) $(CFLAGS) tools/diagcheck.c -o $@

# tools/sysstat.h 的測試（/status 的 cpu / gpu / ram / disk；印兩次並連續呼叫看有沒有漏；不用 GPU / 模型）
$(BUILD)/sysstatcheck: tools/sysstatcheck.c tools/sysstat.h | $(BUILD)
	$(CC) $(CFLAGS) tools/sysstatcheck.c -o $@ -framework IOKit -framework CoreFoundation

$(BUILD)/dispatch: bench/dispatch.c $(BUILD)/gpu_metal.o src/gpu.h | $(BUILD)
	$(CC) $(CFLAGS) bench/dispatch.c $(BUILD)/gpu_metal.o -o $@ $(LDLIBS)
