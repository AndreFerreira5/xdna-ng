CC := gcc
CFLAGS := -std=c11 -D_GNU_SOURCE -O2 -Wall -Wextra -Iinclude

all: build/info build/bench_handoff

build/info: src/xdna_ng.c src/main.c include/xdna_ng.h
	mkdir -p build
	$(CC) $(CFLAGS) src/xdna_ng.c src/main.c -o $@

build/bench_handoff: src/xdna_ng.c tests/bench_handoff.c include/xdna_ng.h
	mkdir -p build
	$(CC) $(CFLAGS) src/xdna_ng.c tests/bench_handoff.c -o $@ -lvulkan

test-bench-handoff: build/bench_handoff
	./build/bench_handoff

build/test_xdna: src/xdna_ng.c tests/test_xdna.c include/xdna_ng.h
	mkdir -p build
	$(CC) $(CFLAGS) src/xdna_ng.c tests/test_xdna.c -o $@

test: build/test_xdna
	./build/test_xdna

build/test_run_kernel: src/xdna_ng.c tests/test_run_kernel.c include/xdna_ng.h
	mkdir -p build
	$(CC) $(CFLAGS) src/xdna_ng.c tests/test_run_kernel.c -o $@

test-kernel: build/test_run_kernel
	./build/test_run_kernel

build/bench_kernel: src/xdna_ng.c tests/bench_kernel.c include/xdna_ng.h
	mkdir -p build
	$(CC) $(CFLAGS) src/xdna_ng.c tests/bench_kernel.c -o $@

bench-kernel: build/bench_kernel
	./build/bench_kernel

build/test_dmabuf_kernel: src/xdna_ng.c tests/test_dmabuf_kernel.c include/xdna_ng.h
	mkdir -p build
	$(CC) $(CFLAGS) src/xdna_ng.c tests/test_dmabuf_kernel.c -o $@ -lvulkan

test-dmabuf-kernel: build/test_dmabuf_kernel
	./build/test_dmabuf_kernel

build/test_conv1x1: src/xdna_ng.c tests/test_conv1x1.c include/xdna_ng.h
	mkdir -p build
	$(CC) $(CFLAGS) src/xdna_ng.c tests/test_conv1x1.c -o $@

test-conv1x1: build/test_conv1x1
	./build/test_conv1x1

test-conv1x1-8col: build/test_conv1x1
	./build/test_conv1x1 build/kernels/conv1x1_8col.pdi build/kernels/conv1x1_8col_insts.bin 8 8192

test-conv1x1-pipe4: build/test_conv1x1
	./build/test_conv1x1 build/kernels/conv1x1_pipe4.pdi build/kernels/conv1x1_pipe4_insts.bin 8 8192 4

build/test_conv3x3: src/xdna_ng.c tests/test_conv3x3.c include/xdna_ng.h
	mkdir -p build
	$(CC) $(CFLAGS) src/xdna_ng.c tests/test_conv3x3.c -o $@

test-conv3x3-8col: build/test_conv3x3
	./build/test_conv3x3

build/bench_gate: src/xdna_ng.c tests/bench_gate.c include/xdna_ng.h
	mkdir -p build
	$(CC) $(CFLAGS) src/xdna_ng.c tests/bench_gate.c -o $@ -lvulkan

bench-gate: build/bench_gate
	./build/bench_gate

clean:
	rm -rf build

.PHONY: all test test-kernel test-bench-handoff bench-kernel test-dmabuf-kernel test-conv1x1 test-conv1x1-8col test-conv1x1-pipe4 test-conv3x3-8col bench-gate clean
