CC := gcc
CFLAGS := -std=c11 -D_GNU_SOURCE -O2 -Wall -Wextra -Iinclude

all: build/info build/bench_handoff

build/info: src/xdna_ng.c src/main.c include/xdna_ng.h
	mkdir -p build
	$(CC) $(CFLAGS) src/xdna_ng.c src/main.c -o $@

build/bench_handoff: src/xdna_ng.c src/bench_handoff.c include/xdna_ng.h
	mkdir -p build
	$(CC) $(CFLAGS) src/xdna_ng.c src/bench_handoff.c -o $@ -lvulkan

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

clean:
	rm -rf build

.PHONY: all test test-kernel clean
