CC := aarch64-linux-gnu-gcc

CPPFLAGS := -Iinclude
TEST_CPPFLAGS := $(CPPFLAGS) -Itests/include

CFLAGS := -O3 -march=armv8-a -mtune=cortex-a53 -ffast-math -fopenmp
LDFLAGS :=
LDLIBS := -fopenmp

QEMU := qemu-aarch64-static
QEMU_FLAGS := -L /usr/aarch64-linux-gnu

###############################################################################

SOURCE_DIR := ./src
BUILD_DIR := ./build
TEST_DIR := ./tests

BENCH_BIN := bench.elf
TEST_BIN := test.elf

SRCS_KERNELS := $(wildcard $(SOURCE_DIR)/kernels/*.c)
SRCS_BENCHMARK := $(SOURCE_DIR)/benchmark.c
SRCS_MAIN := $(SOURCE_DIR)/main.c

OBJS_KERNELS := $(patsubst $(SOURCE_DIR)/%.c,$(BUILD_DIR)/%.o,$(SRCS_KERNELS))
OBJS_BENCHMARK := $(BUILD_DIR)/benchmark.o
OBJS_MAIN := $(BUILD_DIR)/main.o

OBJS := $(OBJS_KERNELS) $(OBJS_BENCHMARK) $(OBJS_MAIN)

TEST_SRCS := $(wildcard $(TEST_DIR)/*.c)
TEST_OBJS := $(patsubst $(TEST_DIR)/%.c,$(BUILD_DIR)/tests/%.o,$(TEST_SRCS))

.PHONY: all clean help native-run native-test sim-run sim-test

all: $(BENCH_BIN)

# ---------------- BENCH ----------------

$(BENCH_BIN): $(OBJS)
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@

# ---------------- TEST ----------------

$(TEST_BIN): $(OBJS_KERNELS) $(OBJS_BENCHMARK) $(TEST_OBJS)
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@

# ---------------- COMPILATION ----------------

$(BUILD_DIR)/%.o: $(SOURCE_DIR)/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/tests/%.o: $(TEST_DIR)/%.c
	@mkdir -p $(dir $@)
	$(CC) $(TEST_CPPFLAGS) $(CFLAGS) -c $< -o $@

# ---------------- EXECUTION ----------------

native-run: $(BENCH_BIN)
	./$(BENCH_BIN)

native-test: $(TEST_BIN)
	./$(TEST_BIN)

sim-run: $(BENCH_BIN)
	$(QEMU) $(QEMU_FLAGS) ./$(BENCH_BIN)

sim-test: $(TEST_BIN)
	$(QEMU) $(QEMU_FLAGS) ./$(TEST_BIN)

# ---------------- CLEAN ----------------

clean:
	rm -rf $(BUILD_DIR) $(BENCH_BIN) $(TEST_BIN)


help:
	@echo "Available targets:"
	@echo ""
	@echo "  make / all         Build benchmark binary"
	@echo "  make native-run    Build and run benchmark locally"
	@echo "  make native-test   Build and run tests locally"
	@echo "  make sim-run       Build and run benchmark with QEMU"
	@echo "  make sim-test      Build and run tests with QEMU"
	@echo "  make clean         Remove build artifacts"
	@echo "  make help          Show this help message"	