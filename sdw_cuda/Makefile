# Build the CUDA C reference kernels for SecureDigitalWallet.
#
#   make           compile sdw_cuda/build/preprocess_test
#   make test      compile, then run the GPU-vs-CPU self-test
#   make ptx       emit PTX so the generated device code can be inspected
#   make clean
#
# Requires nvcc (CUDA toolkit) and an NVIDIA GPU at run time. The Flask app
# does NOT need this build: it runs the same kernels through numba.cuda.
# Override the target architecture for your card, e.g. ARCH=sm_86.

NVCC    ?= nvcc
ARCH    ?= sm_60
NVFLAGS ?= -O3 -arch=$(ARCH) -lineinfo -Xcompiler -Wall
BUILD   := build
TARGET  := $(BUILD)/preprocess_test

.PHONY: all test ptx clean

all: $(TARGET)

$(TARGET): preprocess_kernel.cu | $(BUILD)
	$(NVCC) $(NVFLAGS) -o $@ $<

$(BUILD):
	mkdir -p $(BUILD)

test: $(TARGET)
	./$(TARGET)

ptx: preprocess_kernel.cu | $(BUILD)
	$(NVCC) -ptx -arch=$(ARCH) -o $(BUILD)/preprocess_kernel.ptx $<
	@echo "PTX written to $(BUILD)/preprocess_kernel.ptx"

clean:
	rm -rf $(BUILD)
