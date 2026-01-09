# Makefile for GPU Info Tools

# Compiler
NVCC = nvcc

# Compiler flags
# RTX 5060: Compute Capability 12.0 (sm_100 - Blackwell)
# Driver 591.74+ supports CUDA 13.1 and sm_100
NVCC_FLAGS = -O3 -std=c++11 -arch=sm_100
# For older GPUs, change to: -arch=sm_75 (Turing), sm_80 (Ampere), sm_89 (Ada)

# Target executable
TARGET_CUDA = gpu_info_cuda

# Source file
SRC_CUDA = gpu_info_cuda.cu

# Default target
all: $(TARGET_CUDA)

# Build target
$(TARGET_CUDA): $(SRC_CUDA)
	$(NVCC) $(NVCC_FLAGS) -o $(TARGET_CUDA) $(SRC_CUDA)

# Clean target
clean:
	rm -f $(TARGET_CUDA)

# Run target
run: $(TARGET_CUDA)
	./$(TARGET_CUDA)

# Run with device index
run-device: $(TARGET_CUDA)
	@if [ -z "$(DEVICE)" ]; then \
		./$(TARGET_CUDA); \
	else \
		./$(TARGET_CUDA) $(DEVICE); \
	fi

# Help target
help:
	@echo "Available targets:"
	@echo "  make              - Build gpu_info_cuda"
	@echo "  make run          - Run gpu_info_cuda (device 0)"
	@echo "  make run-device DEVICE=1 - Run gpu_info_cuda (device 1)"
	@echo "  make clean        - Remove built files"
	@echo "  make help         - Show this help message"

.PHONY: all clean run run-device help
