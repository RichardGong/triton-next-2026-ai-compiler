# Makefile for GPU Info Tools

# Compiler
NVCC = nvcc

# 自动检测 GPU 架构
# 使用 detect_gpu_arch.sh 脚本自动检测当前 GPU 的计算能力
# 如果检测失败，会使用默认值 sm_75 (Turing)
GPU_ARCH := $(shell ./detect_gpu_arch.sh 2>/dev/null || echo "sm_75")

# Compiler flags
# 自动检测的 GPU 架构: $(GPU_ARCH)
# 支持的架构:
#   sm_60: Pascal (6.0)
#   sm_61: Pascal (6.1)
#   sm_70: Volta (7.0)
#   sm_75: Turing (7.5) - Quadro T1000, RTX 20系列
#   sm_80: Ampere (8.0) - RTX 30系列, A100
#   sm_86: Ampere (8.6) - RTX 30系列笔记本
#   sm_89: Ada Lovelace (8.9) - RTX 40系列
#   sm_90: Ada Lovelace (9.0)
#   sm_100: Hopper/Blackwell (10.0+) - RTX 50系列, 需要 CUDA 13.1+
NVCC_FLAGS = -O3 -std=c++11 -arch=$(GPU_ARCH)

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

# Show detected GPU architecture
show-arch:
	@echo "Detected GPU architecture: $(GPU_ARCH)"
	@echo "This will be used for compilation with -arch=$(GPU_ARCH)"

# Help target
help:
	@echo "Available targets:"
	@echo "  make              - Build gpu_info_cuda"
	@echo "  make show-arch    - Show detected GPU architecture"
	@echo "  make run          - Run gpu_info_cuda (device 0)"
	@echo "  make run-device DEVICE=1 - Run gpu_info_cuda (device 1)"
	@echo "  make clean        - Remove built files"
	@echo "  make help         - Show this help message"
	@echo ""
	@echo "Note: GPU architecture is automatically detected. Current: $(GPU_ARCH)"

.PHONY: all clean run run-device help show-arch
