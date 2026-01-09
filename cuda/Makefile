# Makefile for CUDA Tutorials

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
# 要支持多个架构，使用: -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80
NVCC_FLAGS = -O3 -std=c++11 -arch=$(GPU_ARCH)

# Target executables
TARGET_VECTOR = vector_add_tutorial
TARGET_MATRIX = matrix_multiply_tutorial

# Source files
SRC_VECTOR = vector_add_tutorial.cu
SRC_MATRIX = matrix_multiply_tutorial.cu

# Default target
all: $(TARGET_VECTOR) $(TARGET_MATRIX)

# Build targets
$(TARGET_VECTOR): $(SRC_VECTOR)
	$(NVCC) $(NVCC_FLAGS) -o $(TARGET_VECTOR) $(SRC_VECTOR)
	@echo "✅ 编译完成: $(TARGET_VECTOR)"
	@echo "   使用架构: $(GPU_ARCH)"

$(TARGET_MATRIX): $(SRC_MATRIX)
	$(NVCC) $(NVCC_FLAGS) -o $(TARGET_MATRIX) $(SRC_MATRIX)
	@echo "✅ 编译完成: $(TARGET_MATRIX)"
	@echo "   使用架构: $(GPU_ARCH)"

# Build with PTX generation
$(TARGET_VECTOR).ptx: $(SRC_VECTOR)
	@echo "编译并生成 PTX: $(TARGET_VECTOR)"
	$(NVCC) $(NVCC_FLAGS) -ptx -o $(TARGET_VECTOR).ptx $(SRC_VECTOR)
	@echo "✅ PTX 文件已生成: $(TARGET_VECTOR).ptx"

$(TARGET_MATRIX).ptx: $(SRC_MATRIX)
	@echo "编译并生成 PTX: $(TARGET_MATRIX)"
	$(NVCC) $(NVCC_FLAGS) -ptx -o $(TARGET_MATRIX).ptx $(SRC_MATRIX)
	@echo "✅ PTX 文件已生成: $(TARGET_MATRIX).ptx"

# Build with cubin generation (for SASS extraction)
$(TARGET_VECTOR).cubin: $(SRC_VECTOR)
	@echo "编译并生成 cubin: $(TARGET_VECTOR)"
	$(NVCC) $(NVCC_FLAGS) -cubin -o $(TARGET_VECTOR).cubin $(SRC_VECTOR)
	@echo "✅ Cubin 文件已生成: $(TARGET_VECTOR).cubin"

$(TARGET_MATRIX).cubin: $(SRC_MATRIX)
	@echo "编译并生成 cubin: $(TARGET_MATRIX)"
	$(NVCC) $(NVCC_FLAGS) -cubin -o $(TARGET_MATRIX).cubin $(SRC_MATRIX)
	@echo "✅ Cubin 文件已生成: $(TARGET_MATRIX).cubin"

# Build with both executable and PTX
build-with-ptx: $(TARGET_VECTOR) $(TARGET_MATRIX) $(TARGET_VECTOR).ptx $(TARGET_MATRIX).ptx
	@echo ""
	@echo "✅ 已生成可执行文件和 PTX 文件"

# Build with both executable and cubin
build-with-cubin: $(TARGET_VECTOR) $(TARGET_MATRIX) $(TARGET_VECTOR).cubin $(TARGET_MATRIX).cubin
	@echo ""
	@echo "✅ 已生成可执行文件和 cubin 文件"

# Extract assembly from executables
extract-asm: $(TARGET_VECTOR) $(TARGET_MATRIX)
	@./extract_assembly.sh $(TARGET_VECTOR)
	@./extract_assembly.sh $(TARGET_MATRIX)

extract-asm-vector: $(TARGET_VECTOR)
	@./extract_assembly.sh $(TARGET_VECTOR)

extract-asm-matrix: $(TARGET_MATRIX)
	@./extract_assembly.sh $(TARGET_MATRIX)

# Clean target
clean:
	rm -f $(TARGET_VECTOR) $(TARGET_MATRIX)
	rm -f *.log
	rm -f *.ptx *.cubin
	rm -rf assembly_*

# Run targets
run-vector: $(TARGET_VECTOR)
	./$(TARGET_VECTOR)

run-matrix: $(TARGET_MATRIX)
	./$(TARGET_MATRIX)

# Run with custom size
run-vector-large: $(TARGET_VECTOR)
	./$(TARGET_VECTOR) 10485760

run-matrix-large: $(TARGET_MATRIX)
	./$(TARGET_MATRIX) 1024 1024 1024

# Show detected GPU architecture
show-arch:
	@echo "Detected GPU architecture: $(GPU_ARCH)"
	@echo "This will be used for compilation with -arch=$(GPU_ARCH)"

# Help target
help:
	@echo "Available targets:"
	@echo "  make                    - Build all tutorials"
	@echo "  make show-arch          - Show detected GPU architecture"
	@echo "  make build-with-ptx    - Build executables and generate PTX files"
	@echo "  make build-with-cubin  - Build executables and generate cubin files"
	@echo "  make extract-asm       - Extract PTX and SASS from all executables"
	@echo "  make extract-asm-vector - Extract PTX and SASS from vector_add_tutorial"
	@echo "  make extract-asm-matrix - Extract PTX and SASS from matrix_multiply_tutorial"
	@echo "  make run-vector         - Run vector add tutorial (1M elements)"
	@echo "  make run-matrix         - Run matrix multiply tutorial (512x512)"
	@echo "  make run-vector-large   - Run vector add with large size (10M elements)"
	@echo "  make run-matrix-large   - Run matrix multiply with large size (1024x1024)"
	@echo "  make clean              - Remove built files, logs, and assembly files"
	@echo "  make help               - Show this help message"
	@echo ""
	@echo "Assembly extraction:"
	@echo "  - PTX (virtual assembly): Generated with -ptx flag"
	@echo "  - SASS (real assembly): Extracted using cuobjdump from executable or cubin"
	@echo "  - Use './extract_assembly.sh [executable]' to extract from any executable"
	@echo ""
	@echo "Note: GPU architecture is automatically detected. Current: $(GPU_ARCH)"

.PHONY: all clean run-vector run-matrix run-vector-large run-matrix-large help show-arch
.PHONY: build-with-ptx build-with-cubin extract-asm extract-asm-vector extract-asm-matrix
