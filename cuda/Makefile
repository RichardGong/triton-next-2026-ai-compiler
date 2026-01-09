# Makefile for CUDA Tutorials

# Compiler
NVCC = nvcc

# Compiler flags
# RTX 5060: Compute Capability 12.0 (sm_100 - Blackwell)
# Driver 591.74+ supports CUDA 13.1 and sm_100
NVCC_FLAGS = -O3 -std=c++11 -arch=sm_100
# For older GPUs, change to: -arch=sm_75 (Turing), sm_80 (Ampere), sm_89 (Ada)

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

$(TARGET_MATRIX): $(SRC_MATRIX)
	$(NVCC) $(NVCC_FLAGS) -o $(TARGET_MATRIX) $(SRC_MATRIX)

# Clean target
clean:
	rm -f $(TARGET_VECTOR) $(TARGET_MATRIX)
	rm -f *.log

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

# Help target
help:
	@echo "Available targets:"
	@echo "  make                - Build all tutorials"
	@echo "  make run-vector     - Run vector add tutorial (1M elements)"
	@echo "  make run-matrix     - Run matrix multiply tutorial (512x512)"
	@echo "  make run-vector-large - Run vector add with large size (10M elements)"
	@echo "  make run-matrix-large - Run matrix multiply with large size (1024x1024)"
	@echo "  make clean          - Remove built files and logs"
	@echo "  make help           - Show this help message"

.PHONY: all clean run-vector run-matrix run-vector-large run-matrix-large help
