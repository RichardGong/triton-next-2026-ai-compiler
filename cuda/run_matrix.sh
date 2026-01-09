#!/bin/bash

# Matrix Multiply Tutorial Run Script
# 运行矩阵乘法教程

set -e  # 遇到错误立即退出

echo "=========================================="
echo "Running Matrix Multiply Tutorial"
echo "=========================================="
echo ""

# 检查可执行文件是否存在
if [ ! -f "matrix_multiply_tutorial" ]; then
    echo "Error: matrix_multiply_tutorial not found."
    echo "Please run './build_matrix.sh' first."
    exit 1
fi

# 如果提供了参数，直接使用参数运行
if [ $# -gt 0 ]; then
    ./matrix_multiply_tutorial "$@"
    echo ""
    echo "=========================================="
    echo "Matrix Multiply Tutorial completed!"
    echo "=========================================="
    echo ""
    echo "Results saved to: matrix_multiply_results.log"
    echo ""
else
    # 没有参数时，使用不同的矩阵大小运行多次
    echo "No arguments provided. Running with multiple matrix sizes..."
    echo ""
    
    # 定义不同的矩阵大小 (M, N, K)
    sizes=("256 256 256" "512 512 512" "1024 1024 1024")
    size_names=("256x256" "512x512" "1024x1024")
    
    for i in "${!sizes[@]}"; do
        size_params=${sizes[$i]}
        name=${size_names[$i]}
        log_file="matrix_multiply_results_${name}.log"
        
        echo "----------------------------------------"
        echo "Running with ${name} matrices"
        echo "----------------------------------------"
        echo ""
        
        ./matrix_multiply_tutorial $size_params $log_file
        
        echo ""
        echo "Results saved to: $log_file"
        echo ""
    done
    
    echo "=========================================="
    echo "All Matrix Multiply Tutorial runs completed!"
    echo "=========================================="
    echo ""
    echo "Results saved to:"
    for i in "${!size_names[@]}"; do
        echo "  - matrix_multiply_results_${size_names[$i]}.log"
    done
    echo ""
fi
