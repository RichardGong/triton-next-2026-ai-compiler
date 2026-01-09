#!/bin/bash

# Vector Add Tutorial Run Script
# 运行向量加法教程

set -e  # 遇到错误立即退出

echo "=========================================="
echo "Running Vector Add Tutorial"
echo "=========================================="
echo ""

# 检查可执行文件是否存在
if [ ! -f "vector_add_tutorial" ]; then
    echo "Error: vector_add_tutorial not found."
    echo "Please run './build_vector.sh' first."
    exit 1
fi

# 如果提供了参数，直接使用参数运行
if [ $# -gt 0 ]; then
    ./vector_add_tutorial "$@"
    echo ""
    echo "=========================================="
    echo "Vector Add Tutorial completed!"
    echo "=========================================="
    echo ""
    echo "Results saved to: vector_add_results.log"
    echo ""
else
    # 没有参数时，使用不同的数据量运行多次
    echo "No arguments provided. Running with multiple data sizes..."
    echo ""
    
    # 定义不同的数据量（元素数量）
    sizes=(1048576 10485760 104857600)  # 1M, 10M, 100M
    size_names=("1M" "10M" "100M")
    
    for i in "${!sizes[@]}"; do
        size=${sizes[$i]}
        name=${size_names[$i]}
        log_file="vector_add_results_${name}.log"
        
        echo "----------------------------------------"
        echo "Running with ${name} elements (${size})"
        echo "----------------------------------------"
        echo ""
        
        ./vector_add_tutorial $size $log_file
        
        echo ""
        echo "Results saved to: $log_file"
        echo ""
    done
    
    echo "=========================================="
    echo "All Vector Add Tutorial runs completed!"
    echo "=========================================="
    echo ""
    echo "Results saved to:"
    for i in "${!size_names[@]}"; do
        echo "  - vector_add_results_${size_names[$i]}.log"
    done
    echo ""
fi
