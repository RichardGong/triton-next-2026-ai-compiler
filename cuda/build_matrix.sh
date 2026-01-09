#!/bin/bash

# Matrix Multiply Tutorial Build Script
# 编译矩阵乘法教程

set -e  # 遇到错误立即退出

echo "=========================================="
echo "Building Matrix Multiply Tutorial"
echo "=========================================="
echo ""

# 显示检测到的 GPU 架构
echo "Detecting GPU architecture..."
make show-arch
echo ""

# 清理之前的构建
echo "Cleaning previous build..."
rm -f matrix_multiply_tutorial

echo ""
echo "Building matrix_multiply_tutorial..."
make matrix_multiply_tutorial

echo ""
echo "=========================================="
echo "Build completed successfully!"
echo "=========================================="
echo ""
echo "Executable: matrix_multiply_tutorial"
echo ""
