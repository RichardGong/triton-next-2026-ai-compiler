#!/bin/bash

# Vector Add Tutorial Build Script
# 编译向量加法教程

set -e  # 遇到错误立即退出

echo "=========================================="
echo "Building Vector Add Tutorial"
echo "=========================================="
echo ""

# 显示检测到的 GPU 架构
echo "Detecting GPU architecture..."
make show-arch
echo ""

# 清理之前的构建
echo "Cleaning previous build..."
rm -f vector_add_tutorial

echo ""
echo "Building vector_add_tutorial..."
make vector_add_tutorial

echo ""
echo "=========================================="
echo "Build completed successfully!"
echo "=========================================="
echo ""
echo "Executable: vector_add_tutorial"
echo ""
