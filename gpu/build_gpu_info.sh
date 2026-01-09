#!/bin/bash
# GPU 信息工具编译脚本
# 
# 编译 gpu_info_cuda.cu 为可执行文件

set -e

echo "=========================================="
echo "编译 GPU 信息工具 (CUDA 版本)"
echo "=========================================="

# 显示检测到的 GPU 架构
if [ -f "./detect_gpu_arch.sh" ]; then
    echo "检测 GPU 架构..."
    GPU_ARCH=$(./detect_gpu_arch.sh 2>/dev/null || echo "sm_75")
    echo "检测到的架构: $GPU_ARCH"
    echo ""
else
    GPU_ARCH="sm_75"
    echo "警告: 未找到 detect_gpu_arch.sh，使用默认架构: $GPU_ARCH"
    echo ""
fi

# 检查 nvcc 是否可用
if ! command -v nvcc &> /dev/null; then
    echo "错误: 未找到 nvcc 编译器"
    echo "请确保已安装 CUDA Toolkit 并添加到 PATH"
    exit 1
fi

# 检查源文件是否存在
if [ ! -f "gpu_info_cuda.cu" ]; then
    echo "错误: 未找到源文件 gpu_info_cuda.cu"
    exit 1
fi

# 清理旧的可执行文件
if [ -f "gpu_info_cuda" ]; then
    echo "清理旧的可执行文件..."
    rm -f gpu_info_cuda
fi

# 编译
echo "正在编译 gpu_info_cuda.cu..."
echo "使用架构: $GPU_ARCH"
nvcc -O3 -std=c++11 -arch=$GPU_ARCH -o gpu_info_cuda gpu_info_cuda.cu

# 检查编译是否成功
if [ -f "gpu_info_cuda" ]; then
    echo ""
    echo "=========================================="
    echo "✅ 编译成功！"
    echo "=========================================="
    echo "可执行文件: ./gpu_info_cuda"
    echo ""
    echo "运行方法:"
    echo "  ./gpu_info_cuda          # 查看设备 0 的信息"
    echo "  ./gpu_info_cuda 1        # 查看设备 1 的信息"
    echo "  或使用: ./run_gpu_info.sh"
    echo "=========================================="
else
    echo ""
    echo "=========================================="
    echo "❌ 编译失败！"
    echo "=========================================="
    exit 1
fi
