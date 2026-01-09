#!/bin/bash
# GPU 信息工具运行脚本
# 
# 运行 gpu_info_cuda 查看 GPU 信息

set -e

# 检查可执行文件是否存在
if [ ! -f "gpu_info_cuda" ]; then
    echo "错误: 未找到可执行文件 gpu_info_cuda"
    echo ""
    echo "请先编译:"
    echo "  ./build_gpu_info.sh"
    echo "  或"
    echo "  make"
    exit 1
fi

# 如果提供了参数，使用该参数作为设备索引
if [ $# -gt 0 ]; then
    device_index=$1
    echo "查看 GPU 设备 $device_index 的信息..."
    echo ""
    ./gpu_info_cuda $device_index
else
    # 如果没有参数，查看所有可用的 GPU 设备
    echo "未指定设备索引，查看所有可用的 GPU 设备..."
    echo ""
    
    # 获取设备数量（通过运行一次并解析输出，或使用 nvidia-smi）
    device_count=0
    if command -v nvidia-smi &> /dev/null; then
        device_count=$(nvidia-smi --list-gpus | wc -l)
    fi
    
    if [ $device_count -eq 0 ]; then
        echo "未检测到 GPU 设备，查看设备 0..."
        echo ""
        ./gpu_info_cuda 0
    elif [ $device_count -eq 1 ]; then
        echo "检测到 1 个 GPU 设备，查看设备 0..."
        echo ""
        ./gpu_info_cuda 0
    else
        echo "检测到 $device_count 个 GPU 设备，依次查看..."
        echo ""
        for i in $(seq 0 $((device_count - 1))); do
            echo ""
            echo "=========================================="
            echo "GPU 设备 $i"
            echo "=========================================="
            ./gpu_info_cuda $i
            echo ""
        done
    fi
fi
