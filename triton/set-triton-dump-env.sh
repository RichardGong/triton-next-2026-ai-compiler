#!/bin/bash
# Triton 编译中间文件导出脚本
# 
# 使用方法：
#   source set-triton-dump-env.sh
#   或者
#   . set-triton-dump-env.sh
#
# 注意：必须使用 source 或 . 来运行，直接运行无效！
# 直接运行会在子shell中执行，环境变量不会保留到当前shell
#
# 然后运行你的 Triton 程序，中间文件会被导出到 /tmp/triton-dump/ 目录

# 检测是否被 source 调用
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    # 直接运行（不在 source 模式下）
    echo "错误: 此脚本必须使用 'source' 或 '.' 来运行！" >&2
    echo "" >&2
    echo "正确的使用方法:" >&2
    echo "  source set-triton-dump-env.sh" >&2
    echo "  或者" >&2
    echo "  . set-triton-dump-env.sh" >&2
    echo "" >&2
    echo "直接运行无效，因为环境变量只在子shell中生效，不会保留到当前shell。" >&2
    exit 1
fi

# 创建导出目录（如果不存在）
mkdir -p /tmp/triton-dump/mlir /tmp/triton-dump/reproducer

# PyTorch 编译调试
export TORCH_COMPILE_DEBUG=1

# Triton 编译设置（绕过缓存，强制重新编译）
export TRITON_ALWAYS_COMPILE=1

# MLIR 导出设置（用于 TTIR 和 TTGIR）
# 警告：某些 LLVM 版本可能会导致断言错误
# 如果遇到错误，请注释掉这些行，改用 TRITON_DUMP_IR
# 要启用 MLIR 导出（用于 TTGIR），取消以下行的注释：
# export MLIR_ENABLE_DUMP=1
# export MLIR_DUMP_PATH=/tmp/triton-dump/mlir  # MLIR 导出目录路径
# export LLVM_IR_ENABLE_DUMP=1  # 用于 TTGIR 导出
# export USE_TTGIR_LOC=1  # 将 TTGIR 位置信息映射到行号

# Triton 导出设置（推荐，更稳定）
# 这会导出 TTIR 文件（.ttir 扩展名）
export TRITON_DUMP_DIR=/tmp/triton-dump
export TRITON_DUMP_IR=1  # 导出 TTIR 文件
# export TRITON_DUMP_PTX=1  # 导出 PTX 文件
# export TRITON_DUMP_ASM=1  # 导出汇编文件
# export TRITON_DUMP_CUDA=1  # 导出 CUDA 文件

# Triton 调试器路径
export TRITON_REPRODUCER_PATH=/tmp/triton-dump/reproducer

# NVPTX 导出设置
export NVPTX_ENABLE_DUMP=1

# Triton 日志级别
export TRITON_LOG_LEVEL=DEBUG
# export TRITON_LOG_VERBOSE=1
# export TRITON_LOG_LEVEL_VERBOSE=1
# export TRITON_LOG_LEVEL_DEBUG=1
# export TRITON_LOG_LEVEL_INFO=1
# export TRITON_LOG_LEVEL_WARNING=1
# export TRITON_LOG_LEVEL_ERROR=1
# export TRITON_LOG_LEVEL_CRITICAL=1

echo "=========================================="
echo "Triton 中间文件导出环境已设置"
echo "=========================================="
echo "导出目录: /tmp/triton-dump/"
echo "  - TTIR 文件: /tmp/triton-dump/*.ttir"
echo "  - MLIR 文件: /tmp/triton-dump/mlir/"
echo "  - Reproducer: /tmp/triton-dump/reproducer/"
echo ""
echo "现在可以运行你的 Triton 程序了"
echo "中间文件会自动导出到上述目录"
echo "=========================================="
