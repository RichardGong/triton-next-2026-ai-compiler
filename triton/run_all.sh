#!/bin/bash
# 运行所有教程的便捷脚本
# 
# 使用方法:
#   ./run_all.sh
#   或
#   bash run_all.sh
#
# 功能:
#   依次运行所有三个教程，每个教程都会生成独立的 dump 目录

set -e

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=========================================="
echo "运行所有 Triton 教程"
echo "=========================================="
echo ""

# 运行向量加法教程
echo "----------------------------------------"
echo "[1/3] 运行向量加法教程"
echo "----------------------------------------"
export TRITON_DUMP_TUTORIAL=vector-add
source set-triton-dump-env > /dev/null 2>&1
DUMP_DIR="${TRITON_DUMP_DIR}"
LOG_FILE="${DUMP_DIR}/01-vector-add-r.log"
python3 01-vector-add-r.py 2>&1 | tee "${LOG_FILE}" > /dev/null 2>&1 || python3 01-vector-add-r.py 2>&1 | tee "${LOG_FILE}"
# 复制 IR 文件
if [ -f "./copy-triton-ir.sh" ]; then
    ./copy-triton-ir.sh add_kernel "${DUMP_DIR}" > /dev/null 2>&1
fi
echo "✅ 完成，输出目录: ${DUMP_DIR}/"
echo ""

# 清除环境变量，准备下一个教程
source unset-triton-dump-env > /dev/null 2>&1

# 运行 Softmax 教程
echo "----------------------------------------"
echo "[2/3] 运行融合 Softmax 教程"
echo "----------------------------------------"
export TRITON_DUMP_TUTORIAL=softmax
source set-triton-dump-env > /dev/null 2>&1
DUMP_DIR="${TRITON_DUMP_DIR}"
LOG_FILE="${DUMP_DIR}/02-fused-softmax-r.log"
python3 02-fused-softmax-r.py 2>&1 | tee "${LOG_FILE}" > /dev/null 2>&1 || python3 02-fused-softmax-r.py 2>&1 | tee "${LOG_FILE}"
# 复制 IR 文件
if [ -f "./copy-triton-ir.sh" ]; then
    ./copy-triton-ir.sh softmax_kernel "${DUMP_DIR}" > /dev/null 2>&1
fi
echo "✅ 完成，输出目录: ${DUMP_DIR}/"
echo ""

# 清除环境变量，准备下一个教程
source unset-triton-dump-env > /dev/null 2>&1

# 运行矩阵乘法教程
echo "----------------------------------------"
echo "[3/3] 运行矩阵乘法教程"
echo "----------------------------------------"
export TRITON_DUMP_TUTORIAL=matmul
source set-triton-dump-env > /dev/null 2>&1
DUMP_DIR="${TRITON_DUMP_DIR}"
LOG_FILE="${DUMP_DIR}/03-matrix-multiplication-r.log"
python3 03-matrix-multiplication-r.py 2>&1 | tee "${LOG_FILE}" > /dev/null 2>&1 || python3 03-matrix-multiplication-r.py 2>&1 | tee "${LOG_FILE}"
# 复制 IR 文件
if [ -f "./copy-triton-ir.sh" ]; then
    ./copy-triton-ir.sh matmul_kernel "${DUMP_DIR}" > /dev/null 2>&1
fi
echo "✅ 完成，输出目录: ${DUMP_DIR}/"
echo ""

# 清除环境变量
source unset-triton-dump-env > /dev/null 2>&1

echo "=========================================="
echo "所有教程运行完成"
echo "=========================================="
echo ""
echo "生成的 dump 目录:"
ls -d *_*_*/ 2>/dev/null | sed 's/^/  /' || echo "  (无)"
echo ""
