#!/bin/bash
# 运行矩阵乘法教程的便捷脚本
# 
# 使用方法:
#   ./run_matmul.sh
#   或
#   bash run_matmul.sh
#
# 功能:
#   1. 自动设置 dump 环境变量（教程名称: matmul）
#   2. 运行 03-matrix-multiplication-r.py
#   3. 将输出保存到 dump 目录

set -e

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=========================================="
echo "运行矩阵乘法教程"
echo "=========================================="
echo ""

# 检查 Python 文件是否存在
if [ ! -f "03-matrix-multiplication-r.py" ]; then
    echo "❌ 错误: 找不到 03-matrix-multiplication-r.py"
    exit 1
fi

# 设置教程名称并加载环境变量
export TRITON_DUMP_TUTORIAL=matmul
source set-triton-dump-env

echo ""
echo "开始运行教程..."
echo ""

# 运行教程并保存输出到 dump 目录
DUMP_DIR="${TRITON_DUMP_DIR}"
LOG_FILE="${DUMP_DIR}/03-matrix-multiplication-r.log"

python3 03-matrix-multiplication-r.py 2>&1 | tee "${LOG_FILE}"

echo ""
echo "=========================================="
echo "复制 Triton IR 文件..."
echo "=========================================="

# 从缓存目录复制 IR 文件
if [ -f "./copy-triton-ir.sh" ]; then
    ./copy-triton-ir.sh matmul_kernel "${DUMP_DIR}"
else
    echo "⚠️  警告: 未找到 copy-triton-ir.sh 脚本"
    echo "   请手动从 ~/.triton/cache/ 复制 IR 文件"
fi

echo ""
echo "=========================================="
echo "教程运行完成"
echo "=========================================="
echo "输出目录: ${DUMP_DIR}/"
echo "日志文件: ${LOG_FILE}"
echo ""
echo "IR 文件:"
ls -lh "${DUMP_DIR}"/matmul_kernel.* 2>/dev/null | awk '{print "  " $9 " (" $5 ")"}' || echo "  (未找到 IR 文件)"
echo "=========================================="
