#!/bin/bash
# Script to copy TTIR and TTGIR files from Triton cache to dump directory
# 
# 使用方法:
#   ./copy-triton-ir.sh [kernel_name] [dump_dir]
#   例如: ./copy-triton-ir.sh matmul_kernel matmul_20260109_125846

# Configuration
KERNEL_NAME="${1:-matmul_kernel}"  # Default kernel name
DUMP_DIR="${2:-${TRITON_DUMP_DIR:-./triton-dump}}"
CACHE_DIR="$HOME/.triton/cache"

echo "=== 复制 Triton IR 文件 ==="
echo "Kernel 名称: $KERNEL_NAME"
echo "目标目录: $DUMP_DIR"
echo "缓存目录: $CACHE_DIR"
echo ""

# 创建目标目录
mkdir -p "$DUMP_DIR"

# 查找最新的 IR 文件
TTIR_FILE=$(find "$CACHE_DIR" -name "${KERNEL_NAME}.ttir" -type f 2>/dev/null | xargs ls -t 2>/dev/null | head -1)
TTGIR_FILE=$(find "$CACHE_DIR" -name "${KERNEL_NAME}.ttgir" -type f 2>/dev/null | xargs ls -t 2>/dev/null | head -1)

if [ -z "$TTIR_FILE" ] && [ -z "$TTGIR_FILE" ]; then
    echo "⚠️  警告: 未找到 kernel '$KERNEL_NAME' 的 IR 文件"
    echo ""
    echo "可用的 kernel 列表:"
    find "$CACHE_DIR" -name "*.ttir" -type f 2>/dev/null | sed 's|.*/\([^/]*\)\.ttir|\1|' | sort -u | sed 's/^/  - /'
    echo ""
    echo "提示: 请先运行 Triton 程序以生成 IR 文件"
    exit 1
fi

# 复制文件
COPIED_COUNT=0

if [ -n "$TTIR_FILE" ]; then
    cp "$TTIR_FILE" "$DUMP_DIR/${KERNEL_NAME}.ttir"
    echo "✅ 已复制 TTIR: $DUMP_DIR/${KERNEL_NAME}.ttir"
    echo "   源文件: $TTIR_FILE"
    ls -lh "$DUMP_DIR/${KERNEL_NAME}.ttir" | awk '{print "   大小: " $5}'
    COPIED_COUNT=$((COPIED_COUNT + 1))
else
    echo "⚠️  TTIR 文件未找到"
fi

if [ -n "$TTGIR_FILE" ]; then
    cp "$TTGIR_FILE" "$DUMP_DIR/${KERNEL_NAME}.ttgir"
    echo "✅ 已复制 TTGIR: $DUMP_DIR/${KERNEL_NAME}.ttgir"
    echo "   源文件: $TTGIR_FILE"
    ls -lh "$DUMP_DIR/${KERNEL_NAME}.ttgir" | awk '{print "   大小: " $5}'
    COPIED_COUNT=$((COPIED_COUNT + 1))
else
    echo "⚠️  TTGIR 文件未找到"
fi

# 可选：复制其他相关文件
KERNEL_DIR=$(dirname "$TTIR_FILE" 2>/dev/null || dirname "$TTGIR_FILE" 2>/dev/null)
if [ -n "$KERNEL_DIR" ] && [ -d "$KERNEL_DIR" ]; then
    echo ""
    echo "缓存目录中的其他文件:"
    ls -lh "$KERNEL_DIR/${KERNEL_NAME}."* 2>/dev/null | awk '{print "  " $9 " (" $5 ")"}'
    
    # 自动复制其他重要文件（不询问）
    for ext in llir ptx cubin source json; do
        if [ -f "$KERNEL_DIR/${KERNEL_NAME}.$ext" ]; then
            cp "$KERNEL_DIR/${KERNEL_NAME}.$ext" "$DUMP_DIR/" 2>/dev/null
            if [ $? -eq 0 ]; then
                echo "  ✅ 已复制 ${KERNEL_NAME}.$ext"
                COPIED_COUNT=$((COPIED_COUNT + 1))
            fi
        fi
    done
fi

echo ""
echo "=== 总结 ==="
echo "✅ 成功复制 $COPIED_COUNT 个文件到: $DUMP_DIR"
echo ""
echo "IR 文件列表:"
ls -lh "$DUMP_DIR/${KERNEL_NAME}."* 2>/dev/null | awk '{print "  " $9 " (" $5 ")"}'
