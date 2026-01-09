#!/bin/bash
# 清理所有 dump 目录的便捷脚本
# 
# 使用方法:
#   ./clean_dumps.sh
#   或
#   bash clean_dumps.sh
#
# 功能:
#   删除所有以 教程名_时间戳 格式命名的 dump 目录

set -e

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=========================================="
echo "清理 Triton Dump 目录"
echo "=========================================="
echo ""

# 查找所有匹配的目录（格式: 名称_时间戳）
DUMP_DIRS=$(ls -d *_*_*/ 2>/dev/null || true)

if [ -z "$DUMP_DIRS" ]; then
    echo "✅ 没有找到需要清理的 dump 目录"
    echo ""
    exit 0
fi

echo "找到以下 dump 目录:"
echo "$DUMP_DIRS" | sed 's/^/  /'
echo ""

# 询问确认
read -p "确定要删除这些目录吗? (y/N): " -n 1 -r
echo ""

if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "已取消"
    exit 0
fi

# 删除目录
for dir in $DUMP_DIRS; do
    if [ -d "$dir" ]; then
        rm -rf "$dir"
        echo "✅ 已删除: $dir"
    fi
done

echo ""
echo "=========================================="
echo "清理完成"
echo "=========================================="
