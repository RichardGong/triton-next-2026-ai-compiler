#!/bin/bash
# 提取 CUDA 程序的 PTX（虚拟汇编）和 SASS（实际汇编）
# 
# 使用方法:
#   ./extract_assembly.sh                    # 提取所有 tutorial 的汇编
#   ./extract_assembly.sh [executable_name]  # 提取指定程序的汇编
#   例如: ./extract_assembly.sh vector_add_tutorial

set -e

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 如果没有参数，提取所有 tutorial
if [ $# -eq 0 ]; then
    echo "=========================================="
    echo "提取所有 CUDA Tutorial 的汇编代码"
    echo "=========================================="
    echo ""
    
    TUTORIALS=("vector_add_tutorial" "matrix_multiply_tutorial")
    SUCCESS_COUNT=0
    FAIL_COUNT=0
    
    for tutorial in "${TUTORIALS[@]}"; do
        if [ -f "$tutorial" ]; then
            echo "处理: $tutorial"
            echo "----------------------------------------"
            if "$0" "$tutorial"; then
                SUCCESS_COUNT=$((SUCCESS_COUNT + 1))
            else
                FAIL_COUNT=$((FAIL_COUNT + 1))
            fi
            echo ""
        else
            echo "⚠ 跳过: $tutorial (文件不存在，请先编译: make $tutorial)"
            echo ""
            FAIL_COUNT=$((FAIL_COUNT + 1))
        fi
    done
    
    echo "=========================================="
    echo "批量提取完成"
    echo "=========================================="
    echo "成功: $SUCCESS_COUNT"
    echo "失败/跳过: $FAIL_COUNT"
    echo ""
    
    exit 0
fi

# 指定了可执行文件名
EXECUTABLE="$1"

# 检查可执行文件是否存在
if [ ! -f "$EXECUTABLE" ]; then
    echo "错误: 未找到可执行文件: $EXECUTABLE"
    echo "请先编译程序: make $EXECUTABLE"
    exit 1
fi

echo "=========================================="
echo "提取 CUDA 汇编代码"
echo "=========================================="
echo "可执行文件: $EXECUTABLE"
echo ""

# 创建输出目录
OUTPUT_DIR="assembly_$(basename $EXECUTABLE)_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUTPUT_DIR"
echo "输出目录: $OUTPUT_DIR"
echo ""

# 检查 cuobjdump 是否可用
HAS_CUOBJDUMP=false
if command -v cuobjdump &> /dev/null; then
    HAS_CUOBJDUMP=true
    echo "✓ cuobjdump 可用，将提取 SASS 汇编"
else
    echo "⚠ cuobjdump 不可用，将跳过 SASS 提取"
    echo "  安装 CUDA Toolkit 后 cuobjdump 通常位于: /usr/local/cuda/bin/cuobjdump"
fi
echo ""

# 1. 提取 PTX（虚拟汇编）
echo "1. 提取 PTX（虚拟汇编）..."
PTX_EXTRACTED=false

# 方法1: 从可执行文件中提取（如果包含）
if cuobjdump --dump-ptx "$EXECUTABLE" > "$OUTPUT_DIR/${EXECUTABLE}.ptx" 2>/dev/null; then
    # 检查文件是否为空
    if [ -s "$OUTPUT_DIR/${EXECUTABLE}.ptx" ]; then
        echo "   ✅ PTX 已从可执行文件提取: $OUTPUT_DIR/${EXECUTABLE}.ptx"
        PTX_EXTRACTED=true
    else
        rm -f "$OUTPUT_DIR/${EXECUTABLE}.ptx"
    fi
fi

# 方法2: 如果可执行文件中没有，尝试从编译时生成的 .ptx 文件复制
if [ "$PTX_EXTRACTED" = false ] && [ -f "${EXECUTABLE}.ptx" ]; then
    cp "${EXECUTABLE}.ptx" "$OUTPUT_DIR/${EXECUTABLE}.ptx"
    echo "   ✅ PTX 已从编译时生成的文件复制: $OUTPUT_DIR/${EXECUTABLE}.ptx"
    PTX_EXTRACTED=true
fi

# 如果仍然没有 PTX，给出提示
if [ "$PTX_EXTRACTED" = false ]; then
    echo "   ⚠ 无法提取 PTX（可执行文件中不包含 PTX）"
    echo "     提示: 运行 'make build-with-ptx' 生成 PTX 文件，然后重新提取"
fi
echo ""

# 2. 提取 SASS（实际汇编）
if [ "$HAS_CUOBJDUMP" = true ]; then
    echo "2. 提取 SASS（实际汇编）..."
    
    # 获取 GPU 架构信息
    GPU_ARCH=$(./detect_gpu_arch.sh 2>/dev/null || echo "sm_75")
    echo "   检测到的 GPU 架构: $GPU_ARCH"
    
    # 提取 SASS（针对检测到的架构）
    if cuobjdump --dump-sass "$EXECUTABLE" > "$OUTPUT_DIR/${EXECUTABLE}.sass" 2>/dev/null; then
        # 检查文件是否为空
        if [ -s "$OUTPUT_DIR/${EXECUTABLE}.sass" ]; then
            echo "   ✅ SASS 已保存到: $OUTPUT_DIR/${EXECUTABLE}.sass"
        else
            rm -f "$OUTPUT_DIR/${EXECUTABLE}.sass"
            echo "   ⚠ 无法提取 SASS（可执行文件中不包含 cubin）"
        fi
    else
        echo "   ⚠ 无法提取 SASS（cuobjdump 执行失败）"
    fi
    
    # 列出所有嵌入的 PTX 和 cubin（用于信息）
    echo "   检查嵌入的 PTX/cubin..."
    if cuobjdump --list-ptx "$EXECUTABLE" > "$OUTPUT_DIR/${EXECUTABLE}_embedded_list.txt" 2>/dev/null; then
        if [ -s "$OUTPUT_DIR/${EXECUTABLE}_embedded_list.txt" ]; then
            echo "   ✅ 嵌入文件列表: $OUTPUT_DIR/${EXECUTABLE}_embedded_list.txt"
            cat "$OUTPUT_DIR/${EXECUTABLE}_embedded_list.txt" | sed 's/^/      /'
        else
            rm -f "$OUTPUT_DIR/${EXECUTABLE}_embedded_list.txt"
        fi
    fi
    echo ""
fi

# 3. 提取 ELF 信息
if [ "$HAS_CUOBJDUMP" = true ]; then
    echo "3. 提取 ELF 信息..."
    if cuobjdump --dump-elf "$EXECUTABLE" > "$OUTPUT_DIR/${EXECUTABLE}.elf" 2>/dev/null; then
        echo "   ✅ ELF 信息已保存到: $OUTPUT_DIR/${EXECUTABLE}.elf"
    fi
    echo ""
fi

# 4. 提取资源使用信息（可选）
if [ "$HAS_CUOBJDUMP" = true ]; then
    echo "4. 提取资源使用信息..."
    if cuobjdump --dump-resource-usage "$EXECUTABLE" > "$OUTPUT_DIR/${EXECUTABLE}_resource_usage.txt" 2>/dev/null; then
        if [ -s "$OUTPUT_DIR/${EXECUTABLE}_resource_usage.txt" ]; then
            echo "   ✅ 资源使用信息已保存到: $OUTPUT_DIR/${EXECUTABLE}_resource_usage.txt"
        else
            rm -f "$OUTPUT_DIR/${EXECUTABLE}_resource_usage.txt"
        fi
    fi
    echo ""
fi

echo "=========================================="
echo "提取完成！"
echo "=========================================="
echo "结果保存在: $OUTPUT_DIR"
echo ""

# 清理空文件并显示结果
echo "生成的文件:"
FILE_COUNT=0
for file in "$OUTPUT_DIR"/*; do
    if [ -f "$file" ]; then
        filename=$(basename "$file")
        size=$(stat -f%z "$file" 2>/dev/null || stat -c%s "$file" 2>/dev/null || echo "0")
        if [ "$size" -gt 0 ]; then
            size_human=$(ls -lh "$file" | awk '{print $5}')
            echo "  ✅ $filename ($size_human)"
            FILE_COUNT=$((FILE_COUNT + 1))
        else
            # 删除空文件
            rm -f "$file"
            echo "  ⚠ $filename (已删除，文件为空)"
        fi
    fi
done

if [ $FILE_COUNT -eq 0 ]; then
    echo ""
    echo "  ⚠ 警告: 没有成功提取任何文件"
    echo "  可能的原因:"
    echo "    1. 可执行文件中不包含 PTX 或 cubin"
    echo "    2. 运行 'make build-with-ptx' 生成 PTX 文件"
    echo "    3. 运行 'make build-with-cubin' 生成 cubin 文件"
else
    echo ""
    echo "  ✅ 成功提取 $FILE_COUNT 个文件"
fi
echo ""
