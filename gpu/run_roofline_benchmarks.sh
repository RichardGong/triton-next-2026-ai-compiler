#!/bin/bash
# Roofline 模型批量测试脚本
# 
# 使用不同参数运行 roofline_microbenchmark.py，生成多个测试结果
#
# 使用方法:
#   ./run_roofline_benchmarks.sh
#   或
#   bash run_roofline_benchmarks.sh

set -e

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 检查是否在 venv 中
if [ -z "$VIRTUAL_ENV" ]; then
    # 尝试激活项目根目录的 venv
    if [ -f "../../venv/bin/activate" ]; then
        echo "激活 venv..."
        source ../../venv/bin/activate
    elif [ -f "../../../venv/bin/activate" ]; then
        echo "激活 venv..."
        source ../../../venv/bin/activate
    else
        echo "警告: 未找到 venv，请确保已激活 Python 虚拟环境"
        echo "或者手动运行: source ../../venv/bin/activate"
    fi
fi

echo "=========================================="
echo "Roofline 模型批量测试"
echo "=========================================="
echo ""

# 创建输出目录
OUTPUT_DIR="roofline_results_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUTPUT_DIR"
echo "输出目录: $OUTPUT_DIR"
echo ""

# 测试配置
# 格式: "dtype:matrix_size:memory_size:description"
# 注意: 内存占用计算
#   - Compute: 3 * matrix_size^2 * dtype_size (3个矩阵: A, B, C)
#   - Memory: 2 * memory_size * dtype_size (2个tensor: 输入, 输出)
#   总占用应 < 3GB
CONFIGS=(
    "float16:4096:134217728:FP16 - 标准配置"
    "float16:2048:134217728:FP16 - 小矩阵"
    "float16:6144:67108864:FP16 - 中矩阵"
    "float32:2048:67108864:FP32 - 标准配置"
    "float32:3072:33554432:FP32 - 中矩阵"
    "bfloat16:4096:134217728:BF16 - 标准配置"
)

# 计数器
total=${#CONFIGS[@]}
current=0

# 运行每个配置
for config in "${CONFIGS[@]}"; do
    current=$((current + 1))
    
    # 解析配置
    IFS=':' read -r dtype matrix_size memory_size description <<< "$config"
    
    echo "----------------------------------------"
    echo "[$current/$total] 运行测试: $description"
    echo "  数据类型: $dtype"
    echo "  矩阵大小: $matrix_size"
    if [ -n "$memory_size" ]; then
        echo "  内存大小: $memory_size"
    fi
    echo "----------------------------------------"
    
    # 生成文件名
    timestamp=$(date +%Y%m%d_%H%M%S)
    base_name="roofline_${dtype}_${matrix_size}_${timestamp}"
    png_file="$OUTPUT_DIR/${base_name}.png"
    txt_file="$OUTPUT_DIR/${base_name}.txt"
    
    # 构建命令
    cmd="python3 roofline_microbenchmark.py"
    cmd="$cmd --dtype $dtype"
    cmd="$cmd --matrix-size $matrix_size"
    if [ -n "$memory_size" ]; then
        cmd="$cmd --memory-size $memory_size"
    fi
    cmd="$cmd --save $png_file"
    cmd="$cmd --save-txt $txt_file"
    
    # 运行命令
    if eval "$cmd"; then
        echo "✅ 测试完成: $description"
        echo "  图表: $png_file"
        echo "  记录: $txt_file"
    else
        echo "❌ 测试失败: $description"
    fi
    
    echo ""
    
    # 短暂延迟，避免GPU过热
    sleep 2
done

echo "=========================================="
echo "所有测试完成！"
echo "=========================================="
echo "结果保存在: $OUTPUT_DIR"
echo ""
echo "生成的文件:"
ls -lh "$OUTPUT_DIR" | tail -n +2 | awk '{print "  " $9 " (" $5 ")"}'
echo ""
echo "查看结果:"
echo "  ls -lh $OUTPUT_DIR"
echo "  cat $OUTPUT_DIR/*.txt"
