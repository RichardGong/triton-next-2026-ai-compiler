"""
Roofline 模型 Microbenchmark
============================

通过实际运行 microbenchmark 来测量 GPU 的峰值算力和内存带宽，
并生成 Roofline 模型图表。

使用方法:
    python roofline_microbenchmark.py [--dtype float16|float32|bfloat16] [--save roofline.png]
"""

import torch
import time
import math
import argparse
import os
import sys
from datetime import datetime

# 尝试导入 matplotlib，如果失败则提示
try:
    import matplotlib
    matplotlib.use('Agg')  # 使用非交互式后端，确保在没有显示器的环境中也能运行
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("警告: matplotlib 未安装，无法生成图表。安装命令: pip install matplotlib")

assert torch.cuda.is_available(), "CUDA is required"

device = "cuda"

# ----------------------------
# 工具函数
# ----------------------------

def synchronize():
    """同步 CUDA 操作"""
    torch.cuda.synchronize()

def measure_time(fn, iters=20, warmup=10):
    """测量函数执行时间（秒）"""
    # Warmup
    for _ in range(warmup):
        fn()
    synchronize()
    
    # 实际测量
    synchronize()
    t0 = time.time()
    for _ in range(iters):
        fn()
    synchronize()
    t1 = time.time()
    return (t1 - t0) / iters

def get_dtype_size(dtype):
    """获取数据类型的字节大小"""
    if dtype == torch.float32:
        return 4
    elif dtype == torch.float16:
        return 2
    elif dtype == torch.bfloat16:
        return 2
    elif dtype == torch.int32:
        return 4
    elif dtype == torch.int8:
        return 1
    else:
        return 4  # 默认

# ----------------------------
# 1. Compute microbenchmark
# ----------------------------

def compute_microbenchmark(dtype=torch.float16, matrix_size=8192):
    """
    测量峰值算力（通过 GEMM 操作）
    
    参数:
        dtype: 数据类型 (torch.float16, torch.float32, torch.bfloat16)
        matrix_size: 矩阵大小 (M = N = K)
    
    返回:
        峰值算力 (TFLOPs)
    """
    M = N = K = matrix_size
    
    print(f"\n[Compute Microbenchmark]")
    print(f"  数据类型: {dtype}")
    print(f"  矩阵大小: {M} x {K} @ {K} x {N}")
    
    # 创建输入矩阵
    A = torch.randn(M, K, device=device, dtype=dtype)
    B = torch.randn(K, N, device=device, dtype=dtype)
    
    def gemm():
        C = A @ B
        return C
    
    # 测量时间
    t = measure_time(gemm, iters=50, warmup=20)
    
    # 计算 FLOPs
    # GEMM: C = A @ B, 每个输出元素需要 K 次乘法和 K 次加法
    flops = 2 * M * N * K  # 2 = 乘法 + 加法
    tflops = flops / t / 1e12
    
    print(f"  执行时间: {t*1000:.3f} ms")
    print(f"  峰值算力: {tflops:.2f} TFLOPs ({tflops*1000:.2f} GFLOPs)")
    
    # 清理内存
    del A, B
    torch.cuda.empty_cache()
    
    return tflops

# ----------------------------
# 2. Memory microbenchmark
# ----------------------------

def memory_microbenchmark(dtype=torch.float16, numel=None):
    """
    测量峰值内存带宽
    
    参数:
        dtype: 数据类型
        numel: 元素数量（如果为 None，则根据显存自动选择）
    
    返回:
        峰值内存带宽 (GB/s)
    """
    if numel is None:
        # 根据显存大小自动选择，使用约 1/4 显存
        total_memory = torch.cuda.get_device_properties(0).total_memory
        element_size = get_dtype_size(dtype)
        numel = int(total_memory / element_size / 4)  # 使用 1/4 显存
        # 限制在合理范围内
        numel = min(numel, 1024 * 1024 * 1024)  # 最多 1G 元素
        numel = max(numel, 1024 * 1024 * 64)   # 至少 64M 元素
    
    print(f"\n[Memory Microbenchmark]")
    print(f"  数据类型: {dtype}")
    print(f"  元素数量: {numel:,} ({numel * get_dtype_size(dtype) / 1e9:.2f} GB)")
    
    # 创建大 tensor
    x = torch.randn(numel, device=device, dtype=dtype)
    
    def mem_op():
        # 简单的内存操作：读取 x，写入结果
        return x + 1.0
    
    # 测量时间
    t = measure_time(mem_op, iters=100, warmup=20)
    
    # 计算带宽
    # 读取 x (numel * element_size) + 写入结果 (numel * element_size)
    bytes_moved = numel * get_dtype_size(dtype) * 2  # read + write
    bandwidth = bytes_moved / t / 1e9  # GB/s
    
    print(f"  执行时间: {t*1000:.3f} ms")
    print(f"  峰值带宽: {bandwidth:.2f} GB/s")
    
    # 清理内存
    del x
    torch.cuda.empty_cache()
    
    return bandwidth

# ----------------------------
# 3. 生成 Roofline 图
# ----------------------------

def plot_roofline(peak_flops_tflops, peak_bandwidth_gbs, dtype_name="float16", save_path=None):
    """
    生成 Roofline 模型图表
    
    参数:
        peak_flops_tflops: 峰值算力 (TFLOPs)
        peak_bandwidth_gbs: 峰值内存带宽 (GB/s)
        dtype_name: 数据类型名称（用于标题）
        save_path: 保存路径（如果为 None，则显示图表）
    """
    if not HAS_MATPLOTLIB:
        print("\n警告: matplotlib 未安装，跳过图表生成")
        return
    
    # 确保 numpy 可用（使用 global 关键字避免作用域问题）
    global np
    if np is None:
        try:
            import numpy
            np = numpy
        except ImportError:
            print("错误: 需要 numpy 来生成图表。安装命令: pip install numpy")
            return
    
    # Arithmetic Intensity 范围 (FLOPs / Byte)
    ai_min, ai_max = -2, 3
    # 使用 numpy 生成对数空间
    ai_np = np.logspace(ai_min, ai_max, num=200)
    
    # 内存受限区域: Performance = Bandwidth * AI
    peak_bandwidth_gflops = peak_bandwidth_gbs  # 对于内存操作，1 Byte = 1 FLOP (简化)
    mem_roof = peak_bandwidth_gbs * ai_np
    
    # 计算受限区域: Performance = Peak FLOPS (常数)
    peak_flops_gflops = peak_flops_tflops * 1000  # TFLOPs -> GFLOPs
    compute_roof = np.full_like(ai_np, peak_flops_gflops)
    
    # 实际性能曲线 = min(内存受限, 计算受限)
    actual_performance = np.minimum(mem_roof, compute_roof)
    
    # 计算转折点（算术强度阈值）
    ai_threshold = peak_flops_gflops / peak_bandwidth_gbs
    
    # 创建图表
    plt.figure(figsize=(10, 8))
    
    # 绘制屋顶线（使用英文标签避免字体问题）
    plt.loglog(ai_np, mem_roof, 'b-', label="Memory Roof (Bandwidth Bound)", linewidth=2.5)
    plt.loglog(ai_np, compute_roof, 'r-', label="Compute Roof (Compute Bound)", linewidth=2.5)
    plt.loglog(ai_np, actual_performance, 'g--', label="Actual Performance", linewidth=2, alpha=0.7)
    
    # 标记转折点
    plt.axvline(x=ai_threshold, color='orange', linestyle=':', linewidth=2, 
                label=f"AI Threshold = {ai_threshold:.2f} FLOPs/Byte")
    
    # 添加文本标注
    plt.text(ai_threshold, peak_flops_gflops * 0.5, 
             f'Threshold\n{ai_threshold:.2f} FLOPs/Byte',
             ha='center', va='center', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # 配置中文字体支持（如果可用）
    try:
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial']
        plt.rcParams['axes.unicode_minus'] = False
    except:
        pass
    
    plt.xlabel("Arithmetic Intensity (FLOPs / Byte)", fontsize=12)
    plt.ylabel("Performance (GFLOPs/s)", fontsize=12)
    # 使用英文标题避免字体问题
    plt.title(f"Roofline Model - {dtype_name.upper()}\n"
              f"Peak Compute: {peak_flops_tflops:.2f} TFLOPs | "
              f"Peak Bandwidth: {peak_bandwidth_gbs:.2f} GB/s", 
              fontsize=13, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.7)
    
    # 设置坐标轴范围
    plt.xlim([10**ai_min, 10**ai_max])
    plt.ylim([peak_bandwidth_gbs * 0.1, peak_flops_gflops * 1.5])
    
    plt.tight_layout()
    
    # 保存或显示
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n图表已保存到: {save_path}")
    else:
        # 尝试显示，如果失败则保存到默认位置
        try:
            plt.show()
        except:
            default_path = f"roofline_{dtype_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            plt.savefig(default_path, dpi=300, bbox_inches='tight')
            print(f"\n图表已保存到: {default_path}")
    
    plt.close()

# ----------------------------
# 4. 保存文本报告
# ----------------------------

def save_text_report(txt_path, dtype_name, peak_tflops, peak_flops_gflops, 
                     peak_bandwidth, ai_threshold, matrix_size, memory_size, gpu_name):
    """
    保存文本格式的测试记录
    
    参数:
        txt_path: 保存路径
        dtype_name: 数据类型名称
        peak_tflops: 峰值算力 (TFLOPs)
        peak_flops_gflops: 峰值算力 (GFLOPs)
        peak_bandwidth: 峰值内存带宽 (GB/s)
        ai_threshold: 算术强度阈值
        matrix_size: GEMM 矩阵大小
        memory_size: 内存测试元素数量
        gpu_name: GPU 名称
    """
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("Roofline Model Microbenchmark Report\n")
        f.write("=" * 80 + "\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"GPU: {gpu_name}\n")
        f.write(f"数据类型: {dtype_name}\n")
        f.write("\n")
        
        f.write("测试参数:\n")
        f.write(f"  - GEMM 矩阵大小: {matrix_size} x {matrix_size}\n")
        if memory_size:
            f.write(f"  - 内存测试元素数量: {memory_size:,}\n")
        else:
            f.write(f"  - 内存测试元素数量: 自动选择\n")
        f.write("\n")
        
        f.write("=" * 80 + "\n")
        f.write("Roofline 模型结果\n")
        f.write("=" * 80 + "\n")
        f.write(f"峰值算力: {peak_tflops:.2f} TFLOPs ({peak_flops_gflops:.2f} GFLOPs)\n")
        f.write(f"峰值内存带宽: {peak_bandwidth:.2f} GB/s\n")
        f.write(f"算术强度阈值: {ai_threshold:.2f} FLOPs/Byte\n")
        f.write("\n")
        
        f.write("说明:\n")
        f.write(f"  - 当算术强度 > {ai_threshold:.2f} FLOPs/Byte 时，性能受计算能力限制（计算受限）\n")
        f.write(f"  - 当算术强度 < {ai_threshold:.2f} FLOPs/Byte 时，性能受内存带宽限制（内存受限）\n")
        f.write("\n")
        
        f.write("=" * 80 + "\n")
        f.write("Roofline 模型公式\n")
        f.write("=" * 80 + "\n")
        f.write("Performance = min(Peak_Bandwidth * AI, Peak_FLOPS)\n")
        f.write("\n")
        f.write("其中:\n")
        f.write(f"  - Peak_Bandwidth = {peak_bandwidth:.2f} GB/s\n")
        f.write(f"  - Peak_FLOPS = {peak_flops_gflops:.2f} GFLOPs/s\n")
        f.write(f"  - AI (Arithmetic Intensity) = FLOPs / Byte\n")
        f.write(f"  - Threshold = {ai_threshold:.2f} FLOPs/Byte\n")
        f.write("\n")
        
        f.write("=" * 80 + "\n")
        f.write("性能分析建议\n")
        f.write("=" * 80 + "\n")
        f.write("1. 对于高算术强度的操作（如大矩阵乘法），优化计算效率\n")
        f.write("2. 对于低算术强度的操作（如元素级操作），优化内存访问模式\n")
        f.write("3. 使用融合操作（kernel fusion）可以减少内存访问，提高算术强度\n")
        f.write("4. 考虑使用混合精度（FP16/BF16）以提高算力利用率\n")
        f.write("=" * 80 + "\n")
    
    print(f"文本记录已保存到: {txt_path}")

# 导入 numpy（用于数组操作）
try:
    import numpy as np
except ImportError:
    np = None

# ----------------------------
# main
# ----------------------------

def main():
    parser = argparse.ArgumentParser(description='Roofline Model Microbenchmark')
    parser.add_argument('--dtype', type=str, default='float16',
                        choices=['float16', 'float32', 'bfloat16'],
                        help='数据类型 (default: float16)')
    parser.add_argument('--save', type=str, default=None,
                        help='保存图表路径 (default: 自动生成)')
    parser.add_argument('--save-txt', type=str, default=None,
                        help='保存文本记录路径 (default: 自动生成)')
    parser.add_argument('--matrix-size', type=int, default=8192,
                        help='GEMM 矩阵大小 (default: 8192)')
    parser.add_argument('--memory-size', type=int, default=None,
                        help='内存测试元素数量 (default: 自动选择)')
    
    args = parser.parse_args()
    
    # 转换数据类型
    dtype_map = {
        'float16': torch.float16,
        'float32': torch.float32,
        'bfloat16': torch.bfloat16,
    }
    dtype = dtype_map[args.dtype]
    
    print("=" * 80)
    print("Roofline Model Microbenchmark")
    print("=" * 80)
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"数据类型: {args.dtype}")
    print("=" * 80)
    
    # 运行 microbenchmark
    try:
        peak_tflops = compute_microbenchmark(dtype=dtype, matrix_size=args.matrix_size)
        peak_bandwidth = memory_microbenchmark(dtype=dtype, numel=args.memory_size)
        
        # 计算算术强度阈值
        peak_flops_gflops = peak_tflops * 1000
        ai_threshold = peak_flops_gflops / peak_bandwidth
        
        print("\n" + "=" * 80)
        print("Roofline 模型总结")
        print("=" * 80)
        print(f"峰值算力: {peak_tflops:.2f} TFLOPs ({peak_flops_gflops:.2f} GFLOPs)")
        print(f"峰值内存带宽: {peak_bandwidth:.2f} GB/s")
        print(f"算术强度阈值: {ai_threshold:.2f} FLOPs/Byte")
        print(f"  说明: 当算术强度 > {ai_threshold:.2f} 时，计算受限；否则内存受限")
        print("=" * 80)
        
        # 生成时间戳
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # 生成图表
        if args.save:
            save_path = args.save
        else:
            save_path = f"roofline_{args.dtype}_{timestamp}.png"
        
        plot_roofline(peak_tflops, peak_bandwidth, args.dtype, save_path)
        
        # 保存文本记录
        if args.save_txt:
            txt_path = args.save_txt
        else:
            txt_path = f"roofline_{args.dtype}_{timestamp}.txt"
        
        save_text_report(txt_path, args.dtype, peak_tflops, peak_flops_gflops, 
                        peak_bandwidth, ai_threshold, args.matrix_size, args.memory_size,
                        torch.cuda.get_device_name(0))
        
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
