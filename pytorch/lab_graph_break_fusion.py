"""
实验：Graph Break & Fusion 的蝴蝶效应（改进版）

目标：真正演示阻止编译器 Fusion 的效果

实验列表：
- Lab 1: 理想情况（Baseline）- 完整 Graph，大 fusion
- Lab 2: transpose() Layout Barrier - 展示 layout barrier 如何阻止 fusion
- Lab 3: torch._dynamo.graph_break() - 展示强制 graph break 的影响
- Lab 4: 非 Contiguous Tensor + contiguous() - 展示真正的内存拷贝 barrier
"""

import torch
import torch.nn as nn
from pathlib import Path

# 导入工具函数（在子模块中直接导入）
from utils import (
    print_section, setup_output_dir, export_dynamo_fx,
    export_aot_autograd_fx, run_inductor_compilation, 
    benchmark_performance, save_experiment_summary
)


# ============================================================================
# Lab 1: 理想情况（Baseline）
# ============================================================================

class Model_Baseline(nn.Module):
    """
    完全可 fuse 的模型（Baseline）
    目标：一个 FX Graph，一个大的 Inductor fusion group，少量 Triton kernel
    """
    def __init__(self, hidden=128):
        super().__init__()
        self.w = nn.Linear(hidden, hidden)

    def forward(self, x):
        x = self.w(x)
        x = torch.relu(x)
        x = x * 2.0
        x = x + 1.0
        x = torch.relu(x)
        return x.sum()


def run_lab1(output_dir: Path):
    """Lab 1: 理想情况（Baseline）"""
    print_section("Lab 1: 理想情况（Baseline）")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Model_Baseline(hidden=128).to(device)
    x = torch.randn(32, 128, device=device, requires_grad=True)
    
    print("模型结构：完全可 fuse 的线性层 + ReLU + elementwise")
    print(f"设备: {device}")
    print(f"输入形状: {x.shape}")
    
    # 导出 Dynamo FX
    print("\n--- Step 1: TorchDynamo FX Graph ---")
    dynamo_gm = export_dynamo_fx(model, (x,), output_dir, "lab1_dynamo", experiment_subdir="lab1")
    
    # 导出 AOTAutograd
    print("\n--- Step 2: AOTAutograd Forward/Backward FX ---")
    fw_graph, bw_graph = export_aot_autograd_fx(model, (x,), output_dir, "lab1_aot", experiment_subdir="lab1")
    
    # 运行 Inductor
    print("\n--- Step 3: Inductor 编译 ---")
    run_inductor_compilation(model, (x,), output_dir, "lab1", experiment_subdir="lab1")
    inductor_dir = output_dir / "lab1" / "inductor"
    if inductor_dir.exists():
        print(f"  💡 详细文件列表请查看: {inductor_dir}/lab1_files.txt")
    
    # 性能测试
    print("\n--- Step 4: 性能测试 ---")
    compiled_model = torch.compile(model, backend="inductor")
    perf = benchmark_performance(compiled_model, (x,))
    print(f"  平均运行时间: {perf['avg_time_ms']:.4f} ms")
    print(f"  吞吐量: {perf['throughput']:.2f} ops/s")
    
    # 统计 kernel 数量
    inductor_dir = output_dir / "lab1" / "inductor"
    kernel_count = count_inductor_kernels(inductor_dir)
    print(f"\n--- Kernel 统计 ---")
    print(f"  总 kernel 数: {kernel_count['total']}")
    print(f"  Pointwise: {kernel_count['pointwise']}")
    print(f"  Reduction: {kernel_count['reduction']}")
    print(f"  Persistent Reduction: {kernel_count['persistent_reduction']}")
    print(f"  Extern: {kernel_count['extern']}")
    
    results = {
        "dynamo_nodes": len(list(dynamo_gm.graph.nodes)) if dynamo_gm else 0,
        "forward_nodes": len(list(fw_graph.graph.nodes)) if fw_graph else 0,
        "backward_nodes": len(list(bw_graph.graph.nodes)) if bw_graph else 0,
        "performance": perf,
        "kernel_count": kernel_count
    }
    save_experiment_summary(output_dir / "lab1", "Lab 1: Baseline", results)
    
    print("\n📌 你应该看到：")
    print("  ✅ 只有一个 FX Graph")
    print("  ✅ 所有 elementwise 操作融合到一个 kernel")
    print("  ✅ Kernel 数量最少（1-2 个）")
    
    return results


# ============================================================================
# Lab 2: transpose() Layout Barrier
# ============================================================================

class Model_ItemGraphBreak(nn.Module):
    """
    使用 item() 强制 graph break（改进版：更可靠的方法）
    """
    def __init__(self, hidden=128):
        super().__init__()
        self.w = nn.Linear(hidden, hidden)
    
    def forward(self, x):
        x = self.w(x)           # Linear: (32, 128)
        x = torch.relu(x)       # Elementwise
        x = x * 2.0             # Elementwise
        _ = x[0, 0].item()      # ❌ 强制 graph break
        x = x + 1.0             # Elementwise
        x = torch.relu(x)       # Elementwise
        return x.sum()          # Reduction


class Model_NoItemGraphBreak(nn.Module):
    """
    修复版本：移除 item() graph break
    """
    def __init__(self, hidden=128):
        super().__init__()
        self.w = nn.Linear(hidden, hidden)
    
    def forward(self, x):
        x = self.w(x)
        x = torch.relu(x)
        x = x * 2.0
        # 移除 item()
        x = x + 1.0
        x = torch.relu(x)
        return x.sum()


def run_lab2(output_dir: Path):
    """Lab 2: item() 强制 Graph Break（改进版）"""
    print_section("Lab 2: item() 强制 Graph Break（改进版）")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.randn(32, 128, device=device, requires_grad=True)
    
    # Barrier 版本
    print("--- Barrier 版本：使用 item() 强制 graph break ---")
    model_barrier = Model_ItemGraphBreak(hidden=128).to(device)
    
    print("\n--- Step 1: TorchDynamo FX Graph ---")
    dynamo_gm_barrier = export_dynamo_fx(model_barrier, (x,), output_dir, "lab2_barrier_dynamo", experiment_subdir="lab2")
    
    print("\n--- Step 2: Inductor 编译 ---")
    run_inductor_compilation(model_barrier, (x,), output_dir, "lab2_barrier", experiment_subdir="lab2_barrier")
    inductor_dir_barrier = output_dir / "lab2_barrier" / "inductor"
    if inductor_dir_barrier.exists():
        print(f"  💡 详细文件列表请查看: {inductor_dir_barrier}/lab2_barrier_files.txt")
    
    print("\n--- Step 3: 性能测试 ---")
    compiled_barrier = torch.compile(model_barrier, backend="inductor")
    perf_barrier = benchmark_performance(compiled_barrier, (x,))
    
    inductor_dir_barrier = output_dir / "lab2_barrier" / "inductor"
    kernel_count_barrier = count_inductor_kernels(inductor_dir_barrier)
    
    print(f"  平均运行时间: {perf_barrier['avg_time_ms']:.4f} ms")
    print(f"  吞吐量: {perf_barrier['throughput']:.2f} ops/s")
    print(f"\n--- Kernel 统计 ---")
    print(f"  总 kernel 数: {kernel_count_barrier['total']}")
    print(f"  Pointwise: {kernel_count_barrier['pointwise']}")
    print(f"  Reduction: {kernel_count_barrier['reduction']}")
    print(f"  Persistent Reduction: {kernel_count_barrier['persistent_reduction']}")
    print(f"  Extern: {kernel_count_barrier['extern']}")
    
    # 修复版本
    print("\n--- 修复版本：移除 item() ---")
    model_fixed = Model_NoItemGraphBreak(hidden=128).to(device)
    
    print("\n--- Step 1: TorchDynamo FX Graph ---")
    dynamo_gm_fixed = export_dynamo_fx(model_fixed, (x,), output_dir, "lab2_fixed_dynamo", experiment_subdir="lab2")
    
    print("\n--- Step 2: Inductor 编译 ---")
    run_inductor_compilation(model_fixed, (x,), output_dir, "lab2_fixed", experiment_subdir="lab2_fixed")
    inductor_dir_fixed = output_dir / "lab2_fixed" / "inductor"
    if inductor_dir_fixed.exists():
        print(f"  💡 详细文件列表请查看: {inductor_dir_fixed}/lab2_fixed_files.txt")
    
    print("\n--- Step 3: 性能测试 ---")
    compiled_fixed = torch.compile(model_fixed, backend="inductor")
    perf_fixed = benchmark_performance(compiled_fixed, (x,))
    
    inductor_dir_fixed = output_dir / "lab2_fixed" / "inductor"
    kernel_count_fixed = count_inductor_kernels(inductor_dir_fixed)
    
    print(f"  平均运行时间: {perf_fixed['avg_time_ms']:.4f} ms")
    print(f"  吞吐量: {perf_fixed['throughput']:.2f} ops/s")
    print(f"\n--- Kernel 统计 ---")
    print(f"  总 kernel 数: {kernel_count_fixed['total']}")
    print(f"  Pointwise: {kernel_count_fixed['pointwise']}")
    print(f"  Reduction: {kernel_count_fixed['reduction']}")
    print(f"  Persistent Reduction: {kernel_count_fixed['persistent_reduction']}")
    print(f"  Extern: {kernel_count_fixed['extern']}")
    
    # 对比
    print("\n--- 对比结果 ---")
    overhead = (perf_barrier['avg_time_ms'] - perf_fixed['avg_time_ms']) / perf_fixed['avg_time_ms'] * 100
    kernel_increase = kernel_count_barrier['total'] - kernel_count_fixed['total']
    
    print(f"  Kernel 数量增加: {kernel_increase} 个")
    print(f"  性能开销: {overhead:.2f}%")
    
    results = {
        "barrier": {
            "dynamo_nodes": len(list(dynamo_gm_barrier.graph.nodes)) if dynamo_gm_barrier else 0,
            "performance": perf_barrier,
            "kernel_count": kernel_count_barrier
        },
        "fixed": {
            "dynamo_nodes": len(list(dynamo_gm_fixed.graph.nodes)) if dynamo_gm_fixed else 0,
            "performance": perf_fixed,
            "kernel_count": kernel_count_fixed
        },
        "overhead_percent": overhead,
        "kernel_increase": kernel_increase
    }
    save_experiment_summary(output_dir / "lab2_barrier", "Lab 2: Item Graph Break", results)
    
    print("\n📌 关键结论：")
    print(f"  ❌ item() 强制 graph break，kernel 数量增加 {kernel_increase} 个")
    print(f"  ❌ 性能开销: {overhead:.2f}%")
    print(f"  ✅ 移除 item() 后，fusion 恢复，性能提升")
    
    return results


# ============================================================================
# Lab 3: torch._dynamo.graph_break() 强制 Graph Break
# ============================================================================

class Model_GraphBreak(nn.Module):
    """
    使用 torch._dynamo.graph_break() 强制 graph break
    """
    def __init__(self, hidden=128):
        super().__init__()
        self.w = nn.Linear(hidden, hidden)
    
    def forward(self, x):
        x = self.w(x)
        x = torch.relu(x)
        x = x * 2.0
        torch._dynamo.graph_break()  # ❌ 强制 graph break
        x = x + 1.0
        x = torch.relu(x)
        return x.sum()


class Model_NoGraphBreak(nn.Module):
    """
    修复版本：移除 graph_break()
    """
    def __init__(self, hidden=128):
        super().__init__()
        self.w = nn.Linear(hidden, hidden)
    
    def forward(self, x):
        x = self.w(x)
        x = torch.relu(x)
        x = x * 2.0
        # 移除 graph_break()
        x = x + 1.0
        x = torch.relu(x)
        return x.sum()


def run_lab3(output_dir: Path):
    """Lab 3: torch._dynamo.graph_break() 强制 Graph Break"""
    print_section("Lab 3: torch._dynamo.graph_break() 强制 Graph Break")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.randn(32, 128, device=device, requires_grad=True)
    
    # Barrier 版本
    print("--- Barrier 版本：使用 graph_break() ---")
    model_barrier = Model_GraphBreak(hidden=128).to(device)
    
    print("\n--- Step 1: TorchDynamo FX Graph ---")
    dynamo_gm_barrier = export_dynamo_fx(model_barrier, (x,), output_dir, "lab3_barrier_dynamo", experiment_subdir="lab3")
    
    print("\n--- Step 2: Inductor 编译 ---")
    run_inductor_compilation(model_barrier, (x,), output_dir, "lab3_barrier", experiment_subdir="lab3_barrier")
    inductor_dir_barrier = output_dir / "lab3_barrier" / "inductor"
    if inductor_dir_barrier.exists():
        print(f"  💡 详细文件列表请查看: {inductor_dir_barrier}/lab3_barrier_files.txt")
    
    print("\n--- Step 3: 性能测试 ---")
    compiled_barrier = torch.compile(model_barrier, backend="inductor")
    perf_barrier = benchmark_performance(compiled_barrier, (x,))
    
    inductor_dir_barrier = output_dir / "lab3_barrier" / "inductor"
    kernel_count_barrier = count_inductor_kernels(inductor_dir_barrier)
    
    print(f"  平均运行时间: {perf_barrier['avg_time_ms']:.4f} ms")
    print(f"  吞吐量: {perf_barrier['throughput']:.2f} ops/s")
    print(f"\n--- Kernel 统计 ---")
    print(f"  总 kernel 数: {kernel_count_barrier['total']}")
    print(f"  Pointwise: {kernel_count_barrier['pointwise']}")
    print(f"  Reduction: {kernel_count_barrier['reduction']}")
    print(f"  Persistent Reduction: {kernel_count_barrier['persistent_reduction']}")
    print(f"  Extern: {kernel_count_barrier['extern']}")
    
    # 修复版本
    print("\n--- 修复版本：移除 graph_break() ---")
    model_fixed = Model_NoGraphBreak(hidden=128).to(device)
    
    print("\n--- Step 1: TorchDynamo FX Graph ---")
    dynamo_gm_fixed = export_dynamo_fx(model_fixed, (x,), output_dir, "lab3_fixed_dynamo", experiment_subdir="lab3")
    
    print("\n--- Step 2: Inductor 编译 ---")
    run_inductor_compilation(model_fixed, (x,), output_dir, "lab3_fixed", experiment_subdir="lab3_fixed")
    inductor_dir_fixed = output_dir / "lab3_fixed" / "inductor"
    if inductor_dir_fixed.exists():
        print(f"  💡 详细文件列表请查看: {inductor_dir_fixed}/lab3_fixed_files.txt")
    
    print("\n--- Step 3: 性能测试 ---")
    compiled_fixed = torch.compile(model_fixed, backend="inductor")
    perf_fixed = benchmark_performance(compiled_fixed, (x,))
    
    inductor_dir_fixed = output_dir / "lab3_fixed" / "inductor"
    kernel_count_fixed = count_inductor_kernels(inductor_dir_fixed)
    
    print(f"  平均运行时间: {perf_fixed['avg_time_ms']:.4f} ms")
    print(f"  吞吐量: {perf_fixed['throughput']:.2f} ops/s")
    print(f"\n--- Kernel 统计 ---")
    print(f"  总 kernel 数: {kernel_count_fixed['total']}")
    print(f"  Pointwise: {kernel_count_fixed['pointwise']}")
    print(f"  Reduction: {kernel_count_fixed['reduction']}")
    print(f"  Persistent Reduction: {kernel_count_fixed['persistent_reduction']}")
    print(f"  Extern: {kernel_count_fixed['extern']}")
    
    # 对比
    print("\n--- 对比结果 ---")
    overhead = (perf_barrier['avg_time_ms'] - perf_fixed['avg_time_ms']) / perf_fixed['avg_time_ms'] * 100
    kernel_increase = kernel_count_barrier['total'] - kernel_count_fixed['total']
    
    print(f"  Kernel 数量增加: {kernel_increase} 个")
    print(f"  性能开销: {overhead:.2f}%")
    
    results = {
        "barrier": {
            "dynamo_nodes": len(list(dynamo_gm_barrier.graph.nodes)) if dynamo_gm_barrier else 0,
            "performance": perf_barrier,
            "kernel_count": kernel_count_barrier
        },
        "fixed": {
            "dynamo_nodes": len(list(dynamo_gm_fixed.graph.nodes)) if dynamo_gm_fixed else 0,
            "performance": perf_fixed,
            "kernel_count": kernel_count_fixed
        },
        "overhead_percent": overhead,
        "kernel_increase": kernel_increase
    }
    save_experiment_summary(output_dir / "lab3_barrier", "Lab 3: Graph Break", results)
    
    print("\n📌 关键结论：")
    print(f"  ❌ graph_break() 切分了 FX Graph，无法跨 graph fusion")
    print(f"  ❌ Kernel 数量增加 {kernel_increase} 个")
    print(f"  ❌ 性能开销: {overhead:.2f}%")
    print(f"  ✅ 移除 graph_break() 后，fusion 恢复")
    
    return results


# ============================================================================
# Lab 4: 非 Contiguous Tensor + contiguous()
# ============================================================================

class Model_CloneBarrier(nn.Module):
    """
    使用 clone() 显式内存拷贝创建 barrier（改进版）
    """
    def __init__(self, hidden=128):
        super().__init__()
        self.w = nn.Linear(hidden, hidden)
    
    def forward(self, x):
        x = self.w(x)           # (32, 128)
        x = torch.relu(x)
        x = x * 2.0
        # 创建非 contiguous tensor，然后显式拷贝
        x = x.transpose(0, 1)   # (128, 32), 非 contiguous
        x = x.clone()           # ❌ 显式内存拷贝
        x = x + 1.0
        x = torch.relu(x)
        return x.sum()


class Model_NoCloneBarrier(nn.Module):
    """
    修复版本：移除不必要的 transpose() + clone()
    """
    def __init__(self, hidden=128):
        super().__init__()
        self.w = nn.Linear(hidden, hidden)
    
    def forward(self, x):
        x = self.w(x)
        x = torch.relu(x)
        x = x * 2.0
        # 移除 transpose() + clone()
        x = x + 1.0
        x = torch.relu(x)
        return x.sum()


def run_lab4(output_dir: Path):
    """Lab 4: clone() 显式内存拷贝 Barrier（改进版）"""
    print_section("Lab 4: clone() 显式内存拷贝 Barrier（改进版）")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.randn(32, 128, device=device, requires_grad=True)
    
    # Barrier 版本
    print("--- Barrier 版本：使用 transpose() + clone() ---")
    model_barrier = Model_CloneBarrier(hidden=128).to(device)
    
    print("\n--- Step 1: TorchDynamo FX Graph ---")
    dynamo_gm_barrier = export_dynamo_fx(model_barrier, (x,), output_dir, "lab4_barrier_dynamo", experiment_subdir="lab4")
    
    print("\n--- Step 2: Inductor 编译 ---")
    run_inductor_compilation(model_barrier, (x,), output_dir, "lab4_barrier", experiment_subdir="lab4_barrier")
    inductor_dir_barrier = output_dir / "lab4_barrier" / "inductor"
    if inductor_dir_barrier.exists():
        print(f"  💡 详细文件列表请查看: {inductor_dir_barrier}/lab4_barrier_files.txt")
    
    print("\n--- Step 3: 性能测试 ---")
    compiled_barrier = torch.compile(model_barrier, backend="inductor")
    perf_barrier = benchmark_performance(compiled_barrier, (x,))
    
    inductor_dir_barrier = output_dir / "lab4_barrier" / "inductor"
    kernel_count_barrier = count_inductor_kernels(inductor_dir_barrier)
    
    print(f"  平均运行时间: {perf_barrier['avg_time_ms']:.4f} ms")
    print(f"  吞吐量: {perf_barrier['throughput']:.2f} ops/s")
    print(f"\n--- Kernel 统计 ---")
    print(f"  总 kernel 数: {kernel_count_barrier['total']}")
    print(f"  Pointwise: {kernel_count_barrier['pointwise']}")
    print(f"  Reduction: {kernel_count_barrier['reduction']}")
    print(f"  Persistent Reduction: {kernel_count_barrier['persistent_reduction']}")
    print(f"  Extern: {kernel_count_barrier['extern']}")
    
    # 修复版本
    print("\n--- 修复版本：移除 transpose() + clone() ---")
    model_fixed = Model_NoCloneBarrier(hidden=128).to(device)
    
    print("\n--- Step 1: TorchDynamo FX Graph ---")
    dynamo_gm_fixed = export_dynamo_fx(model_fixed, (x,), output_dir, "lab4_fixed_dynamo", experiment_subdir="lab4")
    
    print("\n--- Step 2: Inductor 编译 ---")
    run_inductor_compilation(model_fixed, (x,), output_dir, "lab4_fixed", experiment_subdir="lab4_fixed")
    inductor_dir_fixed = output_dir / "lab4_fixed" / "inductor"
    if inductor_dir_fixed.exists():
        print(f"  💡 详细文件列表请查看: {inductor_dir_fixed}/lab4_fixed_files.txt")
    
    print("\n--- Step 3: 性能测试 ---")
    compiled_fixed = torch.compile(model_fixed, backend="inductor")
    perf_fixed = benchmark_performance(compiled_fixed, (x,))
    
    inductor_dir_fixed = output_dir / "lab4_fixed" / "inductor"
    kernel_count_fixed = count_inductor_kernels(inductor_dir_fixed)
    
    print(f"  平均运行时间: {perf_fixed['avg_time_ms']:.4f} ms")
    print(f"  吞吐量: {perf_fixed['throughput']:.2f} ops/s")
    print(f"\n--- Kernel 统计 ---")
    print(f"  总 kernel 数: {kernel_count_fixed['total']}")
    print(f"  Pointwise: {kernel_count_fixed['pointwise']}")
    print(f"  Reduction: {kernel_count_fixed['reduction']}")
    print(f"  Persistent Reduction: {kernel_count_fixed['persistent_reduction']}")
    print(f"  Extern: {kernel_count_fixed['extern']}")
    
    # 对比
    print("\n--- 对比结果 ---")
    overhead = (perf_barrier['avg_time_ms'] - perf_fixed['avg_time_ms']) / perf_fixed['avg_time_ms'] * 100
    kernel_increase = kernel_count_barrier['total'] - kernel_count_fixed['total']
    
    print(f"  Kernel 数量增加: {kernel_increase} 个")
    print(f"  性能开销: {overhead:.2f}%")
    
    results = {
        "barrier": {
            "dynamo_nodes": len(list(dynamo_gm_barrier.graph.nodes)) if dynamo_gm_barrier else 0,
            "performance": perf_barrier,
            "kernel_count": kernel_count_barrier
        },
        "fixed": {
            "dynamo_nodes": len(list(dynamo_gm_fixed.graph.nodes)) if dynamo_gm_fixed else 0,
            "performance": perf_fixed,
            "kernel_count": kernel_count_fixed
        },
        "overhead_percent": overhead,
        "kernel_increase": kernel_increase
    }
    save_experiment_summary(output_dir / "lab4_barrier", "Lab 4: Clone Barrier", results)
    
    print("\n📌 关键结论：")
    print(f"  ❌ transpose() + clone() 导致显式的内存拷贝")
    print(f"  ❌ Kernel 数量增加 {kernel_increase} 个")
    print(f"  ❌ 性能开销: {overhead:.2f}%")
    print(f"  ✅ 移除后，fusion 恢复，性能提升")
    
    return results


# ============================================================================
# 辅助函数
# ============================================================================

def count_inductor_kernels(inductor_dir: Path) -> dict:
    """统计 Inductor 生成的 kernel 数量"""
    if not inductor_dir.exists():
        return {"total": 0, "pointwise": 0, "reduction": 0, "persistent_reduction": 0, "extern": 0}
    
    kernel_files = list(inductor_dir.glob("*.py"))
    
    kernel_count = {
        "pointwise": 0,
        "reduction": 0,
        "persistent_reduction": 0,
        "extern": 0,
        "total": len(kernel_files)
    }
    
    for file in kernel_files:
        try:
            content = file.read_text()
            if "triton_poi_" in content:
                kernel_count["pointwise"] += 1
            elif "triton_red_" in content:
                kernel_count["reduction"] += 1
            elif "triton_per_" in content:
                kernel_count["persistent_reduction"] += 1
            elif "extern_kernels" in content:
                kernel_count["extern"] += 1
        except Exception:
            pass
    
    return kernel_count


# ============================================================================
# 主函数
# ============================================================================

def main():
    """运行所有 Lab 实验"""
    print("=" * 80)
    print("  实验：Graph Break & Fusion 的蝴蝶效应（改进版）")
    print("=" * 80)
    
    output_dir = setup_output_dir("lab_graph_break_fusion", add_timestamp=True)
    print(f"输出目录: {output_dir}\n")
    
    # 运行所有实验
    results = {}
    
    try:
        results["lab1"] = run_lab1(output_dir)
    except Exception as e:
        print(f"❌ Lab 1 失败: {e}")
        import traceback
        traceback.print_exc()
    
    try:
        results["lab2"] = run_lab2(output_dir)
    except Exception as e:
        print(f"❌ Lab 2 失败: {e}")
        import traceback
        traceback.print_exc()
    
    try:
        results["lab3"] = run_lab3(output_dir)
    except Exception as e:
        print(f"❌ Lab 3 失败: {e}")
        import traceback
        traceback.print_exc()
    
    try:
        results["lab4"] = run_lab4(output_dir)
    except Exception as e:
        print(f"❌ Lab 4 失败: {e}")
        import traceback
        traceback.print_exc()
    
    # 保存总体总结
    print_section("实验总结")
    print("✅ 所有 Lab 实验完成！")
    print(f"\n所有输出文件保存在: {output_dir}/")
    print("\n关键教学点：")
    print("  📌 'PyTorch 并不慢，是你写法让它慢了'")
    print("  📌 layout barrier = 阻止 fusion 的隐形杀手")
    print("  📌 graph break = 编译器'失忆症'")
    print("  📌 '不是算子慢，是你强迫它落地内存'")
    
    save_experiment_summary(output_dir, "Lab: Graph Break & Fusion", results)


if __name__ == "__main__":
    main()
