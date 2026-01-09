"""
融合 Softmax
=============

在本教程中，您将编写一个融合的 softmax 操作，对于特定类型的矩阵（那些行可以放入 GPU SRAM 的矩阵），
它比 PyTorch 的原生操作快得多。

通过本教程，您将学习：

* 内核融合对带宽受限操作的好处。
* Triton 中的归约操作符。

"""

# %%
# 动机
# -----------
# 
# 用于逐元素加法的自定义 GPU 内核在教育上很有价值，但在实践中不会走得太远。
# 让我们考虑一个简单的（数值稳定的）softmax 操作：

import torch

import triton
import triton.language as tl
from triton.runtime import driver

DEVICE = triton.runtime.driver.active.get_active_torch_device()


@torch.no_grad()
def naive_softmax(x):
    """使用原生 PyTorch 计算 X 的行级 softmax

    我们减去最大元素以避免溢出。Softmax 对这个偏移是不变的。
    
    注意：使用 @torch.no_grad() 装饰器以减少内存占用。
    """
    # 读取 MN 个元素；写入 M 个元素
    x_max = x.max(dim=1)[0]
    # 读取 MN + M 个元素；写入 MN 个元素
    z = x - x_max[:, None]
    # 读取 MN 个元素；写入 MN 个元素
    numerator = torch.exp(z)
    # 读取 MN 个元素；写入 M 个元素
    denominator = numerator.sum(dim=1)
    # 读取 MN + M 个元素；写入 MN 个元素
    ret = numerator / denominator[:, None]
    # 总计：读取 5MN + 2M 个元素；写入 3MN + 2M 个元素
    return ret


# %%
# 当在 PyTorch 中朴素实现时，对于 :math:`x \in R^{M \times N}` 计算 :code:`y = naive_softmax(x)`
# 需要从 DRAM 读取 :math:`5MN + 2M` 个元素并写回 :math:`3MN + 2M` 个元素。
# 这显然是浪费的；我们更希望有一个自定义的"融合"内核，只读取 X 一次并在片上完成所有必要的计算。
# 这样做只需要读取和写回 :math:`MN` 字节，因此我们可以预期理论加速约为 4 倍（即 :math:`(8MN + 4M) / 2MN`）。
# `torch.jit.script` 标志旨在自动执行这种"内核融合"，但正如我们稍后将看到的，它仍然远非理想。

# %%
# 计算内核
# --------------
#
# 我们的 softmax 内核工作如下：每个程序加载输入矩阵 X 的一组行（按程序数量步进），
# 对其进行归一化并将结果写回输出 Y。
#
# 请注意，Triton 的一个重要限制是每个块必须具有 2 的幂次方个元素，因此如果我们要处理任何可能的输入形状，
# 我们需要在内部"填充"每一行并适当地保护内存操作：


@triton.jit
def softmax_kernel(output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE: tl.constexpr,
                   num_stages: tl.constexpr):
    """Softmax 内核
    
    参数:
        output_ptr: 输出矩阵指针
        input_ptr: 输入矩阵指针
        input_row_stride: 输入矩阵的行步长
        output_row_stride: 输出矩阵的行步长
        n_rows: 行数
        n_cols: 列数
        BLOCK_SIZE: 块大小（编译时常量）
        num_stages: 软件流水线阶段数（编译时常量）
    """
    # 程序的起始行
    row_start = tl.program_id(0)
    row_step = tl.num_programs(0)
    for row_idx in tl.range(row_start, n_rows, row_step, num_stages=num_stages):
        # 步长表示我们需要增加多少指针来前进 1 行
        row_start_ptr = input_ptr + row_idx * input_row_stride
        # 块大小是大于 n_cols 的下一个 2 的幂，因此我们可以将每一行放入单个块中
        col_offsets = tl.arange(0, BLOCK_SIZE)
        input_ptrs = row_start_ptr + col_offsets
        # 将行加载到 SRAM，使用掩码因为 BLOCK_SIZE 可能 > n_cols
        mask = col_offsets < n_cols
        row = tl.load(input_ptrs, mask=mask, other=-float('inf'))
        # 减去最大值以保持数值稳定性
        row_minus_max = row - tl.max(row, axis=0)
        # 请注意，Triton 中的指数运算快速但近似（即，考虑 CUDA 中的 __expf）
        numerator = tl.exp(row_minus_max)
        denominator = tl.sum(numerator, axis=0)
        softmax_output = numerator / denominator
        # 将输出写回 DRAM
        output_row_start_ptr = output_ptr + row_idx * output_row_stride
        output_ptrs = output_row_start_ptr + col_offsets
        tl.store(output_ptrs, softmax_output, mask=mask)


# %%
# 参数配置
# --------------
# 提供两套参数配置：原版和 Quadro T1000 版本（限制显存使用在 3GB 以内）

# 原版配置（适用于高性能 GPU，如 RTX 5060）
CONFIG_ORIGINAL = {
    'test_shape': (1823, 781),  # 测试矩阵形状
    'benchmark_M': 4096,  # 基准测试的行数
    'benchmark_N_range': [128 * i for i in range(2, 100)],  # 基准测试的列数范围
    'num_warps': 8,  # Warp 数量
    'num_stages_threshold': 200000,  # 共享内存阈值（字节），超过此值使用更多阶段
}

# Quadro T1000 配置（限制显存使用在 3GB 以内）
CONFIG_T1000 = {
    'test_shape': (512, 256),  # 较小的测试矩阵形状
    'benchmark_M': 1024,  # 较小的基准测试行数
    'benchmark_N_range': [128 * i for i in range(2, 20)],  # 较小的列数范围（最多约 2.5K 列）
    'num_warps': 4,  # 较少的 Warp 数量以降低寄存器使用
    'num_stages_threshold': 200000,  # 共享内存阈值
}

# 导入 GPU 信息模块
try:
    import sys
    import os
    # 添加 gpu 目录到路径
    gpu_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'gpu')
    if gpu_dir not in sys.path:
        sys.path.insert(0, gpu_dir)
    from gpu_info import get_gpu_info, print_gpu_info, get_total_memory_gb
except ImportError:
    print("警告: 无法导入 gpu_info 模块")
    # 提供简单的回退实现
    def get_gpu_info(device_index=0):
        return {'available': False, 'error': 'gpu_info module not found'}
    def print_gpu_info(device_index=0):
        print("GPU 信息不可用")
    def get_total_memory_gb(device_index=0):
        return 0.0


# 根据 GPU 显存大小自动选择配置
def get_config():
    """根据 GPU 显存大小自动选择配置"""
    # 首先显示显卡信息
    print_gpu_info(DEVICE.index)
    
    # 使用 GPU 信息模块获取显存
    total_memory_gb = get_total_memory_gb(DEVICE.index)
    total_memory = int(total_memory_gb * 1024 * 1024 * 1024)
    
    # 如果获取失败，使用默认值
    if total_memory == 0:
        print("警告: 无法获取显存信息，使用默认配置（原版）")
        return CONFIG_ORIGINAL
    
    # 如果显存小于 4GB，使用 T1000 配置
    if total_memory < 4 * 1024 * 1024 * 1024:
        print(f"检测到显存为 {total_memory_gb:.2f} GB，使用 Quadro T1000 配置")
        return CONFIG_T1000
    else:
        print(f"检测到显存为 {total_memory_gb:.2f} GB，使用原版配置")
        return CONFIG_ORIGINAL

# 获取当前配置
CONFIG = get_config()

# %%
# 我们可以创建一个辅助函数，为任何给定的输入张量排队内核及其（元）参数。

# 使用 gpu_info 模块获取 GPU 属性
try:
    from gpu_info import get_gpu_properties
except ImportError:
    # 回退实现
    def get_gpu_properties(device_index=0):
        return {}
gpu_props = get_gpu_properties(DEVICE.index)
NUM_SM = gpu_props.get("NUM_SM", 0)
NUM_REGS = gpu_props.get("NUM_REGS", 0)
SIZE_SMEM = gpu_props.get("SIZE_SMEM", 0)
WARP_SIZE = gpu_props.get("WARP_SIZE", 32)
L2_CACHE_SIZE = gpu_props.get("L2_CACHE_SIZE", 0)
target = triton.runtime.driver.active.get_current_target()
kernels = {}


def print_kernel_info(kernel, n_regs, size_smem, num_warps, num_stages, BLOCK_SIZE, occupancy, num_programs):
    """打印内核编译信息"""
    print("\n" + "="*60)
    print("内核编译信息")
    print("="*60)
    print(f"块大小 (BLOCK_SIZE): {BLOCK_SIZE}")
    print(f"Warp 数量 (num_warps): {num_warps}")
    print(f"软件流水线阶段数 (num_stages): {num_stages}")
    print(f"每个线程的寄存器数 (n_regs): {n_regs}")
    print(f"共享内存使用量 (size_smem): {size_smem} 字节 ({size_smem / 1024:.2f} KB)")
    print(f"占用率 (occupancy): {occupancy}")
    print(f"程序实例数 (num_programs): {num_programs}")
    print(f"每个 SM 的最大寄存器数: {NUM_REGS}")
    print(f"每个 SM 的最大共享内存: {SIZE_SMEM} 字节 ({SIZE_SMEM / 1024:.2f} KB)")
    print(f"SM 数量: {NUM_SM}")
    print(f"Warp 大小: {WARP_SIZE}")
    if L2_CACHE_SIZE > 0:
        print(f"L2 缓存大小: {L2_CACHE_SIZE} 字节 ({L2_CACHE_SIZE / (1024**2):.2f} MB)")
    
    # 计算资源使用率
    regs_per_block = n_regs * WARP_SIZE * num_warps
    reg_usage_ratio = regs_per_block / NUM_REGS if NUM_REGS > 0 else 0
    smem_usage_ratio = size_smem / SIZE_SMEM if SIZE_SMEM > 0 else 0
    
    print(f"\n资源使用情况:")
    print(f"  每个线程块的寄存器数: {regs_per_block}")
    print(f"  寄存器使用率: {reg_usage_ratio * 100:.2f}%")
    print(f"  共享内存使用率: {smem_usage_ratio * 100:.2f}%")
    print("="*60 + "\n")


def softmax(x, print_info=True):
    """计算 softmax
    
    参数:
        x: 输入张量
        print_info: 是否打印内核编译信息
    """
    n_rows, n_cols = x.shape

    # 每个循环迭代的块大小是大于 x 列数的下一个 2 的幂
    BLOCK_SIZE = triton.next_power_of_2(n_cols)

    # 我们可以使用的另一个技巧是通过增加每个行分布的 warp 数量（`num_warps`）
    # 来要求编译器使用更多线程。
    # 您将在下一个教程中看到如何以更自然的方式自动调整此值，这样您就不必自己提出手动启发式方法。
    num_warps = CONFIG['num_warps']

    # 软件流水线阶段数
    num_stages = 4 if SIZE_SMEM > CONFIG['num_stages_threshold'] else 2

    # 分配输出
    y = torch.empty_like(x)

    # 预编译内核以获取寄存器使用情况并计算线程占用率
    kernel = softmax_kernel.warmup(y, x, x.stride(0), y.stride(0), n_rows, n_cols, BLOCK_SIZE=BLOCK_SIZE,
                                   num_stages=num_stages, num_warps=num_warps, grid=(1, ))
    kernel._init_handles()
    n_regs = kernel.n_regs
    size_smem = kernel.metadata.shared
    
    # 计算占用率（CUDA）
    occupancy = NUM_REGS // (n_regs * WARP_SIZE * num_warps)
    occupancy = min(occupancy, SIZE_SMEM // size_smem)
    num_programs = NUM_SM * occupancy

    num_programs = min(num_programs, n_rows)

    # 打印内核编译信息
    if print_info:
        print_kernel_info(kernel, n_regs, size_smem, num_warps, num_stages, BLOCK_SIZE, occupancy, num_programs)

    # 创建多个持久程序
    kernel[(num_programs, 1, 1)](y, x, x.stride(0), y.stride(0), n_rows, n_cols, BLOCK_SIZE, num_stages)
    return y


# %%
# 单元测试
# ---------

# %%
# 我们确保在具有不规则行数和列数的矩阵上测试我们的内核。
# 这将允许我们验证我们的填充机制是否有效。

torch.manual_seed(0)
test_shape = CONFIG['test_shape']
x = torch.randn(*test_shape, device=DEVICE)
print(f"\n测试矩阵形状: {x.shape}")
y_triton = softmax(x, print_info=True)
y_torch = torch.softmax(x, axis=1)
assert torch.allclose(y_triton, y_torch), (y_triton, y_torch)
print("✅ 测试通过：Triton 和 Torch 结果匹配")

# %%
# 正如预期的那样，结果是相同的。

# %%
# 基准测试
# ---------
#
# 这里我们将根据输入矩阵的列数对操作进行基准测试——假设有 4096 行。
# 然后我们将比较其性能与 (1) :code:`torch.softmax` 和 (2) 上面定义的 :code:`naive_softmax`。


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=['N'],  # 用作图 x 轴的参数名称
        x_vals=CONFIG['benchmark_N_range'],  # `x_name` 的不同可能值
        line_arg='provider',  # 其值对应于图中不同行的参数名称
        line_vals=['triton', 'torch', 'naive_softmax'],  # `line_arg` 的可能值
        line_names=["Triton", "Torch", "Naive Softmax"],  # 行的标签名称
        styles=[('blue', '-'), ('green', '-'), ('red', '-')],  # 行样式
        ylabel="GB/s",  # y 轴的标签名称
        plot_name="softmax-performance",  # 图的名称。也用作保存图的文件名。
        args={'M': CONFIG['benchmark_M']},  # 不在 `x_names` 和 `y_name` 中的函数参数值
    ))
def benchmark(M, N, provider):
    """基准测试函数，包含显式内存管理以避免主机内存占用"""
    # 创建输入张量
    x = torch.randn(M, N, device=DEVICE, dtype=torch.float32)
    
    # 设置 CUDA 流（如果使用 CUDA）
    stream = None
    if DEVICE.type == 'cuda':
        stream = torch.cuda.Stream()
        torch.cuda.set_stream(stream)
    
    # 使用 torch.no_grad() 减少内存占用
    # 注意：softmax 函数不会修改输入张量，所以不需要 clone()
    with torch.no_grad():
        if provider == 'torch':
            ms = triton.testing.do_bench(lambda: torch.softmax(x, axis=-1))
        elif provider == 'triton':
            ms = triton.testing.do_bench(lambda: softmax(x, print_info=False))
        elif provider == 'naive_softmax':
            ms = triton.testing.do_bench(lambda: naive_softmax(x))
        else:
            raise ValueError(f"Unknown provider: {provider}")
    
    # 显式释放输入张量
    del x
    
    # 清理 GPU 缓存（仅在 CUDA 设备上）
    if DEVICE.type == 'cuda':
        torch.cuda.empty_cache()
        # 同步以确保内存释放完成
        torch.cuda.synchronize()
    
    # 计算性能指标
    gbps = lambda ms: 2 * M * N * 4 * 1e-9 / (ms * 1e-3)  # float32 = 4 bytes
    return gbps(ms)


benchmark.run(show_plots=True, print_data=True)

# %%
# 在上面的图中，我们可以看到：
#  - Triton 比 Torch JIT 快 4 倍。这证实了我们的怀疑，即 Torch JIT 在这里没有进行任何融合。
#  - Triton 明显快于 :code:`torch.softmax`——此外，它更容易阅读、理解和维护。
#    但请注意，PyTorch `softmax` 操作更通用，可以在任何形状的张量上工作。
