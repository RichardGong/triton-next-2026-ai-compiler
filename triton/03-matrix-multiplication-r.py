"""
矩阵乘法
=====================
在本教程中，您将编写一个非常简短的高性能 FP16 矩阵乘法内核，其性能与 cuBLAS 相当。

您将特别学习：

* 块级矩阵乘法。

* 多维指针算术。

* 程序重新排序以提高 L2 缓存命中率。

* 自动性能调优。

"""

# %%
# 动机
# -----------
#
# 矩阵乘法是大多数现代高性能计算系统的关键构建块。
# 它们以难以优化而闻名，因此它们的实现通常由硬件供应商自己完成，作为所谓的"内核库"的一部分（例如 cuBLAS）。
# 不幸的是，这些库通常是专有的，不能轻易定制以适应现代深度学习工作负载的需求（例如，融合激活函数）。
# 在本教程中，您将学习如何使用 Triton 自己实现高效的矩阵乘法，这种方式易于定制和扩展。
#
# 粗略地说，我们将编写的内核将实现以下分块算法来将 (M, K) 矩阵乘以 (K, N) 矩阵：
#
#  .. code-block:: python
#
#    # 并行执行
#    for m in range(0, M, BLOCK_SIZE_M):
#      # 并行执行
#      for n in range(0, N, BLOCK_SIZE_N):
#        acc = zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=float32)
#        for k in range(0, K, BLOCK_SIZE_K):
#          a = A[m : m+BLOCK_SIZE_M, k : k+BLOCK_SIZE_K]
#          b = B[k : k+BLOCK_SIZE_K, n : n+BLOCK_SIZE_N]
#          acc += dot(a, b)
#        C[m : m+BLOCK_SIZE_M, n : n+BLOCK_SIZE_N] = acc
#
# 其中双重嵌套 for 循环的每次迭代都由专用的 Triton 程序实例执行。

# %%
# 计算内核
# --------------
#
# 上述算法实际上在 Triton 中相当容易实现。
# 主要困难来自计算必须在内部循环中读取的 :code:`A` 和 :code:`B` 块的内存位置。为此，我们需要
# 多维指针算术。
#
# 指针算术
# ~~~~~~~~~~~~~~~~~~~
#
# 对于行主序 2D 张量 :code:`X`，:code:`X[i, j]` 的内存位置由
# :code:`&X[i, j] = X + i*stride_xi + j*stride_xj` 给出。
# 因此，:code:`A[m : m+BLOCK_SIZE_M, k:k+BLOCK_SIZE_K]` 和
# :code:`B[k : k+BLOCK_SIZE_K, n : n+BLOCK_SIZE_N]` 的指针块可以在伪代码中定义为：
#
#  .. code-block:: python
#
#    &A[m : m+BLOCK_SIZE_M, k:k+BLOCK_SIZE_K] =  a_ptr + (m : m+BLOCK_SIZE_M)[:, None]*A.stride(0) + (k : k+BLOCK_SIZE_K)[None, :]*A.stride(1);
#    &B[k : k+BLOCK_SIZE_K, n:n+BLOCK_SIZE_N] =  b_ptr + (k : k+BLOCK_SIZE_K)[:, None]*B.stride(0) + (n : n+BLOCK_SIZE_N)[None, :]*B.stride(1);
#
# 这意味着 A 和 B 的指针块可以在 Triton 中初始化（即 :code:`k=0`），如下面的代码。
# 另请注意，我们需要一个额外的模运算来处理 :code:`M` 不是 :code:`BLOCK_SIZE_M` 的倍数或
# :code:`N` 不是 :code:`BLOCK_SIZE_N` 的倍数的情况，在这种情况下，我们可以用一些无用的值填充数据，
# 这些值不会对结果做出贡献。对于 :code:`K` 维度，我们稍后将使用掩码加载语义来处理。
#
#  .. code-block:: python
#
#    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
#    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
#    offs_k = tl.arange(0, BLOCK_SIZE_K)
#    a_ptrs = a_ptr + (offs_am[:, None]*stride_am + offs_k [None, :]*stride_ak)
#    b_ptrs = b_ptr + (offs_k [:, None]*stride_bk + offs_bn[None, :]*stride_bn)
#
# 然后在内部循环中更新如下：
#
#  .. code-block:: python
#
#    a_ptrs += BLOCK_SIZE_K * stride_ak;
#    b_ptrs += BLOCK_SIZE_K * stride_bk;
#
#
# L2 缓存优化
# ~~~~~~~~~~~~~~~~~~~~~~
#
# 如上所述，每个程序实例计算 :code:`C` 的 :code:`[BLOCK_SIZE_M, BLOCK_SIZE_N]` 块。
# 重要的是要记住，计算这些块的顺序确实很重要，因为它影响我们程序的 L2 缓存命中率，不幸的是，一个
# 简单的行主序排序
#
#  .. code-block:: Python
#
#    pid = tl.program_id(axis=0)
#    grid_n = tl.cdiv(N, BLOCK_SIZE_N)
#    pid_m = pid // grid_n
#    pid_n = pid % grid_n
#
# 只是不会成功。
#
# 一种可能的解决方案是以促进数据重用的顺序启动块。
# 这可以通过在切换到下一列之前将块"超级分组"为 :code:`GROUP_M` 行的组来完成：
#
#  .. code-block:: python
#
#    # 程序 ID
#    pid = tl.program_id(axis=0)
#    # 沿 M 轴的程序 ID 数量
#    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
#    # 沿 N 轴的程序 ID 数量
#    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
#    # 组中的程序数量
#    num_pid_in_group = GROUP_SIZE_M * num_pid_n
#    # 此程序所在的组 ID
#    group_id = pid // num_pid_in_group
#    # 组中第一个程序的行 ID
#    first_pid_m = group_id * GROUP_SIZE_M
#    # 如果 `num_pid_m` 不能被 `GROUP_SIZE_M` 整除，最后一组较小
#    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
#    # *在组内*，程序按列主序排序
#    # 程序在*启动网格*中的行 ID
#    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
#    # 程序在*启动网格*中的列 ID
#    pid_n = (pid % num_pid_in_group) // group_size_m
#
# 例如，在下面的 matmul 中，每个矩阵是 9 个块乘 9 个块，
# 我们可以看到，如果我们按行主序计算输出，我们需要将 90 个块加载到 SRAM 来计算前 9 个输出块，
# 但如果我们按分组排序执行，我们只需要加载 54 个块。
#
#   .. image:: grouped_vs_row_major_ordering.png
#
# 实际上，这可以将我们的矩阵乘法内核的性能提高
# 在某些硬件架构上超过 10\%（例如，在 A100 上从 220 到 245 TFLOPS）。
#

# %%
# 最终结果
# ------------

import torch

import triton
import triton.language as tl

DEVICE = triton.runtime.driver.active.get_active_torch_device()

# %%
# 参数配置
# --------------
# 提供两套参数配置：原版和 Quadro T1000 版本（限制显存使用在 3GB 以内）

# 原版配置（适用于高性能 GPU，如 RTX 5060）
# 降低最大测试尺寸以进一步减少内存占用
CONFIG_ORIGINAL = {
    'test_shape': (512, 512),  # 测试矩阵形状
    'benchmark_range': [128 * i for i in range(2, 25)],  # 基准测试范围（最大约 3K，降低以节省内存）
}

# Quadro T1000 配置（限制显存使用在 3GB 以内，优化运行时间）
CONFIG_T1000 = {
    'test_shape': (128, 128),  # 更小的测试矩阵形状，加快测试速度
    'benchmark_range': [128 * i for i in range(2, 9)],  # 更小的基准测试范围（最大约 1K，减少测试点以加快速度）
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


def get_autotune_config():
    """获取 CUDA 自动调优配置"""
    return [
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8}, num_stages=3,
                      num_warps=8),
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4,
                      num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4,
                      num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4,
                      num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4,
                      num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 32, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4,
                      num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 32, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=5,
                      num_warps=2),
        triton.Config({'BLOCK_SIZE_M': 32, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=5,
                      num_warps=2),
        # 适用于较大块大小的配置（对大矩阵更有效）
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 128, 'GROUP_SIZE_M': 8}, num_stages=3,
                      num_warps=8),
        triton.Config({'BLOCK_SIZE_M': 256, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 128, 'GROUP_SIZE_M': 8}, num_stages=3,
                      num_warps=8),
        triton.Config({'BLOCK_SIZE_M': 256, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 128, 'GROUP_SIZE_M': 8}, num_stages=4,
                      num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 128, 'GROUP_SIZE_M': 8}, num_stages=4,
                      num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 128, 'GROUP_SIZE_M': 8}, num_stages=4,
                      num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8}, num_stages=4,
                      num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8}, num_stages=4,
                      num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 32, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8}, num_stages=4,
                      num_warps=4)
    ]


# `triton.jit` 装饰的函数可以通过使用 `triton.autotune` 装饰器进行自动调优，它接受：
#   - 定义不同配置的 `triton.Config` 对象列表
#       元参数（例如，`BLOCK_SIZE_M`）和编译选项（例如，`num_warps`）以尝试
#   - 一个自动调优*键*，其值的变化将触发所有提供的配置的评估
@triton.autotune(
    configs=get_autotune_config(),
    key=['M', 'N', 'K'],
)
@triton.jit
def matmul_kernel(
        # 矩阵指针
        a_ptr, b_ptr, c_ptr,
        # 矩阵维度
        M, N, K,
        # 步长变量表示在特定维度中移动 1 个元素时指针需要增加多少
        # 例如，`stride_am` 是将 `a_ptr` 增加多少以获得下一行的元素（A 有 M 行）。
        stride_am, stride_ak,  #
        stride_bk, stride_bn,  #
        stride_cm, stride_cn,
        # 元参数
        BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,  #
        GROUP_SIZE_M: tl.constexpr,  #
        ACTIVATION: tl.constexpr  #
):
    """计算矩阵乘法 C = A x B 的内核。
    A 的形状为 (M, K)，B 的形状为 (K, N)，C 的形状为 (M, N)
    """
    # -----------------------------------------------------------
    # 将程序 ID `pid` 映射到它应该计算的 C 块。
    # 这是以分组排序完成的，以促进 L2 数据重用。
    # 有关详细信息，请参阅上面的 `L2 缓存优化` 部分。
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # -----------------------------------------------------------
    # 添加一些整数边界假设。
    # 这有助于指导后端中的整数分析以优化
    # 加载/存储偏移地址计算
    tl.assume(pid_m >= 0)
    tl.assume(pid_n >= 0)
    tl.assume(stride_am > 0)
    tl.assume(stride_ak > 0)
    tl.assume(stride_bn > 0)
    tl.assume(stride_bk > 0)
    tl.assume(stride_cm > 0)
    tl.assume(stride_cn > 0)

    # ----------------------------------------------------------
    # 为 A 和 B 的第一个块创建指针。
    # 当我们沿 K 方向移动并累加时，我们将推进此指针
    # `a_ptrs` 是 [BLOCK_SIZE_M, BLOCK_SIZE_K] 指针块
    # `b_ptrs` 是 [BLOCK_SIZE_K, BLOCK_SIZE_N] 指针块
    # 有关详细信息，请参阅上面的 `指针算术` 部分
    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    # -----------------------------------------------------------
    # 迭代计算 C 矩阵的一个块。
    # 我们累加到一个 `[BLOCK_SIZE_M, BLOCK_SIZE_N]` 块
    # 的 fp32 值以获得更高的精度。
    # `accumulator` 将在循环后转换回 fp16。
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        # 加载 A 和 B 的下一个块，通过检查 K 维度生成掩码。
        # 如果超出边界，将其设置为 0。
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)
        # 我们沿 K 维度累加。
        accumulator = tl.dot(a, b, accumulator)
        # 将指针推进到下一个 K 块。
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk
    # 您可以在这里融合任意激活函数
    # 当累加器仍在 FP32 中时！
    if ACTIVATION == "leaky_relu":
        accumulator = leaky_relu(accumulator)
    c = accumulator.to(tl.float16)

    # -----------------------------------------------------------
    # 使用掩码写回输出矩阵 C 的块。
    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)


# 我们可以通过将 `leaky_relu` 作为 `matmul_kernel` 中的 `ACTIVATION` 元参数提供来融合它。
@triton.jit
def leaky_relu(x):
    """Leaky ReLU 激活函数"""
    return tl.where(x >= 0, x, 0.01 * x)


# %%
# 我们可以创建一个便利的包装函数，它只接受两个输入张量，
# 并 (1) 检查任何形状约束；(2) 分配输出；(3) 启动上述内核。

def print_kernel_info(kernel, config_dict, M, N, K):
    """打印内核编译信息"""
    try:
        from gpu_info import get_gpu_properties
    except ImportError:
        # 回退实现
        def get_gpu_properties(device_index=0):
            return {}
    gpu_props = get_gpu_properties(DEVICE.index)
    NUM_REGS = gpu_props.get("NUM_REGS", 0)
    SIZE_SMEM = gpu_props.get("SIZE_SMEM", 0)
    WARP_SIZE = gpu_props.get("WARP_SIZE", 32)
    NUM_SM = gpu_props.get("NUM_SM", 0)
    L2_CACHE_SIZE = gpu_props.get("L2_CACHE_SIZE", 0)
    
    n_regs = kernel.n_regs
    size_smem = kernel.metadata.shared
    num_warps = config_dict.get('num_warps', 'N/A')
    num_stages = config_dict.get('num_stages', 'N/A')
    BLOCK_SIZE_M = config_dict.get('BLOCK_SIZE_M', 'N/A')
    BLOCK_SIZE_N = config_dict.get('BLOCK_SIZE_N', 'N/A')
    BLOCK_SIZE_K = config_dict.get('BLOCK_SIZE_K', 'N/A')
    
    print("\n" + "="*60)
    print("内核编译信息")
    print("="*60)
    print(f"矩阵维度: M={M}, N={N}, K={K}")
    print(f"块大小: BLOCK_SIZE_M={BLOCK_SIZE_M}, BLOCK_SIZE_N={BLOCK_SIZE_N}, BLOCK_SIZE_K={BLOCK_SIZE_K}")
    print(f"Warp 数量 (num_warps): {num_warps}")
    print(f"软件流水线阶段数 (num_stages): {num_stages}")
    print(f"每个线程的寄存器数 (n_regs): {n_regs}")
    print(f"共享内存使用量 (size_smem): {size_smem} 字节 ({size_smem / 1024:.2f} KB)")
    print(f"每个 SM 的最大寄存器数: {NUM_REGS}")
    print(f"每个 SM 的最大共享内存: {SIZE_SMEM} 字节 ({SIZE_SMEM / 1024:.2f} KB)")
    print(f"SM 数量: {NUM_SM}")
    print(f"Warp 大小: {WARP_SIZE}")
    if L2_CACHE_SIZE > 0:
        print(f"L2 缓存大小: {L2_CACHE_SIZE} 字节 ({L2_CACHE_SIZE / (1024**2):.2f} MB)")
    
    # 计算资源使用率
    if isinstance(num_warps, int) and isinstance(n_regs, int):
        regs_per_block = n_regs * WARP_SIZE * num_warps
        reg_usage_ratio = regs_per_block / NUM_REGS if NUM_REGS > 0 else 0
        smem_usage_ratio = size_smem / SIZE_SMEM if SIZE_SMEM > 0 else 0
        
        print(f"\n资源使用情况:")
        print(f"  每个线程块的寄存器数: {regs_per_block}")
        print(f"  寄存器使用率: {reg_usage_ratio * 100:.2f}%")
        print(f"  共享内存使用率: {smem_usage_ratio * 100:.2f}%")
    print("="*60 + "\n")


def matmul(a, b, activation="", print_info=True):
    """矩阵乘法包装函数
    
    参数:
        a: 输入矩阵 A (M, K)
        b: 输入矩阵 B (K, N)
        activation: 激活函数类型（可选）
        print_info: 是否打印内核编译信息
    """
    # 检查约束
    assert a.shape[1] == b.shape[0], "维度不兼容"
    assert a.is_contiguous(), "矩阵 A 必须是连续的"
    M, K = a.shape
    K, N = b.shape
    # 分配输出
    c = torch.empty((M, N), device=a.device, dtype=torch.float16)
    # 1D 启动内核，其中每个块获得自己的程序
    grid = lambda META: (triton.cdiv(M, META['BLOCK_SIZE_M']) * triton.cdiv(N, META['BLOCK_SIZE_N']), )
    
    # 预编译内核以获取编译信息
    # 对于自动调优的函数，先执行一次以触发编译，然后获取信息
    if print_info:
        configs = get_autotune_config()
        if configs:
            first_config = configs[0]
            # 使用 torch.no_grad() 减少内存占用
            with torch.no_grad():
                # 创建一个临时的测试输出
                test_c = torch.empty((M, N), device=a.device, dtype=torch.float16)
                # 使用第一个配置直接调用内核（不通过自动调优）
                # 注意：这里我们直接访问底层函数并使用特定配置
                test_grid = (triton.cdiv(M, first_config.kwargs['BLOCK_SIZE_M']) * 
                            triton.cdiv(N, first_config.kwargs['BLOCK_SIZE_N']), )
                
                # 对于自动调优的函数，我们需要通过特殊方式获取特定配置的编译信息
                # 使用 _get_config 方法获取特定配置的 kernel
                try:
                    # 尝试获取特定配置的 kernel 实例
                    from triton.runtime import JITFunction
                    # 直接调用一次以触发编译
                    matmul_kernel[test_grid](
                        a, b, test_c,
                        M, N, K,
                        a.stride(0), a.stride(1),
                        b.stride(0), b.stride(1),
                        test_c.stride(0), test_c.stride(1),
                        ACTIVATION=activation
                    )
                    # 获取实际使用的配置（自动调优会选择最佳配置）
                    # 由于自动调优，我们只能显示第一个配置作为参考
                    config_dict = {
                        'BLOCK_SIZE_M': first_config.kwargs.get('BLOCK_SIZE_M', 'N/A'),
                        'BLOCK_SIZE_N': first_config.kwargs.get('BLOCK_SIZE_N', 'N/A'),
                        'BLOCK_SIZE_K': first_config.kwargs.get('BLOCK_SIZE_K', 'N/A'),
                        'num_warps': first_config.num_warps,
                        'num_stages': first_config.num_stages,
                    }
                    # 注意：对于自动调优的函数，无法直接获取编译信息
                    # 这里我们只显示配置信息
                    print("\n" + "="*60)
                    print("内核配置信息（自动调优）")
                    print("="*60)
                    print(f"矩阵维度: M={M}, N={N}, K={K}")
                    print(f"配置参数（第一个配置，实际可能不同）:")
                    print(f"  BLOCK_SIZE_M={config_dict['BLOCK_SIZE_M']}, BLOCK_SIZE_N={config_dict['BLOCK_SIZE_N']}, BLOCK_SIZE_K={config_dict['BLOCK_SIZE_K']}")
                    print(f"  num_warps={config_dict['num_warps']}, num_stages={config_dict['num_stages']}")
                    print("注意：自动调优会选择最佳配置，实际使用的配置可能不同")
                    print("="*60 + "\n")
                except Exception as e:
                    # 如果获取编译信息失败，只显示配置信息
                    config_dict = {
                        'BLOCK_SIZE_M': first_config.kwargs.get('BLOCK_SIZE_M', 'N/A'),
                        'BLOCK_SIZE_N': first_config.kwargs.get('BLOCK_SIZE_N', 'N/A'),
                        'BLOCK_SIZE_K': first_config.kwargs.get('BLOCK_SIZE_K', 'N/A'),
                        'num_warps': first_config.num_warps,
                        'num_stages': first_config.num_stages,
                    }
                    print("\n" + "="*60)
                    print("内核配置信息（自动调优）")
                    print("="*60)
                    print(f"矩阵维度: M={M}, N={N}, K={K}")
                    print(f"配置参数（第一个配置，实际可能不同）:")
                    print(f"  BLOCK_SIZE_M={config_dict['BLOCK_SIZE_M']}, BLOCK_SIZE_N={config_dict['BLOCK_SIZE_N']}, BLOCK_SIZE_K={config_dict['BLOCK_SIZE_K']}")
                    print(f"  num_warps={config_dict['num_warps']}, num_stages={config_dict['num_stages']}")
                    print("注意：自动调优会选择最佳配置，实际使用的配置可能不同")
                    print("="*60 + "\n")
                finally:
                    # 及时释放临时张量
                    del test_c
                    if DEVICE.type == 'cuda':
                        torch.cuda.empty_cache()
    
    # 执行实际的内核（自动调优会选择最佳配置）
    matmul_kernel[grid](
        a, b, c,  #
        M, N, K,  #
        a.stride(0), a.stride(1),  #
        b.stride(0), b.stride(1),  #
        c.stride(0), c.stride(1),  #
        ACTIVATION=activation  #
    )
    return c


# %%
# 单元测试
# ---------
#
# 我们可以针对原生 torch 实现（即 cuBLAS）测试我们的自定义矩阵乘法操作。

torch.manual_seed(0)
test_shape = CONFIG['test_shape']
a = torch.rand((*test_shape,), device=DEVICE, dtype=torch.float16) - 0.5
b = torch.rand((test_shape[1], test_shape[1]), device=DEVICE, dtype=torch.float16) - 0.5
print(f"\n测试矩阵形状: A={a.shape}, B={b.shape}")
triton_output = matmul(a, b, print_info=True)
torch_output = torch.matmul(a, b)
print(f"triton_output_with_fp16_inputs={triton_output}")
print(f"torch_output_with_fp16_inputs={torch_output}")

if torch.allclose(triton_output, torch_output, atol=1e-2, rtol=0):
    print("✅ Triton 和 Torch 匹配")
else:
    print("❌ Triton 和 Torch 不同")

# 清理测试后的内存
del a, b, triton_output, torch_output
if DEVICE.type == 'cuda':
    torch.cuda.empty_cache()

# %%
# 基准测试
# ---------
#
# 方阵性能
# ~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# 我们现在可以将内核的性能与 cuBLAS 进行比较。这里我们专注于方阵，
# 但请随意安排此脚本以对任何其他矩阵形状进行基准测试。

ref_lib = 'cuBLAS'

# 只使用 FP16，移除 FP8 支持以简化代码并降低内存占用
configs = [
    triton.testing.Benchmark(
        x_names=["M", "N", "K"],  # 用作图 x 轴的参数名称
        x_vals=CONFIG['benchmark_range'],  # `x_name` 的不同可能值
        line_arg="provider",  # 其值对应于图中不同行的参数名称
        line_vals=[ref_lib.lower(), "triton"],  # 行的标签名称
        line_names=[ref_lib, "Triton"],  # 行样式
        styles=[("green", "-"), ("blue", "-")],
        ylabel="TFLOPS",  # y 轴的标签名称
        plot_name="matmul-performance-fp16",  # 图的名称，也用作保存图的文件名。
        args={},
    )
]


@triton.testing.perf_report(configs)
def benchmark(M, N, K, provider):
    """基准测试函数，包含显式内存管理以避免主机内存占用
    
    只使用 FP16 数据类型，移除 FP8 支持以简化代码并降低内存占用。
    """
    # 创建输入张量（FP16）
    a = torch.randn((M, K), device=DEVICE, dtype=torch.float16)
    b = torch.randn((K, N), device=DEVICE, dtype=torch.float16)
    
    # 设置 CUDA 流（如果使用 CUDA）
    stream = None
    if DEVICE.type == 'cuda':
        stream = torch.cuda.Stream()
        torch.cuda.set_stream(stream)
    
    # 使用 torch.no_grad() 减少内存占用
    with torch.no_grad():
        quantiles = [0.5, 0.2, 0.8]
        if provider == ref_lib.lower():
            ms, min_ms, max_ms = triton.testing.do_bench(
                lambda: torch.matmul(a, b), 
                quantiles=quantiles
            )
        elif provider == 'triton':
            ms, min_ms, max_ms = triton.testing.do_bench(
                lambda: matmul(a, b, print_info=False), 
                quantiles=quantiles
            )
        else:
            raise ValueError(f"Unknown provider: {provider}")
    
    # 显式释放输入张量
    del a, b
    
    # 清理 GPU 缓存（仅在 CUDA 设备上）
    if DEVICE.type == 'cuda':
        torch.cuda.empty_cache()
        # 同步以确保内存释放完成
        torch.cuda.synchronize()
    
    # 计算性能指标
    perf = lambda ms: 2 * M * N * K * 1e-12 / (ms * 1e-3)
    return perf(ms), perf(max_ms), perf(min_ms)


benchmark.run(show_plots=True, print_data=True)
