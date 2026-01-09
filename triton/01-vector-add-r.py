"""
向量加法
===============

在本教程中，您将使用 Triton 编写一个简单的向量加法。

通过本教程，您将学习：

* Triton 的基本编程模型。

* `triton.jit` 装饰器，用于定义 Triton 内核。

* 针对原生参考实现验证和基准测试自定义操作的最佳实践。

"""

# %%
# 计算内核
# --------------

import torch

import triton
import triton.language as tl

DEVICE = triton.runtime.driver.active.get_active_torch_device()


@triton.jit
def add_kernel(x_ptr,  # *指针* 指向第一个输入向量。
               y_ptr,  # *指针* 指向第二个输入向量。
               output_ptr,  # *指针* 指向输出向量。
               n_elements,  # 向量的大小。
               BLOCK_SIZE: tl.constexpr,  # 每个程序应该处理的元素数量。
               # 注意：`constexpr` 以便可以用作形状值。
               ):
    # 有多个"程序"处理不同的数据。我们在这里识别我们是哪个程序：
    pid = tl.program_id(axis=0)  # 我们使用 1D 启动网格，所以 axis 是 0。
    # 此程序将处理从初始数据偏移的输入。
    # 例如，如果您有一个长度为 256 的向量和 block_size 为 64，程序
    # 将分别访问元素 [0:64, 64:128, 128:192, 192:256]。
    # 注意 offsets 是指针列表：
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    # 创建一个掩码以保护内存操作免受越界访问。
    mask = offsets < n_elements
    # 从 DRAM 加载 x 和 y，屏蔽掉任何额外元素，以防输入不是
    # block size 的倍数。
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    # 将 x + y 写回 DRAM。
    tl.store(output_ptr + offsets, output, mask=mask)


# %%
# 让我们也声明一个辅助函数来 (1) 分配 `z` 张量
# 和 (2) 使用适当的 grid/block 大小将上述内核加入队列：


def add(x: torch.Tensor, y: torch.Tensor):
    # 我们需要预分配输出。
    output = torch.empty_like(x)
    assert x.device == DEVICE and y.device == DEVICE and output.device == DEVICE
    # print(f"x.device: {x.device}, y.device: {y.device}, output.device: {output.device}")
    n_elements = output.numel()
    # SPMD 启动网格表示并行运行的内核实例数量。
    # 它类似于 CUDA 启动网格。它可以是 Tuple[int]，或 Callable(metaparameters) -> Tuple[int]。
    # 在这种情况下，我们使用 1D 网格，其中大小是块的数量：
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )
    # 注意：
    #  - 每个 torch.tensor 对象都隐式转换为指向其第一个元素的指针。
    #  - `triton.jit` 装饰的函数可以用启动网格索引以获得可调用的 GPU 内核。
    #  - 不要忘记将元参数作为关键字参数传递。
    add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)
    # 我们返回 z 的句柄，但由于尚未调用 `torch.cuda.synchronize()`，内核仍然
    # 在这一点上异步运行。
    return output


# %%
# 我们现在可以使用上述函数来计算两个 `torch.tensor` 对象的逐元素和并测试其正确性：

torch.manual_seed(0)
size = 98432
x = torch.rand(size, device=DEVICE)
y = torch.rand(size, device=DEVICE)
output_torch = x + y
output_triton = add(x, y)
print(output_torch)
print(output_triton)
print(f'Torch 和 Triton 之间的最大差异是 '
      f'{torch.max(torch.abs(output_torch - output_triton))}')

# 清理测试后的内存
del x, y, output_torch, output_triton
if DEVICE.type == 'cuda':
    torch.cuda.empty_cache()

# %%
# 看起来我们准备好了！

# %%
# 基准测试
# ---------
#
# 我们现在可以在不同大小的向量上对我们的自定义操作进行基准测试，以了解它相对于 PyTorch 的表现。
# 为了简化操作，Triton 提供了一组内置实用程序，允许我们简洁地绘制自定义操作的性能。
# 针对不同的问题大小。


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=['size'],  # 用作图 x 轴的参数名称。
        x_vals=[2**i for i in range(12, 28, 1)],  # `x_name` 的不同可能值。
        x_log=True,  # x 轴是对数的。
        line_arg='provider',  # 其值对应于图中不同行的参数名称。
        line_vals=['triton', 'torch'],  # `line_arg` 的可能值。
        line_names=['Triton', 'Torch'],  # 行的标签名称。
        styles=[('blue', '-'), ('green', '-')],  # 行样式。
        ylabel='GB/s',  # y 轴的标签名称。
        plot_name='vector-add-performance',  # 图的名称。也用作保存图的文件名。
        args={},  # 不在 `x_names` 和 `y_name` 中的函数参数值。
    ))
def benchmark(size, provider):
    """基准测试函数，包含显式内存管理以避免主机内存占用"""
    # 创建输入张量
    x = torch.rand(size, device=DEVICE, dtype=torch.float32)
    y = torch.rand(size, device=DEVICE, dtype=torch.float32)
    
    # 设置 CUDA 流（如果使用 CUDA）
    stream = None
    if DEVICE.type == 'cuda':
        stream = torch.cuda.Stream()
        torch.cuda.set_stream(stream)
    
    # 使用 torch.no_grad() 减少内存占用
    with torch.no_grad():
        quantiles = [0.5, 0.2, 0.8]
        if provider == 'torch':
            ms, min_ms, max_ms = triton.testing.do_bench(lambda: x + y, quantiles=quantiles)
        elif provider == 'triton':
            ms, min_ms, max_ms = triton.testing.do_bench(lambda: add(x, y), quantiles=quantiles)
        else:
            raise ValueError(f"Unknown provider: {provider}")
    
    # 显式释放输入张量
    del x, y
    
    # 清理 GPU 缓存（仅在 CUDA 设备上）
    if DEVICE.type == 'cuda':
        torch.cuda.empty_cache()
        # 同步以确保内存释放完成
        torch.cuda.synchronize()
    
    # 计算性能指标
    gbps = lambda ms: 3 * size * 4 * 1e-9 / (ms * 1e-3)  # float32 = 4 bytes
    return gbps(ms), gbps(max_ms), gbps(min_ms)


# %%
# 我们现在可以运行上面装饰的函数。传递 `print_data=True` 以查看性能数字，`show_plots=True` 以绘制它们，和/或
# `save_path='/path/to/results/' 将它们保存到磁盘以及原始 CSV 数据：
benchmark.run(print_data=True, show_plots=True)
