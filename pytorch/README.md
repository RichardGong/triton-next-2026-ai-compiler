# PyTorch Graph Break & Fusion 教程

这是一个简化的 PyTorch 编译流程教程，演示 Graph Break 和 Fusion 的蝴蝶效应。

## 文件说明

- `lab_graph_break_fusion.py`: 主实验程序，包含4个Lab实验
- `utils.py`: 工具函数，提供IR提取、可视化和性能测试功能

## 运行要求

- PyTorch 2.0+ (支持 `torch.compile`)
- CUDA (可选，但推荐用于GPU加速)
- Python 3.8+

## 运行方法

在 `triton-next-2026-ai-compiler/pytorch` 目录下运行：

```bash
cd triton-next-2026-ai-compiler/pytorch
python lab_graph_break_fusion.py
```

## 实验内容

### Lab 1: 理想情况（Baseline）
- 完全可 fuse 的模型
- 目标：一个 FX Graph，一个大的 Inductor fusion group，少量 Triton kernel

### Lab 2: item() 强制 Graph Break
- 使用 `item()` 强制 graph break
- 对比：有 barrier vs 无 barrier 的性能差异

### Lab 3: torch._dynamo.graph_break() 强制 Graph Break
- 使用 `torch._dynamo.graph_break()` 强制 graph break
- 对比：有 barrier vs 无 barrier 的性能差异

### Lab 4: clone() 显式内存拷贝 Barrier
- 使用 `transpose() + clone()` 创建显式内存拷贝 barrier
- 对比：有 barrier vs 无 barrier 的性能差异

## 输出说明

程序会在 `experiment_outputs/` 目录下生成以下内容：

- `lab1/`: Lab 1 的输出
  - `dynamo/`: TorchDynamo FX Graph
  - `aot_autograd/`: AOTAutograd Forward/Backward Graph
  - `inductor/`: Inductor 生成的 kernel 文件
- `lab2_barrier/`, `lab2_fixed/`: Lab 2 的 barrier 和 fixed 版本
- `lab3_barrier/`, `lab3_fixed/`: Lab 3 的 barrier 和 fixed 版本
- `lab4_barrier/`, `lab4_fixed/`: Lab 4 的 barrier 和 fixed 版本

每个实验目录包含：
- FX Graph 的文本和可视化（.txt, .py, .svg, .dot）
- Inductor 生成的 Python kernel 文件
- JSON 元数据文件
- 性能测试结果

## 关键教学点

- **PyTorch 并不慢，是你写法让它慢了**
- **Layout barrier = 阻止 fusion 的隐形杀手**
- **Graph break = 编译器'失忆症'**
- **不是算子慢，是你强迫它落地内存**

## 注意事项

1. 首次运行可能需要较长时间，因为需要编译 CUDA kernel
2. 确保有足够的磁盘空间（每个实验可能生成几十MB的文件）
3. 如果遇到 CUDA 相关错误，可以设置 `CUDA_VISIBLE_DEVICES` 或使用 CPU 模式
