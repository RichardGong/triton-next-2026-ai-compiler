# GPU 信息获取工具

本目录提供多种方法获取 GPU 设备信息的工具。

## 文件说明

- **`gpu_info.py`** - Python 版本的 GPU 信息获取模块
  - 使用 PyTorch API
  - 使用 Triton Driver API
  - 使用 nvidia-smi 命令
  - 提供统一的接口和自动回退机制

- **`gpu_info_cuda.cu`** - CUDA 版本的 GPU 信息获取程序
  - 使用 CUDA Runtime API
  - 直接调用 CUDA 驱动获取详细信息
  - 编译为独立可执行文件

- **`build_gpu_info.sh`** - 编译脚本
  - 自动检查依赖和源文件
  - 清理旧文件并编译
  - 提供友好的错误提示

- **`run_gpu_info.sh`** - 运行脚本
  - 自动检测 GPU 设备数量
  - 支持查看单个或多个设备
  - 提供友好的使用提示

- **`Makefile`** - Make 编译配置
  - 支持 `make`、`make run` 等命令
  - 提供清理和帮助目标

- **`roofline_microbenchmark.py`** - Roofline 模型 Microbenchmark 工具
  - 通过实际运行 microbenchmark 测量峰值算力和内存带宽
  - 自动生成 Roofline 模型图表
  - 自动生成文本测试记录
  - 支持多种数据类型（FP16、FP32、BF16）
  - 支持自定义参数（矩阵大小、内存大小）

- **`run_roofline_benchmarks.sh`** - 批量测试脚本
  - 自动运行多个配置的测试
  - 自动激活 venv
  - 生成带时间戳的结果目录
  - 批量生成图表和文本记录

## Python 版本 (gpu_info.py)

### 功能

提供以下主要函数：

- `get_gpu_info(device_index=0)` - 获取 GPU 信息字典
- `print_gpu_info(device_index=0)` - 打印 GPU 信息
- `get_total_memory_gb(device_index=0)` - 获取总显存（GB）
- `get_gpu_properties(device_index=0)` - 获取 GPU 属性（用于内核编译）

### 使用方法

```python
from gpu_info import get_gpu_info, print_gpu_info, get_total_memory_gb

# 打印 GPU 信息
print_gpu_info(device_index=0)

# 获取 GPU 信息字典
info = get_gpu_info(device_index=0)

# 获取总显存
total_memory_gb = get_total_memory_gb(device_index=0)
```

### 作为脚本运行

```bash
python gpu_info.py [device_index]
```

## CUDA 版本 (gpu_info_cuda.cu)

### 编译

有多种编译方式：

**方式1: 使用便捷脚本（推荐）**
```bash
./build_gpu_info.sh
```

**方式2: 使用 Makefile**
```bash
make
# 或
make gpu_info_cuda
```

**方式3: 直接使用 nvcc（需要手动指定架构）**
```bash
# 注意：现在推荐使用 make 或 build_gpu_info.sh，它们会自动检测 GPU 架构
nvcc -O3 -std=c++11 -arch=sm_75 -o gpu_info_cuda gpu_info_cuda.cu
```

**自动检测 GPU 架构（推荐）**

Makefile 和构建脚本现在会自动检测当前 GPU 的架构并设置正确的编译参数：

```bash
# 查看检测到的 GPU 架构
make show-arch

# 正常编译即可，会自动使用正确的架构
make
```

支持的架构会自动检测：Pascal (6.0/6.1)、Volta (7.0)、Turing (7.5)、Ampere (8.0/8.6)、Ada (8.9/9.0)、Blackwell (10.0+)

### 运行

有多种运行方式：

**方式1: 使用便捷脚本（推荐）**
```bash
# 查看所有 GPU 设备（自动检测）
./run_gpu_info.sh

# 查看指定设备
./run_gpu_info.sh 1
```

**方式2: 直接运行可执行文件**
```bash
# 查看设备 0 的信息
./gpu_info_cuda

# 查看指定设备的信息
./gpu_info_cuda 1
```

**方式3: 使用 Makefile**
```bash
make run              # 查看设备 0
make run-device DEVICE=1  # 查看设备 1
```

### 输出内容

CUDA 版本会输出以下信息：

- 设备基本信息（名称、计算能力）
- 内存信息（总量、可用、已用）
- 多处理器 (SM) 信息
- 寄存器信息
- 共享内存信息
- L2 缓存信息（如果可用）
- 线程块配置
- 内存带宽
- 设备特性
- CUDA 版本信息

## 两种版本的对比

| 特性 | Python 版本 | CUDA 版本 |
|------|------------|-----------|
| 依赖 | PyTorch/Triton | 仅需 CUDA Toolkit |
| 方法 | 多种方法（PyTorch/Triton/nvidia-smi） | CUDA Runtime API |
| 使用场景 | Python 程序集成 | 独立工具，C/C++ 程序 |
| 输出格式 | 字典/格式化文本 | 格式化文本 |
| 自动回退 | 支持 | 不支持 |

## 在其他项目中使用

### 在 Triton 教程中使用

Triton 教程会自动从 `gpu/` 目录导入 `gpu_info` 模块：

```python
# 自动添加 gpu 目录到路径并导入
from gpu_info import get_gpu_info, print_gpu_info, get_total_memory_gb
```

### 在其他 Python 项目中使用

```python
import sys
import os
sys.path.insert(0, '/path/to/gpu')
from gpu_info import get_gpu_info, print_gpu_info
```

## Roofline 模型 Microbenchmark (roofline_microbenchmark.py)

### 功能

通过实际运行 microbenchmark 来测量 GPU 的：
- **峰值算力**：使用 GEMM（矩阵乘法）操作测量
- **峰值内存带宽**：使用内存读写操作测量
- **算术强度阈值**：计算受限 vs 内存受限的临界点
- **Roofline 图表**：自动生成可视化图表

### 运行要求

- PyTorch (支持 CUDA)
- matplotlib (用于生成图表)
- numpy (用于数组操作)

### 使用方法

**重要：使用项目根目录的 venv**

```bash
# 从项目根目录激活 venv
cd /path/to/flagos-book
source venv/bin/activate

# 然后运行程序
cd triton-next-2026-ai-compiler/gpu
python roofline_microbenchmark.py
```

或者从 gpu 目录：

```bash
cd triton-next-2026-ai-compiler/gpu
source ../../venv/bin/activate
python roofline_microbenchmark.py
```

**基本使用（使用默认 FP16）：**
```bash
python roofline_microbenchmark.py
```

**指定数据类型：**
```bash
python roofline_microbenchmark.py --dtype float32
python roofline_microbenchmark.py --dtype bfloat16
```

**指定保存路径：**
```bash
python roofline_microbenchmark.py --save my_roofline.png
```

**自定义参数：**
```bash
python roofline_microbenchmark.py --dtype float16 --matrix-size 16384 --memory-size 268435456
```

**保存文本记录：**
```bash
python roofline_microbenchmark.py --dtype float16 --save-txt result.txt
```

**同时保存图表和文本记录：**
```bash
python roofline_microbenchmark.py --dtype float16 --save chart.png --save-txt report.txt
```

### 批量测试脚本

使用 `run_roofline_benchmarks.sh` 可以自动运行多个配置的测试：

```bash
# 从 gpu 目录运行
./run_roofline_benchmarks.sh

# 或使用 bash
bash run_roofline_benchmarks.sh
```

脚本会：
- 自动激活 venv（如果未激活）
- 使用不同参数运行多个测试（不同数据类型、矩阵大小）
- 将所有结果保存到带时间戳的目录中
- 生成对应的图表和文本记录文件

**输出目录结构：**
```
roofline_results_YYYYMMDD_HHMMSS/
├── roofline_float16_8192_*.png
├── roofline_float16_8192_*.txt
├── roofline_float16_4096_*.png
├── roofline_float16_4096_*.txt
└── ...
```

### 输出说明

程序会输出：
- **控制台输出**：峰值算力（TFLOPs 和 GFLOPs）、峰值内存带宽（GB/s）、算术强度阈值（FLOPs/Byte）
- **图表文件**：Roofline 模型可视化图表（PNG 格式，300 DPI）
- **文本记录**：详细的测试报告（TXT 格式，包含所有参数和结果）

图表包含：
- Memory Roof（内存受限区域）
- Compute Roof（计算受限区域）
- 算术强度阈值标记
- 实际性能曲线

### 参数说明

- `--dtype`: 数据类型（float16, float32, bfloat16）
- `--save`: 图表保存路径（默认自动生成带时间戳的文件名）
- `--save-txt`: 文本记录保存路径（默认自动生成带时间戳的文件名）
- `--matrix-size`: GEMM 矩阵大小（默认 8192）
- `--memory-size`: 内存测试元素数量（默认根据显存自动选择）

**注意：** 如果不指定 `--save-txt`，程序仍会自动生成文本记录文件（与图表文件名相同，扩展名为 `.txt`）

### 与理论值的对比

可以将 microbenchmark 的结果与 `gpu_info_cuda` 的理论值进行对比：
- 理论值：基于硬件规格计算的理论峰值
- 实际值：通过 microbenchmark 测量的实际可达性能

实际值通常会低于理论值（通常为理论值的 60-90%），这取决于：
- 编译器优化
- 内存访问模式
- 缓存效果
- 其他系统开销

## 注意事项

1. Python 版本需要安装 PyTorch 或 Triton
2. CUDA 版本需要 CUDA Toolkit 和 nvcc 编译器
3. 两种版本获取的信息可能略有差异，但核心信息一致
4. 建议在 Python 项目中使用 Python 版本，在 C/C++ 项目中使用 CUDA 版本
5. Roofline microbenchmark 需要足够的 GPU 显存，建议至少 4GB
6. 图表生成需要 matplotlib，如果未安装会自动保存到文件而不显示