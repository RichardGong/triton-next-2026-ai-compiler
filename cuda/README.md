# CUDA 教程

本目录包含两个CUDA编程教程，每个教程都包含完整的benchmark功能：

1. **向量加法教程** (`vector_add_tutorial.cu`) - 演示最简单的向量加法实现
2. **矩阵乘法教程** (`matrix_multiply_tutorial.cu`) - 演示矩阵乘法的优化技术

## 教程1: 向量加法

### 内容

向量加法教程包含两种实现方式：

1. **Naive实现（最简单的模型）**: 每个线程处理一个元素，最基础的实现方式
2. **Strided实现（Strided模型）**: 使用stride访问模式，每个线程处理多个元素，可以更好地利用内存带宽

### 编译

```bash
make vector_add_tutorial
```

或者编译所有教程：

```bash
make
```

### 运行

```bash
# 默认大小（1M元素）
./vector_add_tutorial

# 自定义大小
./vector_add_tutorial 1048576    # 1M元素
./vector_add_tutorial 10485760   # 10M元素

# 指定日志文件
./vector_add_tutorial 1048576 vector_add_results.log
```

或者使用Makefile：

```bash
make run-vector          # 默认大小
make run-vector-large    # 10M元素
```

### 输出说明

程序会输出：
- GPU信息（设备名称、计算能力等）
- 每个kernel的执行时间和吞吐量（GB/s）
- 性能对比（相对于Naive版本的倍数）

## 教程2: 矩阵乘法

### 内容

矩阵乘法教程包含两种实现方式：

1. **Naive实现（基准版本）**: 直接访问全局内存的简单实现
2. **Tile实现（优化版本）**: 使用共享内存进行tile分块，减少全局内存访问

### 编译

```bash
make matrix_multiply_tutorial
```

或者编译所有教程：

```bash
make
```

### 运行

```bash
# 默认大小（512x512）
./matrix_multiply_tutorial

# 自定义大小
./matrix_multiply_tutorial 512 512 512    # M=512, N=512, K=512
./matrix_multiply_tutorial 1024 1024 1024 # M=1024, N=1024, K=1024

# 指定日志文件
./matrix_multiply_tutorial 512 512 512 matrix_multiply_results.log
```

或者使用Makefile：

```bash
make run-matrix          # 默认大小
make run-matrix-large    # 1024x1024
```

### 输出说明

程序会输出：
- GPU信息（设备名称、计算能力等）
- 每个kernel的执行时间和GFLOPS
- 性能对比（相对于Naive版本的倍数）

## 编译要求

- CUDA Toolkit (建议 11.0+)
- NVIDIA GPU with Compute Capability 7.0+
- GCC/G++ 编译器

## 编译配置

**自动检测 GPU 架构（推荐）**

Makefile 现在会自动检测当前 GPU 的架构并设置正确的编译参数。无需手动配置！

```bash
# 查看检测到的 GPU 架构
make show-arch

# 正常编译即可，会自动使用正确的架构
make
```

**手动配置（如果需要）**

如果自动检测失败或需要手动指定，可以修改 `Makefile` 中的 `GPU_ARCH` 变量：

```makefile
# 手动设置架构（覆盖自动检测）
GPU_ARCH := sm_75  # 例如：Turing架构
```

支持的架构：
- `sm_60`: Pascal (6.0)
- `sm_61`: Pascal (6.1)
- `sm_70`: Volta (7.0)
- `sm_75`: Turing (7.5) - Quadro T1000, RTX 20系列
- `sm_80`: Ampere (8.0) - RTX 30系列, A100
- `sm_86`: Ampere (8.6) - RTX 30系列笔记本
- `sm_89`: Ada Lovelace (8.9) - RTX 40系列
- `sm_90`: Ada Lovelace (9.0)
- `sm_100`: Hopper/Blackwell (10.0+) - RTX 50系列, 需要 CUDA 13.1+

### 查看GPU计算能力

```bash
# 使用 nvidia-smi
nvidia-smi --query-gpu=compute_cap --format=csv

# 或使用自动检测脚本
./detect_gpu_arch.sh
```

## 提取汇编代码（PTX 和 SASS）

### 什么是 PTX 和 SASS？

- **PTX (Parallel Thread Execution)**: CUDA 的虚拟汇编代码，是中间表示，可以在不同 GPU 架构上运行
- **SASS (Streaming ASSembler)**: GPU 的实际机器码，针对特定 GPU 架构优化

### 生成 PTX 文件

```bash
# 编译并生成 PTX 文件（同时生成可执行文件）
make build-with-ptx

# 或单独生成 PTX
make vector_add_tutorial.ptx
make matrix_multiply_tutorial.ptx
```

生成的 PTX 文件：
- `vector_add_tutorial.ptx` - 向量加法的 PTX 代码
- `matrix_multiply_tutorial.ptx` - 矩阵乘法的 PTX 代码

### 提取 SASS 汇编

```bash
# 从可执行文件提取 SASS（需要 cuobjdump）

# 方法1: 使用 Makefile（推荐）
make extract-asm              # 提取所有程序的汇编
make extract-asm-vector       # 只提取向量加法的汇编
make extract-asm-matrix       # 只提取矩阵乘法的汇编

# 方法2: 使用脚本
./extract_assembly.sh                    # 不带参数：提取所有 tutorial 的汇编
./extract_assembly.sh vector_add_tutorial      # 提取指定程序的汇编
./extract_assembly.sh matrix_multiply_tutorial  # 提取指定程序的汇编
```

提取的汇编代码会保存在 `assembly_*` 目录中，包含：
- `.ptx` - PTX 虚拟汇编（如果可执行文件中包含）
- `.sass` - SASS 实际汇编
- `.elf` - ELF 信息
- `_cubin_list.txt` - 嵌入的 cubin 文件列表

### 生成 cubin 文件（可选）

```bash
# 编译并生成 cubin 文件
make build-with-cubin
```

cubin 文件是二进制格式，可以使用 `cuobjdump` 进一步分析。

### 查看汇编代码

```bash
# 查看 PTX
cat vector_add_tutorial.ptx

# 查看 SASS
cat assembly_vector_add_tutorial_*/vector_add_tutorial.sass

# 或使用 less 分页查看
less assembly_vector_add_tutorial_*/vector_add_tutorial.sass
```

## 便捷脚本

为了简化编译和运行流程，每个教程都提供了独立的编译和运行脚本：

### 向量加法教程

**编译：**
```bash
./build_vector.sh
```

**运行：**
```bash
# 无参数：自动使用多个数据量运行（1M, 10M, 100M元素）
./run_vector.sh

# 自定义运行：
./run_vector.sh 10485760           # 自定义大小（10M元素）
./run_vector.sh 1048576 output.log  # 指定日志文件
```

**注意**：无参数运行时，脚本会自动使用不同的数据量（1M、10M、100M元素）运行多次，每次结果保存到独立的日志文件中。

### 矩阵乘法教程

**编译：**
```bash
./build_matrix.sh
```

**运行：**
```bash
# 无参数：自动使用多个矩阵大小运行（256x256, 512x512, 1024x1024）
./run_matrix.sh

# 自定义运行：
./run_matrix.sh 1024 1024 1024     # 自定义大小
./run_matrix.sh 512 512 512 output.log  # 指定日志文件
```

**注意**：无参数运行时，脚本会自动使用不同的矩阵大小（256x256、512x512、1024x1024）运行多次，每次结果保存到独立的日志文件中。

**注意**：运行前请确保已经编译成功（运行对应的 `build_*.sh` 脚本或使用 `make`）。

## Benchmark数据保存

所有benchmark结果都会自动保存到日志文件中：

- **向量加法教程**：
  - 默认保存到：`vector_add_results.log`
  - 无参数运行时会生成多个日志文件：`vector_add_results_1M.log`、`vector_add_results_10M.log`、`vector_add_results_100M.log`

- **矩阵乘法教程**：
  - 默认保存到：`matrix_multiply_results.log`
  - 无参数运行时会生成多个日志文件：`matrix_multiply_results_256x256.log`、`matrix_multiply_results_512x512.log`、`matrix_multiply_results_1024x1024.log`

日志文件包含：
- GPU信息（设备名称、计算能力）
- 测试参数（数据大小、block大小、warmup和benchmark运行次数）
- 每个kernel的性能数据（执行时间、吞吐量/GFLOPS）
- 性能对比（相对于baseline的倍数）

## 文件说明

- `vector_add_tutorial.cu`: 向量加法教程源代码
- `matrix_multiply_tutorial.cu`: 矩阵乘法教程源代码
- `Makefile`: 编译配置文件
- `build_vector.sh`: 向量加法教程编译脚本
- `run_vector.sh`: 向量加法教程运行脚本
- `build_matrix.sh`: 矩阵乘法教程编译脚本
- `run_matrix.sh`: 矩阵乘法教程运行脚本
- `README.md`: 本说明文件

## 故障排除

### 编译错误：找不到nvcc

```bash
# 确保CUDA Toolkit已安装并在PATH中
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

### 运行时错误：CUDA out of memory

- 减小向量/矩阵大小
- 检查GPU内存使用情况：`nvidia-smi`

### 性能差异不明显

- 增大数据规模
- 检查是否启用了优化选项（-O3）
- 使用profiler确认实际的内存访问模式
