# Triton 编程教程

本目录包含三个 Triton 编程教程，演示如何使用 Triton 编写高性能 GPU 内核。

## 教程列表

1. **`01-vector-add-r.py`** - 向量加法教程
   - 学习 Triton 基本编程模型
   - 学习 `triton.jit` 装饰器
   - 性能基准测试

2. **`02-fused-softmax-r.py`** - 融合 Softmax 教程
   - 学习内核融合对带宽受限操作的好处
   - 学习 Triton 中的归约操作符
   - 性能优化技巧

3. **`03-matrix-multiplication-r.py`** - 矩阵乘法教程
   - 学习块级矩阵乘法
   - 学习多维指针算术
   - 学习程序重新排序以提高 L2 缓存命中率
   - 学习自动性能调优

## 运行要求

- PyTorch 2.0+
- Triton
- CUDA (推荐用于 GPU 加速)
- Python 3.8+

## 运行方法

### 方法 1: 使用便捷脚本（推荐）

```bash
# 运行单个教程（自动设置环境变量并保存 dump 信息）
./run_vector_add.sh    # 向量加法教程
./run_softmax.sh       # 融合 Softmax 教程
./run_matmul.sh        # 矩阵乘法教程

# 运行所有教程
./run_all.sh

# 清理所有 dump 目录
./clean_dumps.sh
```

### 方法 2: 手动运行

```bash
# 运行向量加法教程
python 01-vector-add-r.py

# 运行 Softmax 教程
python 02-fused-softmax-r.py

# 运行矩阵乘法教程
python 03-matrix-multiplication-r.py
```

### 导出中间文件

如果需要导出 Triton 编译过程中的中间文件（TTIR、MLIR 等）：

```bash
# 方法 1: 使用默认名称（自动添加时间戳）
source set-triton-dump-env
python 01-vector-add-r.py
# 输出目录: triton-dump_20260109_105630/

# 方法 2: 指定教程名称（推荐）
export TRITON_DUMP_TUTORIAL=vector-add
source set-triton-dump-env
python 01-vector-add-r.py
# 输出目录: vector-add_20260109_105630/

# 方法 3: 为不同教程设置不同名称
export TRITON_DUMP_TUTORIAL=softmax
source set-triton-dump-env
python 02-fused-softmax-r.py
# 输出目录: softmax_20260109_105645/
```

**输出目录说明：**
- 目录名称格式：`{教程名称}_{时间戳}/`
- 默认教程名称：`triton-dump`
- 时间戳格式：`YYYYMMDD_HHMMSS`
- 中间文件会导出到该目录：
  - 日志文件（包含 IR 信息）: `{目录}/*.log`
  - IR 文件（TTIR/TTGIR）: `{目录}/*.ttir`, `{目录}/*.ttgir`（使用便捷脚本会自动复制）
  - 其他编译产物: `{目录}/*.ptx`, `{目录}/*.cubin`, `{目录}/*.llir` 等（使用便捷脚本会自动复制）
  - MLIR 文件: `{目录}/mlir/`
  - Reproducer: `{目录}/reproducer/`

**重要说明：**
- Triton 实际上将 IR 文件（`.ttir`, `.ttgir`）保存在 `~/.triton/cache/<hash>/` 目录中，而不是直接保存在 `TRITON_DUMP_DIR` 中
- 便捷脚本（`run_*.sh`）会自动从缓存目录复制 IR 文件到 dump 目录
- 如果手动运行，可以使用 `copy-triton-ir.sh` 脚本复制 IR 文件：
  ```bash
  ./copy-triton-ir.sh add_kernel vector-add_20260109_105630
  ./copy-triton-ir.sh softmax_kernel softmax_20260109_105645
  ./copy-triton-ir.sh matmul_kernel matmul_20260109_105700
  ```
- 要查看 IR 信息，可以：
  - 查看 dump 目录中的 `.ttir` 和 `.ttgir` 文件（如果已复制）
  - 查看日志文件或使用 grep 过滤：
    ```bash
    grep -i 'ttir\|ptx\|module' vector-add_20260109_105630/*.log
    ```

# 清除环境变量，恢复正常运行（也必须使用 source）
source unset-triton-dump-env
```

### 方法 3: 使用便捷脚本（最简单）

便捷脚本会自动处理环境变量设置和输出保存：

```bash
# 运行单个教程
./run_vector_add.sh    # 向量加法教程
./run_softmax.sh       # 融合 Softmax 教程
./run_matmul.sh        # 矩阵乘法教程

# 运行所有教程
./run_all.sh

# 清理所有 dump 目录
./clean_dumps.sh
```

便捷脚本的功能：
- ✅ 自动设置 dump 环境变量（包含教程名称和时间戳）
- ✅ 自动运行对应的 Python 教程
- ✅ 自动保存输出到 dump 目录的日志文件
- ✅ 显示输出目录和日志文件路径

**重要提示：**
- `set-triton-dump-env` 和 `unset-triton-dump-env` **必须**使用 `source` 或 `.` 来运行
- 直接运行（如 `bash set-triton-dump-env`）**无效**，因为环境变量只在子shell中生效，不会保留到当前shell
- 如果直接运行，脚本会显示错误提示和正确的使用方法
- 文件没有 `.sh` 后缀，提醒用户这些是环境变量配置文件，需要 `source` 运行

## 文件说明

### 教程文件
- `01-vector-add-r.py`: 向量加法教程（中文注释，内存优化）
- `02-fused-softmax-r.py`: 融合 Softmax 教程
- `03-matrix-multiplication-r.py`: 矩阵乘法教程

### 便捷脚本
- `run_vector_add.sh`: 运行向量加法教程（自动设置环境变量，自动复制 IR 文件）
- `run_softmax.sh`: 运行 Softmax 教程（自动设置环境变量，自动复制 IR 文件）
- `run_matmul.sh`: 运行矩阵乘法教程（自动设置环境变量，自动复制 IR 文件）
- `run_all.sh`: 依次运行所有教程（自动复制 IR 文件）
- `clean_dumps.sh`: 清理所有 dump 目录
- `copy-triton-ir.sh`: 从 Triton 缓存目录复制 IR 文件到 dump 目录

### 环境变量脚本
- `set-triton-dump-env`: 启用中间文件导出的环境变量脚本（需用 `source` 运行）
- `unset-triton-dump-env`: 清除环境变量的脚本（需用 `source` 运行）

## 注意事项

1. 所有教程都包含内存管理优化，避免内存过度占用
2. 教程会根据 GPU 显存大小自动调整配置参数
3. 首次运行可能需要较长时间，因为需要编译 GPU kernel
4. 确保有足够的磁盘空间（基准测试可能生成大量数据）
