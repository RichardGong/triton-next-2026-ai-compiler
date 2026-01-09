# AI Compiler 教程集合

本仓库包含 AI 编译器相关的教程和实验代码。

## 依赖安装

### 方法 1: 使用安装脚本（推荐）

```bash
./install_dependencies.sh
```

该脚本会自动安装系统依赖和 Python 包。

### 方法 2: 手动安装

#### Python 依赖

```bash
pip install -r requirements.txt
```

#### CUDA 工具链

- 需要安装 CUDA Toolkit（推荐 11.8+）
- 需要安装 `nvcc` 编译器

### 其他依赖

各子目录可能有特定的依赖要求，请查看对应目录的 README。

## 目录结构

- **[`cuda/`](cuda/README.md)** - CUDA 编程教程（向量加法、矩阵乘法）
- **[`pytorch/`](pytorch/README.md)** - PyTorch 编译流程教程（Graph Break & Fusion）
- **[`triton/`](triton/README.md)** - Triton 编程教程（向量加法、Softmax、矩阵乘法）
- **[`gpu/`](gpu/README.md)** - GPU 信息获取工具（Python 和 CUDA 版本）

详细说明和使用方法请查看各子目录的 README。
