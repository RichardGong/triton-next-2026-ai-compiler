#!/bin/bash
# PyTorch编译过程与IR层次探究 - 依赖安装脚本
# 自动安装系统级依赖和Python包

set -e  # 遇到错误立即退出

echo "=========================================="
echo "PyTorch编译过程与IR层次探究 - 依赖安装"
echo "=========================================="
echo ""

# 检测操作系统
detect_os() {
    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        # Linux
        if [ -f /etc/debian_version ]; then
            echo "debian"  # Debian/Ubuntu
        elif [ -f /etc/redhat-release ]; then
            echo "redhat"  # RHEL/CentOS/Fedora
        elif [ -f /etc/arch-release ]; then
            echo "arch"    # Arch Linux
        else
            echo "linux"
        fi
    elif [[ "$OSTYPE" == "darwin"* ]]; then
        echo "macos"  # macOS
    elif [[ "$OSTYPE" == "msys" || "$OSTYPE" == "cygwin" ]]; then
        echo "windows"  # Windows (Git Bash/Cygwin)
    else
        echo "unknown"
    fi
}

OS=$(detect_os)
echo "检测到操作系统: $OS"
echo ""

# 安装系统级依赖
install_system_dependencies() {
    echo "----------------------------------------"
    echo "安装系统级依赖"
    echo "----------------------------------------"
    
    # 安装 graphviz
    echo "安装 graphviz (用于FX Graph可视化)..."
    case $OS in
        debian)
            echo "使用 apt-get 安装 graphviz..."
            if command -v sudo &> /dev/null; then
                sudo apt-get update
                sudo apt-get install -y graphviz
            else
                apt-get update
                apt-get install -y graphviz
            fi
            ;;
        redhat)
            echo "使用 yum/dnf 安装 graphviz..."
            if command -v dnf &> /dev/null; then
                if command -v sudo &> /dev/null; then
                    sudo dnf install -y graphviz
                else
                    dnf install -y graphviz
                fi
            else
                if command -v sudo &> /dev/null; then
                    sudo yum install -y graphviz
                else
                    yum install -y graphviz
                fi
            fi
            ;;
        arch)
            echo "使用 pacman 安装 graphviz..."
            if command -v sudo &> /dev/null; then
                sudo pacman -S --noconfirm graphviz
            else
                pacman -S --noconfirm graphviz
            fi
            ;;
        macos)
            echo "使用 Homebrew 安装 graphviz..."
            if command -v brew &> /dev/null; then
                brew install graphviz
            else
                echo "错误: 未找到 Homebrew，请先安装 Homebrew"
                echo "访问 https://brew.sh 获取安装说明"
                exit 1
            fi
            ;;
        windows)
            echo "Windows系统: 请手动安装 graphviz"
            echo "1. 访问 https://graphviz.org/download/"
            echo "2. 下载并安装 graphviz"
            echo "3. 将 graphviz 的 bin 目录添加到 PATH 环境变量"
            echo ""
            read -p "是否已安装 graphviz? (y/n) " -n 1 -r
            echo
            if [[ ! $REPLY =~ ^[Yy]$ ]]; then
                echo "请先安装 graphviz 后再运行此脚本"
                exit 1
            fi
            ;;
        *)
            echo "未知操作系统，请手动安装 graphviz"
            echo "访问 https://graphviz.org/download/ 获取安装说明"
            ;;
    esac
    
    # 验证 graphviz 安装
    if command -v dot &> /dev/null; then
        echo "✓ graphviz 安装成功"
        dot -V
    else
        echo "⚠ 警告: 未找到 graphviz，可视化功能可能无法使用"
        echo "请手动安装 graphviz 或检查 PATH 环境变量"
    fi
    echo ""
    
    # 检查 CUDA 工具（可选，用于底层IR提取）
    echo "检查 CUDA 工具（用于底层IR提取，可选）..."
    if command -v nvcc &> /dev/null; then
        echo "✓ CUDA Toolkit 已安装"
        nvcc --version | head -1
    else
        echo "⚠ CUDA Toolkit 未安装（可选）"
        echo "  用于底层IR提取（PTX/SASS）和GPU实验"
        echo "  访问 https://developer.nvidia.com/cuda-downloads 获取安装说明"
    fi
    
    if command -v cuobjdump &> /dev/null; then
        echo "✓ cuobjdump 可用（用于提取SASS汇编）"
    else
        echo "⚠ cuobjdump 不可用（可选）"
        echo "  通常随 CUDA Toolkit 一起安装"
        echo "  用于从 .cubin 文件提取 SASS 汇编代码"
    fi
    
    # 检查 Nsight 工具（可选，用于性能分析）
    echo ""
    echo "检查 Nsight 工具（用于性能分析，可选）..."
    if command -v nv-nsight-cu-cli &> /dev/null; then
        echo "✓ Nsight Compute 已安装"
    else
        echo "⚠ Nsight Compute 未安装（可选）"
        echo "  用于第5组实验（性能剖析）"
        echo "  访问 https://developer.nvidia.com/nsight-compute 获取安装说明"
    fi
    
    if command -v nsys &> /dev/null; then
        echo "✓ Nsight Systems 已安装"
    else
        echo "⚠ Nsight Systems 未安装（可选）"
        echo "  用于第5组实验（系统级性能分析）"
        echo "  访问 https://developer.nvidia.com/nsight-systems 获取安装说明"
    fi
    echo ""
}

# 安装Python包
install_python_packages() {
    echo "----------------------------------------"
    echo "安装Python包"
    echo "----------------------------------------"
    
    # 检查Python
    if ! command -v python3 &> /dev/null; then
        echo "错误: 未找到 python3"
        exit 1
    fi
    
    PYTHON_VERSION=$(python3 --version)
    echo "Python版本: $PYTHON_VERSION"
    echo ""
    
    # 检查pip
    if ! command -v pip3 &> /dev/null && ! command -v pip &> /dev/null; then
        echo "错误: 未找到 pip"
        echo "请先安装 pip"
        exit 1
    fi
    
    # 使用pip3或pip
    if command -v pip3 &> /dev/null; then
        PIP_CMD="pip3"
    else
        PIP_CMD="pip"
    fi
    
    echo "使用 $PIP_CMD 安装Python包..."
    echo ""
    
    # 检查requirements.txt是否存在
    if [ ! -f "requirements.txt" ]; then
        echo "错误: 未找到 requirements.txt"
        exit 1
    fi
    
    # 升级pip
    echo "升级 pip..."
    $PIP_CMD install --upgrade pip
    
    # 安装依赖包
    echo ""
    echo "安装依赖包..."
    $PIP_CMD install -r requirements.txt
    
    # 检查并安装Triton（如果PyTorch版本不包含）
    echo ""
    echo "检查Triton（用于第4、6组实验）..."
    python3 << EOF
try:
    import triton
    print("  ✓ Triton已可用（版本: {})".format(triton.__version__ if hasattr(triton, '__version__') else '未知'))
except ImportError:
    print("  ⚠ Triton未找到，尝试安装...")
    import subprocess
    import sys
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "triton>=2.0.0"])
        print("  ✓ Triton安装成功")
    except Exception as e:
        print(f"  ⚠ Triton安装失败: {e}")
        print("  💡 提示：某些实验（第4、6组）需要Triton，但可以稍后手动安装")
EOF
    
    echo ""
    echo "✓ Python包安装完成"
    echo ""
}

# 验证安装
verify_installation() {
    echo "----------------------------------------"
    echo "验证安装"
    echo "----------------------------------------"
    
    # 检查graphviz
    if command -v dot &> /dev/null; then
        echo "✓ graphviz: 已安装"
    else
        echo "✗ graphviz: 未安装"
    fi
    
    # 检查Python包
    echo ""
    echo "检查Python包..."
    python3 << EOF
import sys
# 必需包（核心功能）
required_packages = {
    'torch': 'PyTorch核心库',
    'graphviz': 'FX Graph可视化',
    'numpy': '数值计算基础',
}
# 推荐包（实验功能）
recommended_packages = {
    'torchvision': 'PyTorch视觉库（某些实验可能需要）',
    'matplotlib': '数据可视化',
    'triton': 'Triton编译器（用于第4、6组实验）',
}
# 可选包（高级功能）
optional_packages = {
    'onnx': 'ONNX导出（可选）',
    'onnxruntime': 'ONNX运行时（可选）',
    'onnxscript': 'ONNX脚本（可选）',
    'pydot': 'ONNX图可视化（可选）',
}

missing_required = []
missing_recommended = []
missing_optional = []

# 检查必需包
print("必需包:")
for pkg, desc in required_packages.items():
    try:
        __import__(pkg)
        print(f"  ✓ {pkg}: 已安装 ({desc})")
    except ImportError:
        print(f"  ✗ {pkg}: 未安装 ({desc})")
        missing_required.append(pkg)

# 检查推荐包
print("\n推荐包:")
for pkg, desc in recommended_packages.items():
    try:
        __import__(pkg)
        print(f"  ✓ {pkg}: 已安装 ({desc})")
    except ImportError:
        print(f"  ⚠ {pkg}: 未安装 ({desc})")
        missing_recommended.append(pkg)

# 检查可选包
print("\n可选包:")
for pkg, desc in optional_packages.items():
    try:
        __import__(pkg)
        print(f"  ✓ {pkg}: 已安装 ({desc})")
    except ImportError:
        print(f"  ⚠ {pkg}: 未安装 ({desc})")
        missing_optional.append(pkg)

if missing_required:
    print(f"\n❌ 缺少以下必需包: {', '.join(missing_required)}")
    sys.exit(1)
else:
    print("\n✅ 所有必需的Python包已安装")
    if missing_recommended:
        print(f"⚠ 推荐包 {', '.join(missing_recommended)} 未安装，某些实验功能可能受限")
    if missing_optional:
        print(f"ℹ 可选包 {', '.join(missing_optional)} 未安装，高级功能将不可用")
EOF
    
    if [ $? -eq 0 ]; then
        echo ""
        echo "✓ 验证完成，所有依赖已正确安装"
    else
        echo ""
        echo "✗ 验证失败，请检查错误信息"
        exit 1
    fi
}

# 主函数
main() {
    # 检查是否在正确的目录
    if [ ! -f "requirements.txt" ]; then
        echo "错误: 请在包含 requirements.txt 的目录中运行此脚本"
        exit 1
    fi
    
    # 安装系统依赖
    install_system_dependencies
    
    # 安装Python包
    install_python_packages
    
    # 验证安装
    verify_installation
    
    echo ""
    echo "=========================================="
    echo "安装完成！"
    echo "=========================================="
    echo ""
    echo "现在可以运行以下命令："
    echo ""
    echo "1. 运行主教程："
    echo "   python3 main_tutorial.py"
    echo ""
    echo "2. 运行实验系列："
    echo "   cd experiments"
    echo "   python run_all_experiments.py"
    echo ""
    echo "3. 运行特定实验组："
    echo "   python run_all_experiments.py --experiments 1 2 3"
    echo ""
    echo "4. 快速测试："
    echo "   python quick_test.py"
    echo ""
    echo "注意："
    echo "- 某些实验需要CUDA支持（第4、5、6组）"
    echo "- Nsight工具（第5组）需要单独安装"
    echo "- 底层IR提取（第6组）需要CUDA Toolkit和cuobjdump"
    echo ""
}

# 运行主函数
main

