#!/bin/bash
# 自动检测 GPU 架构并返回 sm_XX 格式
# 用于 Makefile 中设置编译参数

# 方法1: 使用 nvidia-smi（如果可用）
if command -v nvidia-smi &> /dev/null; then
    # 获取计算能力（格式：major.minor，例如 7.5）
    COMPUTE_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader,nounits 2>/dev/null | head -n1)
    
    if [ -n "$COMPUTE_CAP" ]; then
        # 解析 major 和 minor
        MAJOR=$(echo "$COMPUTE_CAP" | cut -d. -f1)
        MINOR=$(echo "$COMPUTE_CAP" | cut -d. -f2)
        
        # 转换为 sm_XX 格式
        # 计算能力 7.5 -> sm_75, 8.0 -> sm_80, 8.6 -> sm_86, 8.9 -> sm_89, 9.0 -> sm_90, 12.0 -> sm_100
        if [ "$MAJOR" -ge 10 ]; then
            # 对于 10.0+ (Hopper/Blackwell)，使用 sm_100
            echo "sm_100"
        elif [ "$MAJOR" -eq 9 ]; then
            # Ada Lovelace: 9.0 -> sm_90
            echo "sm_90"
        elif [ "$MAJOR" -eq 8 ]; then
            # Ampere/Ada: 8.0 -> sm_80, 8.6 -> sm_86, 8.9 -> sm_89
            if [ "$MINOR" -ge 9 ]; then
                echo "sm_89"
            elif [ "$MINOR" -ge 6 ]; then
                echo "sm_86"
            else
                echo "sm_80"
            fi
        elif [ "$MAJOR" -eq 7 ]; then
            # Turing/Volta: 7.0 -> sm_70, 7.5 -> sm_75
            if [ "$MINOR" -ge 5 ]; then
                echo "sm_75"
            else
                echo "sm_70"
            fi
        elif [ "$MAJOR" -eq 6 ]; then
            # Pascal: 6.0 -> sm_60, 6.1 -> sm_61
            if [ "$MINOR" -ge 1 ]; then
                echo "sm_61"
            else
                echo "sm_60"
            fi
        else
            # 默认值（较老的架构）
            echo "sm_60"
        fi
        exit 0
    fi
fi

# 方法2: 如果 nvidia-smi 不可用，尝试使用 CUDA 程序检测
# 这里我们创建一个临时的 CUDA 程序来检测
TEMP_CU=$(mktemp /tmp/detect_gpu_arch_XXXXXX.cu)
TEMP_BIN=$(mktemp /tmp/detect_gpu_arch_XXXXXX)

cat > "$TEMP_CU" << 'EOF'
#include <cuda_runtime.h>
#include <stdio.h>
int main() {
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
        int major = prop.major;
        int minor = prop.minor;
        if (major >= 10) printf("sm_100\n");
        else if (major == 9) printf("sm_90\n");
        else if (major == 8) {
            if (minor >= 9) printf("sm_89\n");
            else if (minor >= 6) printf("sm_86\n");
            else printf("sm_80\n");
        } else if (major == 7) {
            if (minor >= 5) printf("sm_75\n");
            else printf("sm_70\n");
        } else if (major == 6) {
            if (minor >= 1) printf("sm_61\n");
            else printf("sm_60\n");
        } else printf("sm_60\n");
        return 0;
    }
    return 1;
}
EOF

# 尝试编译并运行（使用通用架构）
if command -v nvcc &> /dev/null; then
    if nvcc -arch=sm_60 -o "$TEMP_BIN" "$TEMP_CU" 2>/dev/null && "$TEMP_BIN" 2>/dev/null; then
        ARCH=$(./"$TEMP_BIN" 2>/dev/null)
        rm -f "$TEMP_CU" "$TEMP_BIN"
        echo "$ARCH"
        exit 0
    fi
fi

# 清理临时文件
rm -f "$TEMP_CU" "$TEMP_BIN"

# 如果所有方法都失败，返回默认值
echo "sm_75"  # 默认使用 Turing (7.5)
exit 1
