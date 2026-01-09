#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// 错误检查宏
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(1); \
        } \
    } while(0)

// 检查计算能力是否支持某个特性
#define COMPUTE_CAPABILITY(major, minor) ((major) * 10 + (minor))
#define HAS_FEATURE(prop, feature_major, feature_minor) \
    (COMPUTE_CAPABILITY((prop).major, (prop).minor) >= COMPUTE_CAPABILITY(feature_major, feature_minor))

// 打印分隔线
void print_separator(int width) {
    for (int i = 0; i < width; i++) {
        printf("=");
    }
    printf("\n");
}

// 计算每个SM的CUDA核心数（根据计算能力）
int get_cuda_cores_per_sm(int major, int minor) {
    int compute_cap = major * 10 + minor;
    if (compute_cap >= 100) return 128;  // Hopper/Blackwell (12.0+)
    if (compute_cap >= 90) return 128;   // Ada Lovelace (9.0)
    if (compute_cap >= 89) return 128;   // Ada (8.9)
    if (compute_cap >= 86) return 128;   // Ampere (8.6)
    if (compute_cap >= 80) return 64;    // Ampere (8.0)
    if (compute_cap >= 75) return 64;     // Turing (7.5)
    if (compute_cap >= 70) return 64;     // Volta (7.0)
    if (compute_cap >= 61) return 128;    // Pascal (6.1)
    if (compute_cap >= 60) return 64;     // Pascal (6.0)
    if (compute_cap >= 52) return 128;    // Maxwell (5.2)
    if (compute_cap >= 50) return 128;    // Maxwell (5.0)
    return 32;  // 默认值（较老的架构）
}

// 根据GPU名称推断内存总线宽度（bits）
int estimate_memory_bus_width(const char* gpu_name) {
    if (gpu_name == NULL) return 0;
    
    // RTX 50系列 (Blackwell)
    if (strstr(gpu_name, "RTX 5090") != NULL) return 512;
    if (strstr(gpu_name, "RTX 5080") != NULL) return 256;
    if (strstr(gpu_name, "RTX 5070") != NULL) return 192;
    if (strstr(gpu_name, "RTX 5060") != NULL) return 128;
    
    // RTX 40系列 (Ada)
    if (strstr(gpu_name, "RTX 4090") != NULL) return 384;
    if (strstr(gpu_name, "RTX 4080") != NULL) return 256;
    if (strstr(gpu_name, "RTX 4070") != NULL) return 192;
    if (strstr(gpu_name, "RTX 4060") != NULL) return 128;
    
    // RTX 30系列 (Ampere)
    if (strstr(gpu_name, "RTX 3090") != NULL || strstr(gpu_name, "A100") != NULL) return 384;
    if (strstr(gpu_name, "RTX 3080") != NULL) return 320;
    if (strstr(gpu_name, "RTX 3070") != NULL) return 256;
    if (strstr(gpu_name, "RTX 3060") != NULL) return 192;
    
    // RTX 20系列 (Turing)
    if (strstr(gpu_name, "RTX 2080") != NULL) return 256;
    if (strstr(gpu_name, "RTX 2070") != NULL) return 256;
    if (strstr(gpu_name, "RTX 2060") != NULL) return 192;
    
    // 数据中心GPU
    if (strstr(gpu_name, "H100") != NULL) return 5120;
    if (strstr(gpu_name, "A100") != NULL) return 5120;
    if (strstr(gpu_name, "V100") != NULL) return 4096;
    
    return 0;  // 无法推断
}

// 计算峰值算力（GFLOPS）
double calculate_peak_flops(int sm_count, int clock_rate_khz, int cuda_cores_per_sm, int ops_per_cycle) {
    // 峰值算力 = SM数量 × 每个SM的CUDA核心数 × 时钟频率 × 每个时钟周期的操作数
    if (clock_rate_khz <= 0) return 0.0;
    double clock_rate_hz = (double)clock_rate_khz * 1000.0;  // 转换为Hz
    double total_ops_per_second = (double)sm_count * cuda_cores_per_sm * clock_rate_hz * ops_per_cycle;
    return total_ops_per_second / 1e9;  // 转换为 GFLOPS
}

// 计算峰值内存带宽（GB/s）
double calculate_peak_memory_bandwidth(int memory_clock_rate_khz, int memory_bus_width_bits) {
    if (memory_clock_rate_khz <= 0 || memory_bus_width_bits <= 0) {
        return 0.0;
    }
    // 峰值内存带宽 = 内存时钟频率 × 内存总线宽度 × 2 (DDR) / 8 (bits to bytes) / 1e9 (GB)
    double memory_clock_ghz = (double)memory_clock_rate_khz / 1e6;
    return 2.0 * memory_clock_ghz * memory_bus_width_bits / 8.0;  // 转换为 GB/s (已经是GHz，所以直接除以8即可)
}

// 打印Roofline模型信息
void print_roofline_model(const cudaDeviceProp& prop) {
    printf("Roofline 模型分析\n");
    print_separator(80);
    
    int sm_count = prop.multiProcessorCount;
    int cuda_cores_per_sm = get_cuda_cores_per_sm(prop.major, prop.minor);
    
    // 获取GPU时钟频率（某些CUDA版本中可能不存在）
    int clock_rate_khz = 0;
    #if defined(CUDA_VERSION) && CUDA_VERSION < 12000
        clock_rate_khz = prop.clockRate;
    #else
        // CUDA 12.0+ 中 clockRate 可能不存在，尝试从nvidia-smi获取
        FILE* nvidia_smi = popen("nvidia-smi --query-gpu=clocks.current.graphics --format=csv,noheader,nounits 2>/dev/null", "r");
        if (nvidia_smi != NULL) {
            char buffer[256];
            if (fgets(buffer, sizeof(buffer), nvidia_smi) != NULL) {
                // 移除可能的换行符和空格
                char* end = buffer + strlen(buffer) - 1;
                while (end > buffer && (*end == '\n' || *end == '\r' || *end == ' ')) {
                    *end = '\0';
                    end--;
                }
                int clock_mhz = atoi(buffer);
                if (clock_mhz > 0) {
                    clock_rate_khz = clock_mhz * 1000;  // nvidia-smi返回MHz，转换为kHz
                }
            }
            pclose(nvidia_smi);
        }
        // 如果nvidia-smi也获取不到，使用默认值
        if (clock_rate_khz <= 0) {
            // 根据架构使用典型值
            if (HAS_FEATURE(prop, 12, 0)) {
                clock_rate_khz = 2500000;  // Blackwell/Hopper 典型值 ~2.5 GHz
            } else if (HAS_FEATURE(prop, 9, 0)) {
                clock_rate_khz = 2500000;  // Ada 典型值 ~2.5 GHz
            } else if (HAS_FEATURE(prop, 8, 0)) {
                clock_rate_khz = 1400000;  // Ampere 典型值 ~1.4 GHz
            } else {
                clock_rate_khz = 1500000;  // 默认1.5 GHz
            }
            printf("警告: GPU 时钟频率不可用，使用估算值: %.2f GHz（可能不准确）\n", clock_rate_khz / 1e6);
        }
    #endif
    
    printf("硬件参数:\n");
    printf("  - SM 数量: %d\n", sm_count);
    if (clock_rate_khz > 0) {
        printf("  - GPU 时钟频率: %.2f GHz\n", clock_rate_khz / 1e6);
    } else {
        printf("  - GPU 时钟频率: 不可用\n");
    }
    printf("  - 每个 SM 的 CUDA 核心数: %d\n", cuda_cores_per_sm);
    printf("  - 总 CUDA 核心数: %d\n", sm_count * cuda_cores_per_sm);
    printf("\n");
    
    // 计算峰值算力（不同数据类型）
    printf("峰值算力 (Peak Compute Performance):\n");
    
    if (clock_rate_khz <= 0) {
        printf("  - 警告: 无法计算峰值算力（需要 GPU 时钟频率）\n");
        printf("  - 提示: 使用 nvidia-smi 查看 GPU 时钟频率\n");
        printf("\n");
        return;
    }
    
    // FP32 (单精度) - 每个CUDA核心每个时钟周期1个操作
    double peak_fp32 = calculate_peak_flops(sm_count, clock_rate_khz, cuda_cores_per_sm, 1);
    printf("  - FP32 (单精度): %.2f GFLOPS (%.3f TFLOPS)\n", peak_fp32, peak_fp32 / 1000.0);
    
    // FP16 (半精度) - 根据架构，可能是2x或更多
    int fp16_ops_per_cycle = 1;
    if (HAS_FEATURE(prop, 6, 0)) {  // Pascal+
        fp16_ops_per_cycle = 2;  // Pascal及更新架构支持FP16加速
    }
    if (HAS_FEATURE(prop, 7, 0)) {  // Volta+
        fp16_ops_per_cycle = 2;  // Tensor Cores在Volta+中可用
    }
    double peak_fp16 = calculate_peak_flops(sm_count, clock_rate_khz, cuda_cores_per_sm, fp16_ops_per_cycle);
    printf("  - FP16 (半精度): %.2f GFLOPS (%.3f TFLOPS)\n", peak_fp16, peak_fp16 / 1000.0);
    
    // FP64 (双精度) - 根据架构，通常是FP32的1/2或1/32
    double fp64_ratio = 1.0 / 32.0;  // 默认比例
    if (HAS_FEATURE(prop, 6, 0)) {  // Pascal+
        fp64_ratio = 1.0 / 2.0;  // Pascal及更新架构通常是1/2
    }
    if (HAS_FEATURE(prop, 7, 0)) {  // Volta+
        fp64_ratio = 1.0 / 2.0;  // Volta+通常是1/2
    }
    if (HAS_FEATURE(prop, 8, 0)) {  // Ampere+
        fp64_ratio = 1.0 / 2.0;  // Ampere通常是1/2
    }
    if (HAS_FEATURE(prop, 9, 0)) {  // Ada+
        fp64_ratio = 1.0 / 64.0;  // Ada通常是1/64
    }
    if (HAS_FEATURE(prop, 10, 0)) {  // Hopper+
        fp64_ratio = 1.0 / 2.0;  // Hopper恢复为1/2
    }
    double peak_fp64 = peak_fp32 * fp64_ratio;
    printf("  - FP64 (双精度): %.2f GFLOPS (%.3f TFLOPS)\n", peak_fp64, peak_fp64 / 1000.0);
    
    // INT32 (整数)
    double peak_int32 = peak_fp32;  // 通常与FP32相同
    printf("  - INT32 (整数): %.2f GIOPS (%.3f TIOPS)\n", peak_int32, peak_int32 / 1000.0);
    
    // INT8 (整数) - 某些架构支持加速
    int int8_ops_per_cycle = 4;  // 默认4x加速
    if (HAS_FEATURE(prop, 6, 1)) {  // Pascal (6.1+)
        int8_ops_per_cycle = 4;
    }
    if (HAS_FEATURE(prop, 7, 5)) {  // Turing+
        int8_ops_per_cycle = 4;  // Tensor Cores支持INT8
    }
    double peak_int8 = calculate_peak_flops(sm_count, clock_rate_khz, cuda_cores_per_sm, int8_ops_per_cycle);
    printf("  - INT8 (整数): %.2f GIOPS (%.3f TIOPS)\n", peak_int8, peak_int8 / 1000.0);
    
    printf("\n");
    
    // 计算峰值内存带宽
    printf("峰值内存带宽 (Peak Memory Bandwidth):\n");
    int memory_clock_rate_khz = 0;
    int memory_bus_width_bits = 0;
    
    #if defined(CUDA_VERSION) && CUDA_VERSION < 12000
        memory_clock_rate_khz = prop.memoryClockRate;
        memory_bus_width_bits = prop.memoryBusWidth;
    #else
        // CUDA 12.0+ 中这些字段不存在，尝试从nvidia-smi获取
        FILE* mem_clock = popen("nvidia-smi --query-gpu=clocks.current.memory --format=csv,noheader,nounits 2>/dev/null", "r");
        if (mem_clock != NULL) {
            char buffer[256];
            if (fgets(buffer, sizeof(buffer), mem_clock) != NULL) {
                // 移除可能的换行符和空格
                char* end = buffer + strlen(buffer) - 1;
                while (end > buffer && (*end == '\n' || *end == '\r' || *end == ' ')) {
                    *end = '\0';
                    end--;
                }
                int mem_clock_mhz = atoi(buffer);
                if (mem_clock_mhz > 0) {
                    memory_clock_rate_khz = mem_clock_mhz * 1000;  // MHz to kHz
                }
            }
            pclose(mem_clock);
        }
        // 尝试从GPU名称推断内存总线宽度
        memory_bus_width_bits = estimate_memory_bus_width(prop.name);
        if (memory_bus_width_bits > 0) {
            // 已从GPU名称推断
        } else {
            // 如果无法推断，尝试其他方法或使用默认值
            // 可以根据计算能力和显存大小估算
            if (HAS_FEATURE(prop, 12, 0)) {
                // Blackwell架构，根据显存大小估算
                if (prop.totalGlobalMem >= 16LL * 1024 * 1024 * 1024) {
                    memory_bus_width_bits = 256;  // 高端型号
                } else {
                    memory_bus_width_bits = 128;  // 中端型号
                }
            } else if (HAS_FEATURE(prop, 9, 0)) {
                // Ada架构
                if (prop.totalGlobalMem >= 20LL * 1024 * 1024 * 1024) {
                    memory_bus_width_bits = 384;  // RTX 4090
                } else if (prop.totalGlobalMem >= 15LL * 1024 * 1024 * 1024) {
                    memory_bus_width_bits = 256;  // RTX 4080
                } else {
                    memory_bus_width_bits = 192;  // RTX 4070/4060
                }
            } else if (HAS_FEATURE(prop, 8, 0)) {
                // Ampere架构
                if (prop.totalGlobalMem >= 20LL * 1024 * 1024 * 1024) {
                    memory_bus_width_bits = 384;  // RTX 3090/A100
                } else if (prop.totalGlobalMem >= 10LL * 1024 * 1024 * 1024) {
                    memory_bus_width_bits = 320;  // RTX 3080
                } else {
                    memory_bus_width_bits = 256;  // RTX 3070
                }
            }
        }
    #endif
    
    if (memory_clock_rate_khz > 0 && memory_bus_width_bits > 0) {
        double peak_bandwidth = calculate_peak_memory_bandwidth(memory_clock_rate_khz, memory_bus_width_bits);
        printf("  - 理论峰值带宽: %.2f GB/s\n", peak_bandwidth);
        printf("  - 内存时钟频率: %.2f GHz\n", (double)memory_clock_rate_khz / 1e6);
        printf("  - 内存总线宽度: %d bits\n", memory_bus_width_bits);
        
        // 计算算术强度阈值
        printf("\n");
        printf("算术强度阈值 (Arithmetic Intensity Threshold):\n");
        if (peak_bandwidth > 0) {
            double ai_threshold_fp32 = peak_fp32 / peak_bandwidth;  // FLOPS/Byte
            double ai_threshold_fp16 = peak_fp16 / peak_bandwidth;
            printf("  - FP32 阈值: %.2f FLOPS/Byte\n", ai_threshold_fp32);
            printf("  - FP16 阈值: %.2f FLOPS/Byte\n", ai_threshold_fp16);
            printf("  - 说明: 当算术强度 > 阈值时，计算受限；否则内存受限\n");
        }
    } else {
        printf("  - 理论峰值带宽: 不可用（需要内存时钟频率和总线宽度）\n");
        if (memory_clock_rate_khz > 0) {
            printf("  - 内存时钟频率: %.2f GHz（从nvidia-smi获取）\n", (double)memory_clock_rate_khz / 1e6);
        }
        if (memory_bus_width_bits > 0) {
            printf("  - 内存总线宽度: %d bits（从GPU型号推断）\n", memory_bus_width_bits);
        }
        printf("  - 提示: 根据 GPU 型号查找官方规格以获取准确值\n");
    }
    
    // 算术强度阈值已在内存带宽部分计算
    printf("\n");
}

int main(int argc, char** argv) {
    int device_index = 0;
    
    // 解析命令行参数
    if (argc > 1) {
        device_index = atoi(argv[1]);
    }
    
    print_separator(80);
    printf("GPU 信息 (CUDA Runtime API)\n");
    print_separator(80);
    printf("设备索引: %d\n\n", device_index);
    
    // 检查 CUDA 是否可用
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    
    if (device_count == 0) {
        printf("错误: 未检测到 CUDA 设备\n");
        return 1;
    }
    
    if (device_index >= device_count) {
        printf("错误: 设备索引 %d 超出范围（共有 %d 个设备）\n", device_index, device_count);
        return 1;
    }
    
    // 设置设备
    CUDA_CHECK(cudaSetDevice(device_index));
    
    // 获取设备属性
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_index));
    
    // 基本信息
    printf("设备名称: %s\n", prop.name);
    printf("计算能力: %d.%d\n", prop.major, prop.minor);
    printf("设备总数: %d\n", device_count);
    printf("\n");
    
    // 内存信息
    printf("内存信息:\n");
    printf("  - 全局内存总量: %.2f GB (%.0f MB)\n", 
           prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0),
           prop.totalGlobalMem / (1024.0 * 1024.0));
    
    size_t free_mem, total_mem;
    cudaError_t mem_info_err = cudaMemGetInfo(&free_mem, &total_mem);
    if (mem_info_err == cudaSuccess) {
        printf("  - 当前可用内存: %.2f GB (%.0f MB)\n",
               free_mem / (1024.0 * 1024.0 * 1024.0),
               free_mem / (1024.0 * 1024.0));
        printf("  - 当前已用内存: %.2f GB (%.0f MB)\n",
               (total_mem - free_mem) / (1024.0 * 1024.0 * 1024.0),
               (total_mem - free_mem) / (1024.0 * 1024.0));
    } else {
        printf("  - 当前内存信息: 无法获取 (%s)\n", cudaGetErrorString(mem_info_err));
    }
    printf("\n");
    
    // 多处理器信息
    printf("多处理器 (SM) 信息:\n");
    printf("  - SM 数量: %d\n", prop.multiProcessorCount);
    if (prop.maxThreadsPerMultiProcessor > 0) {
        printf("  - 每个 SM 的最大线程数: %d\n", prop.maxThreadsPerMultiProcessor);
    } else {
        printf("  - 每个 SM 的最大线程数: 不可用\n");
    }
    printf("  - 每个线程块的最大线程数: %d\n", prop.maxThreadsPerBlock);
    printf("  - Warp 大小: %d\n", prop.warpSize);
    printf("\n");
    
    // 寄存器信息
    printf("寄存器信息:\n");
    if (prop.regsPerMultiprocessor > 0) {
        printf("  - 每个 SM 的最大寄存器数: %d\n", prop.regsPerMultiprocessor);
    } else {
        printf("  - 每个 SM 的最大寄存器数: 不可用\n");
    }
    if (prop.regsPerBlock > 0) {
        printf("  - 每个线程块的最大寄存器数: %d\n", prop.regsPerBlock);
    } else {
        printf("  - 每个线程块的最大寄存器数: 不可用\n");
    }
    printf("\n");
    
    // 共享内存信息
    printf("共享内存信息:\n");
    if (prop.sharedMemPerMultiprocessor > 0) {
        printf("  - 每个 SM 的共享内存总量: %.2f KB (%zu 字节)\n",
               prop.sharedMemPerMultiprocessor / 1024.0,
               (size_t)prop.sharedMemPerMultiprocessor);
    } else {
        printf("  - 每个 SM 的共享内存总量: 不可用\n");
    }
    if (prop.sharedMemPerBlock > 0) {
        printf("  - 每个线程块的共享内存: %.2f KB (%zu 字节)\n",
               prop.sharedMemPerBlock / 1024.0,
               (size_t)prop.sharedMemPerBlock);
    } else {
        printf("  - 每个线程块的共享内存: 不可用\n");
    }
    
    // sharedMemPerBlockOptin 在某些GPU上可能不存在，需要检查
    // 这个字段在CUDA 9.0+中引入，但某些GPU可能不支持
    // 使用条件编译和运行时检查
    #if defined(CUDA_VERSION) && CUDA_VERSION >= 9000
        if (prop.sharedMemPerBlockOptin > 0) {
            printf("  - 共享内存类型: 可配置\n");
        } else {
            printf("  - 共享内存类型: 固定\n");
        }
    #elif defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ >= 9
        if (prop.sharedMemPerBlockOptin > 0) {
            printf("  - 共享内存类型: 可配置\n");
        } else {
            printf("  - 共享内存类型: 固定\n");
        }
    #else
        printf("  - 共享内存类型: 固定（旧版CUDA）\n");
    #endif
    printf("\n");
    
    // L2 缓存信息（仅在支持的情况下显示）
    // l2CacheSize 在 CUDA 11.0+ 和计算能力 8.0+ (Ampere) 中引入
    // 注意：需要同时检查CUDA版本和计算能力
    #if defined(CUDA_VERSION) && CUDA_VERSION >= 11000
        // CUDA 11.0+ 支持 l2CacheSize 字段
        if (HAS_FEATURE(prop, 8, 0) && prop.l2CacheSize > 0) {
            printf("L2 缓存信息:\n");
            printf("  - L2 缓存大小: %.2f MB (%d 字节)\n",
                   prop.l2CacheSize / (1024.0 * 1024.0),
                   prop.l2CacheSize);
            printf("\n");
        }
    #endif
    
    // 线程块配置
    printf("线程块配置:\n");
    printf("  - 最大线程块维度: (%d, %d, %d)\n",
           prop.maxThreadsDim[0], prop.maxThreadsDim[1], prop.maxThreadsDim[2]);
    printf("  - 最大网格维度: (%d, %d, %d)\n",
           prop.maxGridSize[0], prop.maxGridSize[1], prop.maxGridSize[2]);
    printf("\n");
    
    // 内存带宽信息
    // 注意：memoryClockRate 和 memoryBusWidth 在某些CUDA版本中可能不存在
    // 使用条件编译保护
    printf("内存带宽信息:\n");
    #ifdef __CUDACC__
        // 检查字段是否存在（通过检查CUDA版本）
        // 在CUDA 12.0+中，这些字段可能被移除
        #if defined(CUDA_VERSION) && CUDA_VERSION < 12000
            if (prop.memoryClockRate > 0) {
                printf("  - 内存时钟频率: %.2f GHz\n", prop.memoryClockRate / 1e6);
            } else {
                printf("  - 内存时钟频率: 不可用\n");
            }
            if (prop.memoryBusWidth > 0) {
                printf("  - 内存总线宽度: %d bits\n", prop.memoryBusWidth);
                if (prop.memoryClockRate > 0) {
                    double bandwidth_gb = 2.0 * prop.memoryClockRate * prop.memoryBusWidth / 8.0 / 1e6;
                    printf("  - 理论内存带宽: %.2f GB/s\n", bandwidth_gb);
                }
            } else {
                printf("  - 内存总线宽度: 不可用\n");
            }
        #else
            // CUDA 12.0+ 中这些字段可能不存在，使用替代方法或跳过
            printf("  - 内存时钟频率: 不可用（CUDA 12.0+ 中已移除）\n");
            printf("  - 内存总线宽度: 不可用（CUDA 12.0+ 中已移除）\n");
            printf("  - 提示: 使用 nvidia-smi 查看内存带宽信息\n");
        #endif
    #else
        printf("  - 内存时钟频率: 不可用\n");
        printf("  - 内存总线宽度: 不可用\n");
    #endif
    printf("\n");
    
    // 其他特性
    printf("设备特性:\n");
    printf("  - 支持统一内存: %s\n", prop.unifiedAddressing ? "是" : "否");
    printf("  - 支持并发内核: %s\n", prop.concurrentKernels ? "是" : "否");
    printf("  - 支持 ECC: %s\n", prop.ECCEnabled ? "是" : "否");
    
    // computeMode 在某些CUDA版本中可能不存在
    printf("  - 计算模式: ");
    #if defined(CUDA_VERSION) && CUDA_VERSION < 12000
        switch (prop.computeMode) {
            case cudaComputeModeDefault:
                printf("默认（多个线程可以使用）\n");
                break;
            case cudaComputeModeExclusive:
                printf("独占（一个线程可以使用）\n");
                break;
            case cudaComputeModeProhibited:
                printf("禁止（不能使用）\n");
                break;
            case cudaComputeModeExclusiveProcess:
                printf("独占进程（一个进程可以使用）\n");
                break;
            default:
                printf("未知\n");
        }
    #else
        // CUDA 12.0+ 中 computeMode 可能不存在
        printf("不可用（CUDA 12.0+ 中已移除）\n");
    #endif
    printf("\n");
    
    // CUDA 版本信息
    int runtime_version, driver_version;
    cudaError_t runtime_err = cudaRuntimeGetVersion(&runtime_version);
    cudaError_t driver_err = cudaDriverGetVersion(&driver_version);
    
    printf("CUDA 版本信息:\n");
    if (runtime_err == cudaSuccess) {
        printf("  - Runtime 版本: %d.%d\n", runtime_version / 1000, (runtime_version % 100) / 10);
    } else {
        printf("  - Runtime 版本: 无法获取 (%s)\n", cudaGetErrorString(runtime_err));
    }
    if (driver_err == cudaSuccess) {
        printf("  - Driver 版本: %d.%d\n", driver_version / 1000, (driver_version % 100) / 10);
    } else {
        printf("  - Driver 版本: 无法获取 (%s)\n", cudaGetErrorString(driver_err));
    }
    printf("\n");
    
    print_separator(80);
    printf("\n");
    
    // Roofline 模型分析
    print_roofline_model(prop);
    
    print_separator(80);
    printf("GPU 信息获取完成\n");
    print_separator(80);
    
    return 0;
}
