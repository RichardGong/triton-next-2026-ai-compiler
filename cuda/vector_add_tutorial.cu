#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <string.h>

#define BLOCK_SIZE 256
#define WARMUP_RUNS 10
#define BENCHMARK_RUNS 500

// 错误检查宏
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(1); \
        } \
    } while(0)

// 日志文件指针
static FILE* log_file = NULL;

// ============================================================================
// Kernel 1: Naive实现（最简单的模型）
// ============================================================================
// 这是最基础的向量加法实现，每个线程处理一个元素
__global__ void vector_add_naive(const float* __restrict__ a, 
                                 const float* __restrict__ b, 
                                 float* c, 
                                 int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}

// ============================================================================
// Kernel 2: Strided访问模式
// ============================================================================
// 使用stride模式，每个线程处理多个元素，可以更好地利用内存带宽
__global__ void vector_add_strided(const float* __restrict__ a, 
                                   const float* __restrict__ b, 
                                   float* c, 
                                   int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;  // 总线程数
    
    // 每个线程处理多个元素，步长为stride
    for (int i = idx; i < n; i += stride) {
        c[i] = a[i] + b[i];
    }
}

// ============================================================================
// 辅助函数
// ============================================================================
void init_data(float* data, int n, float value) {
    for (int i = 0; i < n; i++) {
        data[i] = value;
    }
}

// CPU参考实现
void vector_add_cpu(const float* a, const float* b, float* c, int n) {
    for (int i = 0; i < n; i++) {
        c[i] = a[i] + b[i];
    }
}

// 验证结果
bool verify_result(const float* c_gpu, const float* c_cpu, int n, float tolerance = 1e-3f) {
    for (int i = 0; i < n; i++) {
        float diff = fabs(c_gpu[i] - c_cpu[i]);
        if (diff > tolerance) {
            printf("Mismatch at [%d]: GPU=%.6f, CPU=%.6f, diff=%.6f\n",
                   i, c_gpu[i], c_cpu[i], diff);
            return false;
        }
    }
    return true;
}

// ============================================================================
// 性能测试函数
// ============================================================================
struct KernelInfo {
    void (*kernel)(const float*, const float*, float*, int);
    const char* name;
    int block_size;
};

double benchmark_kernel(KernelInfo& info,
                       const float* d_a, const float* d_b, float* d_c,
                       int n, int num_blocks) {
    // Warmup
    for (int i = 0; i < WARMUP_RUNS; i++) {
        CUDA_CHECK(cudaMemset(d_c, 0, n * sizeof(float)));
        info.kernel<<<num_blocks, info.block_size>>>(d_a, d_b, d_c, n);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < BENCHMARK_RUNS; i++) {
        CUDA_CHECK(cudaMemset(d_c, 0, n * sizeof(float)));
        info.kernel<<<num_blocks, info.block_size>>>(d_a, d_b, d_c, n);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
    double avg_time_ms = elapsed_ms / BENCHMARK_RUNS;
    
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    
    // 验证结果
    CUDA_CHECK(cudaMemset(d_c, 0, n * sizeof(float)));
    info.kernel<<<num_blocks, info.block_size>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // 计算吞吐量：读取a和b，写入c，共3次内存访问
    double data_size_gb = (double)n * 3 * sizeof(float) / (1024.0 * 1024.0 * 1024.0);
    double throughput_gbs = data_size_gb / (avg_time_ms / 1000.0);
    
    printf("  %-35s: %.4f ms, %.2f GB/s\n", info.name, avg_time_ms, throughput_gbs);
    
    if (log_file) {
        fprintf(log_file, "  %-35s: %.4f ms, %.2f GB/s\n", info.name, avg_time_ms, throughput_gbs);
        fflush(log_file);
    }
    
    return avg_time_ms;
}

// ============================================================================
// 主函数
// ============================================================================
int main(int argc, char** argv) {
    int n = 1048576;  // 默认1M元素
    const char* log_filename = "vector_add_results.log";
    
    if (argc > 1) {
        n = atoi(argv[1]);
    }
    if (argc > 2) {
        log_filename = argv[2];
    }
    
    log_file = fopen(log_filename, "w");
    if (log_file) {
        time_t now = time(NULL);
        fprintf(log_file, "========================================\n");
        fprintf(log_file, "Vector Add Tutorial Benchmark: %s", ctime(&now));
        fprintf(log_file, "========================================\n");
        fflush(log_file);
    }
    
    printf("========================================\n");
    printf("CUDA Vector Add Tutorial\n");
    printf("========================================\n");
    printf("Vector size: %d elements (%.2f MB)\n", n, n * sizeof(float) * 3 / (1024.0 * 1024.0));
    printf("Block size: %d threads\n", BLOCK_SIZE);
    printf("Warmup runs: %d\n", WARMUP_RUNS);
    printf("Benchmark runs: %d\n", BENCHMARK_RUNS);
    printf("========================================\n\n");
    
    if (log_file) {
        fprintf(log_file, "Vector size: %d elements (%.2f MB)\n", n, n * sizeof(float) * 3 / (1024.0 * 1024.0));
        fprintf(log_file, "Block size: %d threads\n", BLOCK_SIZE);
        fprintf(log_file, "Warmup runs: %d\n", WARMUP_RUNS);
        fprintf(log_file, "Benchmark runs: %d\n", BENCHMARK_RUNS);
        fprintf(log_file, "========================================\n\n");
        fflush(log_file);
    }
    
    // 检查GPU
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
    printf("\n");
    
    // 分配主机内存
    float* h_a = (float*)malloc(n * sizeof(float));
    float* h_b = (float*)malloc(n * sizeof(float));
    float* h_c = (float*)malloc(n * sizeof(float));
    float* h_c_ref = (float*)malloc(n * sizeof(float));
    
    // 初始化数据
    init_data(h_a, n, 1.0f);
    init_data(h_b, n, 2.0f);
    
    // CPU参考实现
    printf("Computing CPU reference...\n");
    vector_add_cpu(h_a, h_b, h_c_ref, n);
    printf("CPU reference completed.\n\n");
    
    // 分配设备内存
    float* d_a, *d_b, *d_c;
    CUDA_CHECK(cudaMalloc(&d_a, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c, n * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_a, h_a, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, n * sizeof(float), cudaMemcpyHostToDevice));
    
    int num_blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    printf("Performance Results:\n");
    printf("----------------------------------------\n");
    
    if (log_file) {
        fprintf(log_file, "Performance Results:\n");
        fprintf(log_file, "----------------------------------------\n");
        fflush(log_file);
    }
    
    // Kernel 1: Naive
    KernelInfo naive = {vector_add_naive, "1. Naive (simplest model)", BLOCK_SIZE};
    double time_naive = benchmark_kernel(naive, d_a, d_b, d_c, n, num_blocks);
    
    // 验证naive结果
    CUDA_CHECK(cudaMemcpy(h_c, d_c, n * sizeof(float), cudaMemcpyDeviceToHost));
    if (!verify_result(h_c, h_c_ref, n)) {
        printf("  WARNING: Naive result verification failed!\n");
    }
    
    // Kernel 2: Strided
    KernelInfo strided = {vector_add_strided, "2. Strided (strided model)", BLOCK_SIZE};
    double time_strided = benchmark_kernel(strided, d_a, d_b, d_c, n, num_blocks);
    
    // 验证strided结果
    CUDA_CHECK(cudaMemcpy(h_c, d_c, n * sizeof(float), cudaMemcpyDeviceToHost));
    if (!verify_result(h_c, h_c_ref, n)) {
        printf("  WARNING: Strided result verification failed!\n");
    }
    
    printf("\n");
    printf("Performance Comparison (relative to Naive):\n");
    printf("----------------------------------------\n");
    printf("  Naive (baseline)           : 1.00x\n");
    printf("  Strided                    : %.2fx\n", time_naive / time_strided);
    printf("\n");
    
    if (log_file) {
        fprintf(log_file, "\nPerformance Comparison (relative to Naive):\n");
        fprintf(log_file, "----------------------------------------\n");
        fprintf(log_file, "  Naive (baseline)           : 1.00x\n");
        fprintf(log_file, "  Strided                    : %.2fx\n", time_naive / time_strided);
        fprintf(log_file, "========================================\n\n");
        fclose(log_file);
    }
    
    // 清理
    free(h_a);
    free(h_b);
    free(h_c);
    free(h_c_ref);
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    
    printf("Benchmark completed successfully!\n");
    printf("Results saved to %s\n", log_filename);
    
    return 0;
}
