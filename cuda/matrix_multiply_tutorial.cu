#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <string.h>

#define TILE_SIZE 16
#define BLOCK_SIZE 256
#define WARMUP_RUNS 10
#define BENCHMARK_RUNS 100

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
// 场景1：Naive实现（基准版本）
// ============================================================================
__global__ void matrix_multiply_naive(const float* __restrict__ A,
                                      const float* __restrict__ B,
                                      float* C,
                                      int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; k++) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

// ============================================================================
// 场景2：共享内存Tile（基本版本）
// ============================================================================
__global__ void matrix_multiply_tile(const float* __restrict__ A,
                                     const float* __restrict__ B,
                                     float* C,
                                     int M, int N, int K) {
    __shared__ float tileA[TILE_SIZE][TILE_SIZE];
    __shared__ float tileB[TILE_SIZE][TILE_SIZE];
    
    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;
    
    float sum = 0.0f;
    
    for (int tile = 0; tile < (K + TILE_SIZE - 1) / TILE_SIZE; tile++) {
        // 协作加载tile到共享内存
        int aRow = blockIdx.y * TILE_SIZE + threadIdx.y;
        int aCol = tile * TILE_SIZE + threadIdx.x;
        int bRow = tile * TILE_SIZE + threadIdx.y;
        int bCol = blockIdx.x * TILE_SIZE + threadIdx.x;
        
        if (aRow < M && aCol < K) {
            tileA[threadIdx.y][threadIdx.x] = A[aRow * K + aCol];
        } else {
            tileA[threadIdx.y][threadIdx.x] = 0.0f;
        }
        
        if (bRow < K && bCol < N) {
            tileB[threadIdx.y][threadIdx.x] = B[bRow * N + bCol];
        } else {
            tileB[threadIdx.y][threadIdx.x] = 0.0f;
        }
        
        __syncthreads();
        
        // 计算点积
        for (int k = 0; k < TILE_SIZE; k++) {
            sum += tileA[threadIdx.y][k] * tileB[k][threadIdx.x];
        }
        
        __syncthreads();
    }
    
    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}


// ============================================================================
// 辅助函数
// ============================================================================
void init_matrix(float* matrix, int rows, int cols, float value) {
    for (int i = 0; i < rows * cols; i++) {
        matrix[i] = value;
    }
}

void init_matrix_random(float* matrix, int rows, int cols) {
    for (int i = 0; i < rows * cols; i++) {
        matrix[i] = (float)rand() / RAND_MAX;
    }
}

// CPU参考实现
void matrix_multiply_cpu(const float* A, const float* B, float* C,
                         int M, int N, int K) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

// 验证结果
bool verify_result(const float* C_gpu, const float* C_cpu, int M, int N, float tolerance = 1e-3f) {
    for (int i = 0; i < M * N; i++) {
        float diff = fabs(C_gpu[i] - C_cpu[i]);
        float rel_diff = diff / (fabs(C_cpu[i]) + 1e-6f);
        if (rel_diff > tolerance) {
            printf("Mismatch at [%d]: GPU=%.6f, CPU=%.6f, diff=%.6f\n",
                   i, C_gpu[i], C_cpu[i], diff);
            return false;
        }
    }
    return true;
}

// ============================================================================
// 性能测试函数
// ============================================================================
struct KernelInfo {
    void (*kernel)(const float*, const float*, float*, int, int, int);
    const char* name;
    dim3 block_size;
};

double benchmark_kernel(KernelInfo& info,
                       const float* d_A, const float* d_B, float* d_C,
                       int M, int N, int K, dim3 grid_size) {
    // Warmup
    for (int i = 0; i < WARMUP_RUNS; i++) {
        CUDA_CHECK(cudaMemset(d_C, 0, M * N * sizeof(float)));
        info.kernel<<<grid_size, info.block_size>>>(d_A, d_B, d_C, M, N, K);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < BENCHMARK_RUNS; i++) {
        CUDA_CHECK(cudaMemset(d_C, 0, M * N * sizeof(float)));
        info.kernel<<<grid_size, info.block_size>>>(d_A, d_B, d_C, M, N, K);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
    double avg_time_ms = elapsed_ms / BENCHMARK_RUNS;
    
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    
    // 计算GFLOPS
    double gflops = (2.0 * M * N * K) / (avg_time_ms / 1000.0) / 1e9;
    
    printf("  %-35s: %.4f ms, %.2f GFLOPS\n", info.name, avg_time_ms, gflops);
    
    if (log_file) {
        fprintf(log_file, "  %-35s: %.4f ms, %.2f GFLOPS\n", info.name, avg_time_ms, gflops);
        fflush(log_file);
    }
    
    return avg_time_ms;
}

// ============================================================================
// 主函数
// ============================================================================
int main(int argc, char** argv) {
    int M = 512, N = 512, K = 512;  // 默认512x512
    const char* log_filename = "matrix_multiply_results.log";
    
    if (argc > 1) M = atoi(argv[1]);
    if (argc > 2) N = atoi(argv[2]);
    if (argc > 3) K = atoi(argv[3]);
    if (argc > 4) log_filename = argv[4];
    
    log_file = fopen(log_filename, "w");
    if (log_file) {
        time_t now = time(NULL);
        fprintf(log_file, "========================================\n");
        fprintf(log_file, "Matrix Multiply Optimization Benchmark: %s", ctime(&now));
        fprintf(log_file, "========================================\n");
        fflush(log_file);
    }
    
    printf("========================================\n");
    printf("CUDA Matrix Multiply Optimization Benchmark\n");
    printf("========================================\n");
    printf("Matrix size: %dx%d x %dx%d\n", M, K, K, N);
    printf("Tile size: %dx%d\n", TILE_SIZE, TILE_SIZE);
    printf("Warmup runs: %d\n", WARMUP_RUNS);
    printf("Benchmark runs: %d\n", BENCHMARK_RUNS);
    printf("========================================\n\n");
    
    if (log_file) {
        fprintf(log_file, "Matrix size: %dx%d x %dx%d\n", M, K, K, N);
        fprintf(log_file, "Tile size: %dx%d\n", TILE_SIZE, TILE_SIZE);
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
    float* h_A = (float*)malloc(M * K * sizeof(float));
    float* h_B = (float*)malloc(K * N * sizeof(float));
    float* h_C = (float*)malloc(M * N * sizeof(float));
    float* h_C_ref = (float*)malloc(M * N * sizeof(float));
    
    // 初始化数据
    init_matrix_random(h_A, M, K);
    init_matrix_random(h_B, K, N);
    
    // CPU参考实现
    printf("Computing CPU reference...\n");
    matrix_multiply_cpu(h_A, h_B, h_C_ref, M, N, K);
    printf("CPU reference completed.\n\n");
    
    // 分配设备内存
    float* d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, K * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_A, h_A, M * K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, K * N * sizeof(float), cudaMemcpyHostToDevice));
    
    // 计算grid和block大小
    dim3 block_size(TILE_SIZE, TILE_SIZE);
    dim3 grid_size((N + TILE_SIZE - 1) / TILE_SIZE, (M + TILE_SIZE - 1) / TILE_SIZE);
    
    printf("Grid size: (%d, %d), Block size: (%d, %d)\n\n",
           grid_size.x, grid_size.y, block_size.x, block_size.y);
    
    printf("Performance Results:\n");
    printf("----------------------------------------\n");
    
    if (log_file) {
        fprintf(log_file, "Performance Results:\n");
        fprintf(log_file, "----------------------------------------\n");
        fflush(log_file);
    }
    
    // 场景1：Naive
    KernelInfo naive = {matrix_multiply_naive, "1. Naive (baseline)", block_size};
    double time_naive = benchmark_kernel(naive, d_A, d_B, d_C, M, N, K, grid_size);
    
    // 验证naive结果
    CUDA_CHECK(cudaMemcpy(h_C, d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost));
    if (!verify_result(h_C, h_C_ref, M, N)) {
        printf("  WARNING: Naive result verification failed!\n");
    }
    
    // 场景2：Tile
    KernelInfo tile = {matrix_multiply_tile, "2. Tile (basic)", block_size};
    double time_tile = benchmark_kernel(tile, d_A, d_B, d_C, M, N, K, grid_size);
    
    // 验证tile结果
    CUDA_CHECK(cudaMemcpy(h_C, d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost));
    if (!verify_result(h_C, h_C_ref, M, N)) {
        printf("  WARNING: Tile result verification failed!\n");
    }
    
    printf("\n");
    printf("Performance Comparison (relative to Naive):\n");
    printf("----------------------------------------\n");
    printf("  Naive (baseline)           : 1.00x\n");
    printf("  Tile (basic)               : %.2fx\n", time_naive / time_tile);
    printf("\n");
    
    if (log_file) {
        fprintf(log_file, "\nPerformance Comparison (relative to Naive):\n");
        fprintf(log_file, "----------------------------------------\n");
        fprintf(log_file, "  Naive (baseline)           : 1.00x\n");
        fprintf(log_file, "  Tile (basic)               : %.2fx\n", time_naive / time_tile);
        fprintf(log_file, "========================================\n\n");
        fclose(log_file);
    }
    
    // 清理
    free(h_A);
    free(h_B);
    free(h_C);
    free(h_C_ref);
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    
    printf("Benchmark completed successfully!\n");
    printf("Results saved to %s\n", log_filename);
    
    return 0;
}

