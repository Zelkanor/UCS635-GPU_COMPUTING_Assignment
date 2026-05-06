#include <stdio.h>
#include <curand.h>

#define TILE_WIDTH 16
#define N 1024

// GPU Error Handling Macro
#define CUDA_CHECK(call)                                                                       \
    {                                                                                          \
        cudaError_t err = call;                                                                \
        if (err != cudaSuccess)                                                                \
        {                                                                                      \
            printf("CUDA Error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE);                                                                \
        }                                                                                      \
    }

// Shared Memory Tiled Matrix Multiplication Kernel
__global__ void tiledMatMul(float *A, float *B, float *C, int width)
{
    __shared__ float ds_A[TILE_WIDTH][TILE_WIDTH];
    __shared__ float ds_B[TILE_WIDTH][TILE_WIDTH];

    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int Row = by * TILE_WIDTH + ty;
    int Col = bx * TILE_WIDTH + tx;
    float sum = 0.0f;

    // Loop over the tiles of the input matrices
    for (int p = 0; p < width / TILE_WIDTH; ++p)
    {
        // Collaborative loading into shared memory
        ds_A[ty][tx] = A[Row * width + p * TILE_WIDTH + tx];
        ds_B[ty][tx] = B[(p * TILE_WIDTH + ty) * width + Col];
        __syncthreads();

        for (int i = 0; i < TILE_WIDTH; ++i)
        {
            sum += ds_A[ty][i] * ds_B[i][tx];
        }
        __syncthreads();
    }
    C[Row * width + Col] = sum;
}

int main()
{
    int size = N * N * sizeof(float);
    float *d_A, *d_B, *d_C;

    CUDA_CHECK(cudaMalloc((void **)&d_A, size));
    CUDA_CHECK(cudaMalloc((void **)&d_B, size));
    CUDA_CHECK(cudaMalloc((void **)&d_C, size));

    // Using cuRAND API to generate dataset directly on GPU
    curandGenerator_t gen;
    curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);
    curandSetPseudoRandomGeneratorSeed(gen, 1234ULL);
    curandGenerateUniform(gen, d_A, N * N);
    curandGenerateUniform(gen, d_B, N * N);

    dim3 dimGrid(N / TILE_WIDTH, N / TILE_WIDTH);
    dim3 dimBlock(TILE_WIDTH, TILE_WIDTH);

    // GPU Timing Mechanism
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    tiledMatMul<<<dimGrid, dimBlock>>>(d_A, d_B, d_C, N);
    cudaEventRecord(stop);

    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    printf("Q1: Tiled MatMul (cuRAND Data) | Size: %dx%d | Kernel Time: %f ms\n", N, N, milliseconds);

    curandDestroyGenerator(gen);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    return 0;
}