#include <stdio.h>
#include <stdlib.h>

#define TILE_WIDTH 16
#define COARSE_FACTOR 2 // Each thread computes 2 elements
#define N 1024

#define CUDA_CHECK(call)                                                                       \
    {                                                                                          \
        cudaError_t err = call;                                                                \
        if (err != cudaSuccess)                                                                \
        {                                                                                      \
            printf("CUDA Error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE);                                                                \
        }                                                                                      \
    }

// Thread Coarsening Tiled MatMul
__global__ void coarsenedMatMul(float *A, float *B, float *C, int width)
{
    __shared__ float ds_A[TILE_WIDTH][TILE_WIDTH];
    __shared__ float ds_B[TILE_WIDTH][TILE_WIDTH];

    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int Row = by * TILE_WIDTH + ty;
    // Each block covers TILE_WIDTH * COARSE_FACTOR columns
    int ColStart = bx * TILE_WIDTH * COARSE_FACTOR + tx;

    float sum[COARSE_FACTOR] = {0.0f};

    for (int p = 0; p < width / TILE_WIDTH; ++p)
    {
        ds_A[ty][tx] = A[Row * width + p * TILE_WIDTH + tx];

        // Coarsened threads load data for B
        for (int c = 0; c < COARSE_FACTOR; ++c)
        {
            int Col = ColStart + c * TILE_WIDTH;
            ds_B[ty][tx] = B[(p * TILE_WIDTH + ty) * width + Col];
            __syncthreads();

            for (int i = 0; i < TILE_WIDTH; ++i)
            {
                sum[c] += ds_A[ty][i] * ds_B[i][tx];
            }
            __syncthreads();
        }
    }

    for (int c = 0; c < COARSE_FACTOR; ++c)
    {
        int Col = ColStart + c * TILE_WIDTH;
        C[Row * width + Col] = sum[c];
    }
}

int main()
{
    int size = N * N * sizeof(float);
    float *d_A, *d_B, *d_C;

    CUDA_CHECK(cudaMalloc((void **)&d_A, size));
    CUDA_CHECK(cudaMalloc((void **)&d_B, size));
    CUDA_CHECK(cudaMalloc((void **)&d_C, size));

    // Thread configuration: fewer threads along X due to coarsening
    dim3 dimGrid((N / (TILE_WIDTH * COARSE_FACTOR)), N / TILE_WIDTH);
    dim3 dimBlock(TILE_WIDTH, TILE_WIDTH);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    coarsenedMatMul<<<dimGrid, dimBlock>>>(d_A, d_B, d_C, N);
    cudaEventRecord(stop);

    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    printf("Q2: Thread Coarsening MatMul | Size: %dx%d | Coarse Factor: %d | Kernel Time: %f ms\n", N, N, COARSE_FACTOR, milliseconds);

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    return 0;
}