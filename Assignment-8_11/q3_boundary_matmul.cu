#include <stdio.h>
#include <stdlib.h>

#define TILE_WIDTH 16
// Arbitrary size NOT a multiple of TILE_WIDTH to force boundary conditions
#define N 1000

#define CUDA_CHECK(call)                                                                       \
    {                                                                                          \
        cudaError_t err = call;                                                                \
        if (err != cudaSuccess)                                                                \
        {                                                                                      \
            printf("CUDA Error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE);                                                                \
        }                                                                                      \
    }

// Tiled Matrix Multiplication with Boundary Condition Handling
__global__ void boundaryMatMul(float *A, float *B, float *C, int width)
{
    __shared__ float ds_A[TILE_WIDTH][TILE_WIDTH];
    __shared__ float ds_B[TILE_WIDTH][TILE_WIDTH];

    int Row = blockIdx.y * TILE_WIDTH + threadIdx.y;
    int Col = blockIdx.x * TILE_WIDTH + threadIdx.x;

    float sum = 0.0f;

    // Loop over tiles
    for (int p = 0; p < (width + TILE_WIDTH - 1) / TILE_WIDTH; ++p)
    {
        // Boundary Check for A
        if (Row < width && (p * TILE_WIDTH + threadIdx.x) < width)
            ds_A[threadIdx.y][threadIdx.x] = A[Row * width + p * TILE_WIDTH + threadIdx.x];
        else
            ds_A[threadIdx.y][threadIdx.x] = 0.0;

        // Boundary Check for B
        if ((p * TILE_WIDTH + threadIdx.y) < width && Col < width)
            ds_B[threadIdx.y][threadIdx.x] = B[(p * TILE_WIDTH + threadIdx.y) * width + Col];
        else
            ds_B[threadIdx.y][threadIdx.x] = 0.0;

        __syncthreads();

        for (int i = 0; i < TILE_WIDTH; ++i)
        {
            sum += ds_A[threadIdx.y][i] * ds_B[i][threadIdx.x];
        }
        __syncthreads();
    }

    if (Row < width && Col < width)
    {
        C[Row * width + Col] = sum;
    }
}

int main()
{
    int size = N * N * sizeof(float);
    float *d_A, *d_B, *d_C;

    CUDA_CHECK(cudaMalloc((void **)&d_A, size));
    CUDA_CHECK(cudaMalloc((void **)&d_B, size));
    CUDA_CHECK(cudaMalloc((void **)&d_C, size));

    dim3 dimBlock(TILE_WIDTH, TILE_WIDTH);
    // Ceiling division for grid to cover non-multiples
    dim3 dimGrid((N + TILE_WIDTH - 1) / TILE_WIDTH, (N + TILE_WIDTH - 1) / TILE_WIDTH);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    boundaryMatMul<<<dimGrid, dimBlock>>>(d_A, d_B, d_C, N);
    cudaEventRecord(stop);

    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    printf("Q3: Boundary Check MatMul | Size: %dx%d (Non-Multiple) | Kernel Time: %f ms\n", N, N, milliseconds);

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    return 0;
}