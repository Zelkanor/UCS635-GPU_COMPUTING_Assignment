#include <stdio.h>
#include <stdlib.h>

#define MASK_WIDTH 5
#define MASK_RADIUS (MASK_WIDTH / 2)
#define TILE_SIZE 256
#define NUM_ELEMENTS 1000000

#define CUDA_CHECK(call)                                                                       \
    {                                                                                          \
        cudaError_t err = call;                                                                \
        if (err != cudaSuccess)                                                                \
        {                                                                                      \
            printf("CUDA Error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE);                                                                \
        }                                                                                      \
    }

// 1D Convolution with Boundary Handling and Shared Memory Caching
__global__ void convolution_1D(float *N, float *M, float *P, int width)
{
    // Shared memory allocated for the tile PLUS the ghost cells (halos) for the mask
    __shared__ float N_ds[TILE_SIZE + MASK_WIDTH - 1];

    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load left ghost cells (Boundary condition: 0 if out of bounds)
    int halo_index_left = (blockIdx.x * blockDim.x) - MASK_RADIUS;
    if (threadIdx.x < MASK_RADIUS)
    {
        N_ds[threadIdx.x] = (halo_index_left + threadIdx.x >= 0) ? N[halo_index_left + threadIdx.x] : 0.0f;
    }

    // Load right ghost cells
    int halo_index_right = (blockIdx.x + 1) * blockDim.x;
    if (threadIdx.x < MASK_RADIUS)
    {
        N_ds[MASK_RADIUS + TILE_SIZE + threadIdx.x] = (halo_index_right + threadIdx.x < width) ? N[halo_index_right + threadIdx.x] : 0.0f;
    }

    // Load the main tile elements
    N_ds[MASK_RADIUS + threadIdx.x] = (i < width) ? N[i] : 0.0f;
    __syncthreads();

    // Compute Convolution
    if (i < width)
    {
        float pValue = 0;
        for (int j = 0; j < MASK_WIDTH; j++)
        {
            pValue += N_ds[threadIdx.x + j] * M[j];
        }
        P[i] = pValue;
    }
}

int main()
{
    float h_M[MASK_WIDTH] = {1, 2, 3, 2, 1}; // Simple blur mask
    float *d_N, *d_M, *d_P;

    CUDA_CHECK(cudaMalloc((void **)&d_N, NUM_ELEMENTS * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_M, MASK_WIDTH * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_P, NUM_ELEMENTS * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_M, h_M, MASK_WIDTH * sizeof(float), cudaMemcpyHostToDevice));

    int blocks = (NUM_ELEMENTS + TILE_SIZE - 1) / TILE_SIZE;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    convolution_1D<<<blocks, TILE_SIZE>>>(d_N, d_M, d_P, NUM_ELEMENTS);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    printf("Q7: 1D Convolution | Array Size: %d | Time: %f ms\n", NUM_ELEMENTS, milliseconds);

    cudaFree(d_N);
    cudaFree(d_M);
    cudaFree(d_P);
    return 0;
}