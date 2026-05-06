#include <stdio.h>
#include <stdlib.h>

#define BLOCK_SIZE 256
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

// Parallel Sum Reduction using Shared Memory
__global__ void sumReduction(float *input, float *output, int n)
{
    __shared__ float partialSum[BLOCK_SIZE];

    unsigned int tid = threadIdx.x;
    unsigned int start = 2 * blockIdx.x * blockDim.x;

    // Load elements into shared memory (with bounds checking)
    partialSum[tid] = (start + tid < n) ? input[start + tid] : 0.0f;
    partialSum[tid] += (start + blockDim.x + tid < n) ? input[start + blockDim.x + tid] : 0.0f;
    __syncthreads();

    // Tree reduction in shared memory
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (tid < stride)
        {
            partialSum[tid] += partialSum[tid + stride];
        }
        __syncthreads();
    }

    // Write the block's total to global memory
    if (tid == 0)
    {
        output[blockIdx.x] = partialSum[0];
    }
}

int main()
{
    int size = NUM_ELEMENTS * sizeof(float);
    float *h_input = (float *)malloc(size);
    for (int i = 0; i < NUM_ELEMENTS; i++)
        h_input[i] = 1.0f; // Sum should be exactly 1000000

    float *d_input, *d_output;
    int grid = (NUM_ELEMENTS + (BLOCK_SIZE * 2) - 1) / (BLOCK_SIZE * 2);

    CUDA_CHECK(cudaMalloc((void **)&d_input, size));
    CUDA_CHECK(cudaMalloc((void **)&d_output, grid * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_input, h_input, size, cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    sumReduction<<<grid, BLOCK_SIZE>>>(d_input, d_output, NUM_ELEMENTS);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    // Sum the partial block results on the CPU
    float *h_output = (float *)malloc(grid * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_output, d_output, grid * sizeof(float), cudaMemcpyDeviceToHost));

    float final_sum = 0;
    for (int i = 0; i < grid; i++)
        final_sum += h_output[i];

    printf("Q4: Parallel Sum Reduction | Elements: %d | Final Sum: %.0f | Kernel Time: %f ms\n", NUM_ELEMENTS, final_sum, milliseconds);

    free(h_input);
    free(h_output);
    cudaFree(d_input);
    cudaFree(d_output);
    return 0;
}