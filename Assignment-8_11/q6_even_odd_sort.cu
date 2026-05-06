#include <stdio.h>
#include <curand.h>

#define NUM_ELEMENTS 10240
#define THREADS_PER_BLOCK 256

#define CUDA_CHECK(call)                                                                       \
    {                                                                                          \
        cudaError_t err = call;                                                                \
        if (err != cudaSuccess)                                                                \
        {                                                                                      \
            printf("CUDA Error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE);                                                                \
        }                                                                                      \
    }

// Global Memory Even-Odd Sort Kernel
__global__ void evenOddSort(unsigned int *data, int n, int phase)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Calculate the array index based on even/odd phase
    int i = 2 * idx + phase;

    if (i < n - 1)
    {
        if (data[i] > data[i + 1])
        {
            unsigned int temp = data[i];
            data[i] = data[i + 1];
            data[i + 1] = temp;
        }
    }
}

int main()
{
    int size = NUM_ELEMENTS * sizeof(unsigned int);
    unsigned int *d_data;

    CUDA_CHECK(cudaMalloc((void **)&d_data, size));

    // Use cuRAND to populate array
    curandGenerator_t gen;
    curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);
    curandSetPseudoRandomGeneratorSeed(gen, 5678ULL);
    curandGenerate(gen, d_data, NUM_ELEMENTS);

    int threads = THREADS_PER_BLOCK;
    // We only need N/2 threads because each thread handles a pair
    int blocks = ((NUM_ELEMENTS / 2) + threads - 1) / threads;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    // N iterations of the Even-Odd phases guarantees a fully sorted array
    for (int i = 0; i < NUM_ELEMENTS; i++)
    {
        evenOddSort<<<blocks, threads>>>(d_data, NUM_ELEMENTS, i % 2);
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    printf("Q6: Global Even-Odd Sort | Elements: %d | Total Kernel Time: %f ms\n", NUM_ELEMENTS, milliseconds);

    curandDestroyGenerator(gen);
    cudaFree(d_data);
    return 0;
}