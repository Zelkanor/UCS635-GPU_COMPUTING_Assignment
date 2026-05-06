#include <stdio.h>
#include <curand.h>

#define TILE_SIZE 1024 // Sort blocks of 1024 elements
#define NUM_ELEMENTS 102400

#define CUDA_CHECK(call)                                                                       \
    {                                                                                          \
        cudaError_t err = call;                                                                \
        if (err != cudaSuccess)                                                                \
        {                                                                                      \
            printf("CUDA Error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE);                                                                \
        }                                                                                      \
    }

// "Bubble Sort" using shared memory tiling.
// A pure parallel bubble sort within a block is implemented as an Odd-Even Transposition sort.
// Note: This only sorts data locally within each block tile.
__global__ void sharedBubbleSort(unsigned int *data, int n)
{
    __shared__ unsigned int tile[TILE_SIZE];

    int tx = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (idx < n)
        tile[tx] = data[idx];
    else
        tile[tx] = 0xFFFFFFFF; // Max value for padding
    __syncthreads();

    // Odd-Even (Bubble) sorting mechanism within shared memory
    for (int i = 0; i < TILE_SIZE; i++)
    {
        unsigned int temp;
        if (i % 2 == 0)
        { // Even phase
            if (tx % 2 == 0 && tx < TILE_SIZE - 1)
            {
                if (tile[tx] > tile[tx + 1])
                {
                    temp = tile[tx];
                    tile[tx] = tile[tx + 1];
                    tile[tx + 1] = temp;
                }
            }
        }
        else
        { // Odd phase
            if (tx % 2 != 0 && tx < TILE_SIZE - 1)
            {
                if (tile[tx] > tile[tx + 1])
                {
                    temp = tile[tx];
                    tile[tx] = tile[tx + 1];
                    tile[tx + 1] = temp;
                }
            }
        }
        __syncthreads(); // Synchronize after each swap phase
    }

    // Write back
    if (idx < n)
        data[idx] = tile[tx];
}

int main()
{
    int size = NUM_ELEMENTS * sizeof(unsigned int);
    unsigned int *d_data;

    CUDA_CHECK(cudaMalloc((void **)&d_data, size));

    // Generate random data using cuRAND
    curandGenerator_t gen;
    curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);
    curandSetPseudoRandomGeneratorSeed(gen, 1234ULL);
    curandGenerate(gen, d_data, NUM_ELEMENTS);

    int blocks = (NUM_ELEMENTS + TILE_SIZE - 1) / TILE_SIZE;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    sharedBubbleSort<<<blocks, TILE_SIZE>>>(d_data, NUM_ELEMENTS);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    printf("Q5: Shared Mem Bubble Sort (Local Tiles) | Elements: %d | Time: %f ms\n", NUM_ELEMENTS, milliseconds);

    curandDestroyGenerator(gen);
    cudaFree(d_data);
    return 0;
}