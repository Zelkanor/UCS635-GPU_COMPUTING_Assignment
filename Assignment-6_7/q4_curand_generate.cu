#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>

// We need these includes for CUDA's random number device APIs
#include <curand.h>
#include <curand_kernel.h>

#define MAX_NUM 100
#define NUM_ELEMENTS 1000000 // Generate 1 Million random numbers

// Kernel to initialize the curandState for each thread
__global__ void setup_kernel(curandState *state, unsigned long seed)
{
    int id = threadIdx.x + blockIdx.x * blockDim.x;

    if (id < NUM_ELEMENTS)
    {
        // seed: Same for all threads
        // sequence: Unique for each thread to ensure different numbers
        // offset: 0
        curand_init(seed, id, 0, &state[id]);
    }
}

// Kernel to generate the actual random numbers using the initialized state
__global__ void generate_kernel(curandState *state, int *result)
{
    int id = threadIdx.x + blockIdx.x * blockDim.x;

    if (id < NUM_ELEMENTS)
    {
        // Copy state to local memory for efficiency
        curandState localState = state[id];

        // Generate pseudo-random unsigned int and keep it within MAX_NUM
        result[id] = curand(&localState) % MAX_NUM;

        // Copy state back to global memory
        state[id] = localState;
    }
}

// Helper for timing
double cpuTimer()
{
    struct timeval tp;
    gettimeofday(&tp, NULL);
    return ((double)tp.tv_sec + (double)tp.tv_usec * 1.e-6);
}

int main()
{
    int *d_results;
    int *h_results;
    curandState *d_states;

    // Allocate memory on Host
    h_results = (int *)malloc(NUM_ELEMENTS * sizeof(int));

    double start_time = cpuTimer();

    // Allocate memory on Device
    cudaMalloc((void **)&d_results, NUM_ELEMENTS * sizeof(int));
    cudaMalloc((void **)&d_states, NUM_ELEMENTS * sizeof(curandState));

    int blockSize = 256;
    int gridSize = (NUM_ELEMENTS + blockSize - 1) / blockSize;

    // 1. Invoke the GPU to initialize all of the random states
    // We pass a seed of 1234. Change it for different sequences!
    setup_kernel<<<gridSize, blockSize>>>(d_states, 1234);
    cudaDeviceSynchronize();

    // 2. Invoke the GPU to generate the random numbers
    generate_kernel<<<gridSize, blockSize>>>(d_states, d_results);
    cudaDeviceSynchronize();

    // 3. Copy the random numbers back to the CPU
    cudaMemcpy(h_results, d_results, NUM_ELEMENTS * sizeof(int), cudaMemcpyDeviceToHost);

    double end_time = cpuTimer();

    printf("Successfully generated %d random numbers using cuRAND.\n", NUM_ELEMENTS);
    printf("Sample numbers: %d, %d, %d, %d, %d\n", h_results[0], h_results[1], h_results[2], h_results[3], h_results[4]);
    printf("Total Execution Time (including setup & transfer): %f seconds\n", (end_time - start_time));

    // Free memory
    cudaFree(d_results);
    cudaFree(d_states);
    free(h_results);

    return 0;
}