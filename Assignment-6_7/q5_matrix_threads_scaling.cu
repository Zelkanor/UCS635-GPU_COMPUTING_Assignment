#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>

#define N 2048 // Matrix dimension 2048x2048

// Kernel for Matrix Addition
__global__ void matrixAdd(float *A, float *B, float *C, int size)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < size && col < size)
    {
        int index = row * size + col;
        C[index] = A[index] + B[index];
    }
}

// Helper for high precision timing
double cpuTimer()
{
    struct timeval tp;
    gettimeofday(&tp, NULL);
    return ((double)tp.tv_sec + (double)tp.tv_usec * 1.e-6);
}

int main()
{
    int bytes = N * N * sizeof(float);
    float *h_A = (float *)malloc(bytes);
    float *h_B = (float *)malloc(bytes);
    float *d_A, *d_B, *d_C;

    // Initialize host matrices
    for (int i = 0; i < N * N; i++)
    {
        h_A[i] = 1.0f;
        h_B[i] = 2.0f;
    }

    cudaMalloc((void **)&d_A, bytes);
    cudaMalloc((void **)&d_B, bytes);
    cudaMalloc((void **)&d_C, bytes);

    cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice);

    printf("Matrix Addition (%dx%d) - Execution Time by Thread Config:\n", N, N);
    printf("----------------------------------------------------------\n");

    // We will test increasing block dimensions (threads per block)
    // 2x2=4 threads, 4x4=16 threads, 8x8=64 threads, 16x16=256 threads, 32x32=1024 threads
    int blockSizes[] = {2, 4, 8, 16, 32};

    for (int i = 0; i < 5; i++)
    {
        int dim = blockSizes[i];
        dim3 threadsPerBlock(dim, dim);
        dim3 blocksPerGrid((N + dim - 1) / dim, (N + dim - 1) / dim);

        // Warmup run (to ignore initial GPU spin-up overhead)
        matrixAdd<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
        cudaDeviceSynchronize();

        // Actual timed run
        double start = cpuTimer();
        matrixAdd<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
        cudaDeviceSynchronize(); // Wait for kernel to finish
        double end = cpuTimer();

        printf("Block Size: %2dx%-2d (Total Threads/Block: %4d) | Kernel Time: %f seconds\n",
               dim, dim, dim * dim, (end - start));
    }

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    free(h_A);
    free(h_B);

    return 0;
}