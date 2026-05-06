#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>

// Matrix size (1024x1024).
#define N 1024
#define BLOCK_SIZE 16

// CUDA Kernel for Matrix Addition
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

// CUDA Kernel for Matrix Multiplication
__global__ void matrixMul(float *A, float *B, float *C, int size)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < size && col < size)
    {
        float sum = 0.0f;
        for (int k = 0; k < size; ++k)
        {
            sum += A[row * size + k] * B[k * size + col];
        }
        C[row * size + col] = sum;
    }
}

// Helper to get time in seconds
double cpuTimer()
{
    struct timeval tp;
    gettimeofday(&tp, NULL);
    return ((double)tp.tv_sec + (double)tp.tv_usec * 1.e-6);
}

int main()
{
    int size = N * N * sizeof(float);
    float *h_A, *h_B, *h_C;
    float *d_A, *d_B, *d_C;

    // Allocate memory on the Host (CPU)
    h_A = (float *)malloc(size);
    h_B = (float *)malloc(size);
    h_C = (float *)malloc(size);

    // Initialize the matrices on the host (simulating the dataset)
    for (int i = 0; i < N * N; i++)
    {
        h_A[i] = (float)(rand() % 100) / 10.0f;
        h_B[i] = (float)(rand() % 100) / 10.0f;
    }

    // Allocate memory on the Device (GPU)
    cudaMalloc((void **)&d_A, size);
    cudaMalloc((void **)&d_B, size);
    cudaMalloc((void **)&d_C, size);

    // Grid and Block dimensions
    dim3 threadsPerBlock(BLOCK_SIZE, BLOCK_SIZE);
    dim3 blocksPerGrid((N + BLOCK_SIZE - 1) / BLOCK_SIZE, (N + BLOCK_SIZE - 1) / BLOCK_SIZE);

    printf("Matrix Size: %d x %d\n", N, N);

    // ==========================================
    // MATRIX ADDITION
    // ==========================================
    double startAdd = cpuTimer();

    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);

    matrixAdd<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
    cudaDeviceSynchronize(); // Wait for GPU to finish

    cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);

    double endAdd = cpuTimer();
    printf("Matrix Addition Total CPU Execution Time: %f seconds\n", (endAdd - startAdd));

    // ==========================================
    // MATRIX MULTIPLICATION
    // ==========================================
    double startMul = cpuTimer();

    // We already copied A and B, but let's re-copy to simulate a fresh operation
    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);

    matrixMul<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
    cudaDeviceSynchronize();

    cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);

    double endMul = cpuTimer();
    printf("Matrix Multiplication Total CPU Execution Time: %f seconds\n", (endMul - startMul));

    // Free memory
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    free(h_A);
    free(h_B);
    free(h_C);

    return 0;
}