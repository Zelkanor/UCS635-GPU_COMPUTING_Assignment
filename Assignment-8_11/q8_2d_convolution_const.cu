#include <stdio.h>
#include <stdlib.h>

#define MASK_DIM 3
#define MASK_RADIUS (MASK_DIM / 2)
#define WIDTH 1024
#define HEIGHT 1024

#define CUDA_CHECK(call)                                                                       \
    {                                                                                          \
        cudaError_t err = call;                                                                \
        if (err != cudaSuccess)                                                                \
        {                                                                                      \
            printf("CUDA Error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE);                                                                \
        }                                                                                      \
    }

// 2D Mask stored in Constant Memory for ultra-fast cached broadcasting
__constant__ float M_c[MASK_DIM][MASK_DIM];

__global__ void convolution_2D_const(float *N, float *P, int width, int height)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (col < width && row < height)
    {
        float pValue = 0.0f;

        // Apply 2D Mask
        for (int maskRow = -MASK_RADIUS; maskRow <= MASK_RADIUS; maskRow++)
        {
            for (int maskCol = -MASK_RADIUS; maskCol <= MASK_RADIUS; maskCol++)
            {
                int curRow = row + maskRow;
                int curCol = col + maskCol;

                // Boundary condition check
                if (curRow > -1 && curRow < height && curCol > -1 && curCol < width)
                {
                    pValue += N[curRow * width + curCol] * M_c[maskRow + MASK_RADIUS][maskCol + MASK_RADIUS];
                }
            }
        }
        P[row * width + col] = pValue;
    }
}

int main()
{
    int size = WIDTH * HEIGHT * sizeof(float);
    float h_M[MASK_DIM][MASK_DIM] = {
        {0, 1, 0},
        {1, -4, 1}, // Simple Edge Detection Mask
        {0, 1, 0}};

    float *d_N, *d_P;
    CUDA_CHECK(cudaMalloc((void **)&d_N, size));
    CUDA_CHECK(cudaMalloc((void **)&d_P, size));

    // Copy Mask to Constant Memory
    CUDA_CHECK(cudaMemcpyToSymbol(M_c, h_M, MASK_DIM * MASK_DIM * sizeof(float)));

    dim3 dimBlock(16, 16);
    dim3 dimGrid((WIDTH + 15) / 16, (HEIGHT + 15) / 16);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    convolution_2D_const<<<dimGrid, dimBlock>>>(d_N, d_P, WIDTH, HEIGHT);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    printf("Q8: 2D Convolution (Constant Mem) | Image: %dx%d | Time: %f ms\n", WIDTH, HEIGHT, milliseconds);

    cudaFree(d_N);
    cudaFree(d_P);
    return 0;
}