#define CL_TARGET_OPENCL_VERSION 220

#ifdef __APPLE__
#include <OpenCL/cl.h>
#else
#include <CL/cl.h>
#endif

#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>

#define N 1024

// OpenCL Kernel Source Code (Written as a C string)
// Notice how __global marks memory that lives on the device, and get_global_id grabs the thread index.
const char *kernelSource = 
"__kernel void matrixAdd(__global const float *A, __global const float *B, __global float *C, int width) {\n"
"    int col = get_global_id(0);\n"
"    int row = get_global_id(1);\n"
"    if (col < width && row < width) {\n"
"        int index = row * width + col;\n"
"        C[index] = A[index] + B[index];\n"
"    }\n"
"}\n"
"\n"
"__kernel void matrixMul(__global const float *A, __global const float *B, __global float *C, int width) {\n"
"    int col = get_global_id(0);\n"
"    int row = get_global_id(1);\n"
"    if (col < width && row < width) {\n"
"        float sum = 0.0f;\n"
"        for (int k = 0; k < width; k++) {\n"
"            sum += A[row * width + k] * B[k * width + col];\n"
"        }\n"
"        C[row * width + col] = sum;\n"
"    }\n"
"}\n";

// Helper for timing
double timer() {
    struct timeval tp;
    gettimeofday(&tp, NULL);
    return ((double)tp.tv_sec + (double)tp.tv_usec * 1.e-6);
}

int main() {
    int size = N * N * sizeof(float);
    float *h_A = (float*)malloc(size);
    float *h_B = (float*)malloc(size);
    float *h_C = (float*)malloc(size);

    for(int i = 0; i < N * N; i++) {
        h_A[i] = 1.0f;
        h_B[i] = 2.0f;
    }

    // --- OpenCL Setup Boilerplate ---
    cl_platform_id platform_id = NULL;
    cl_device_id device_id = NULL;
    cl_uint ret_num_devices, ret_num_platforms;
    
    clGetPlatformIDs(1, &platform_id, &ret_num_platforms);
    clGetDeviceIDs(platform_id, CL_DEVICE_TYPE_DEFAULT, 1, &device_id, &ret_num_devices);

    cl_context context = clCreateContext(NULL, 1, &device_id, NULL, NULL, NULL);
    // Use clCreateCommandQueueWithProperties for OpenCL 2.0+
    cl_command_queue command_queue = clCreateCommandQueueWithProperties(context, device_id, 0, NULL);

    // Create Device Buffers
    cl_mem d_A = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, size, h_A, NULL);
    cl_mem d_B = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, size, h_B, NULL);
    cl_mem d_C = clCreateBuffer(context, CL_MEM_WRITE_ONLY, size, NULL, NULL);

    // Build the OpenCL Program
    cl_program program = clCreateProgramWithSource(context, 1, (const char **)&kernelSource, NULL, NULL);
    clBuildProgram(program, 1, &device_id, NULL, NULL, NULL);

    // Create Kernels
    cl_kernel kernelAdd = clCreateKernel(program, "matrixAdd", NULL);
    cl_kernel kernelMul = clCreateKernel(program, "matrixMul", NULL);

    // Set Kernel Arguments
    int width = N;
    clSetKernelArg(kernelAdd, 0, sizeof(cl_mem), (void *)&d_A);
    clSetKernelArg(kernelAdd, 1, sizeof(cl_mem), (void *)&d_B);
    clSetKernelArg(kernelAdd, 2, sizeof(cl_mem), (void *)&d_C);
    clSetKernelArg(kernelAdd, 3, sizeof(int), (void *)&width);

    clSetKernelArg(kernelMul, 0, sizeof(cl_mem), (void *)&d_A);
    clSetKernelArg(kernelMul, 1, sizeof(cl_mem), (void *)&d_B);
    clSetKernelArg(kernelMul, 2, sizeof(cl_mem), (void *)&d_C);
    clSetKernelArg(kernelMul, 3, sizeof(int), (void *)&width);

    // Configure Thread Workgroup dimensions (2D for matrices)
    size_t global_item_size[2] = {N, N}; // Global size
    size_t local_item_size[2] = {16, 16}; // Block size

    printf("OpenCL Matrix Operations Size: %dx%d\n", N, N);

    // --- MATRIX ADDITION ---
    double start = timer();
    clEnqueueNDRangeKernel(command_queue, kernelAdd, 2, NULL, global_item_size, local_item_size, 0, NULL, NULL);
    clFinish(command_queue); // Synchronize
    double end = timer();
    printf("Matrix Addition Execution Time: %f seconds\n", (end - start));

    // --- MATRIX MULTIPLICATION ---
    start = timer();
    clEnqueueNDRangeKernel(command_queue, kernelMul, 2, NULL, global_item_size, local_item_size, 0, NULL, NULL);
    clFinish(command_queue); // Synchronize
    end = timer();
    printf("Matrix Multiplication Execution Time: %f seconds\n", (end - start));

    // Read result back (just to verify cleanup)
    clEnqueueReadBuffer(command_queue, d_C, CL_TRUE, 0, size, h_C, 0, NULL, NULL);

    // Clean up
    clFlush(command_queue);
    clFinish(command_queue);
    clReleaseKernel(kernelAdd);
    clReleaseKernel(kernelMul);
    clReleaseProgram(program);
    clReleaseMemObject(d_A);
    clReleaseMemObject(d_B);
    clReleaseMemObject(d_C);
    clReleaseCommandQueue(command_queue);
    clReleaseContext(context);
    free(h_A); free(h_B); free(h_C);

    return 0;
}