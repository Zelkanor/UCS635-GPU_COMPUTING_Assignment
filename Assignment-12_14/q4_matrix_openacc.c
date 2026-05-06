#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>
#include <openacc.h>

#define N 1024

// High-precision CPU timer for OpenACC regions
double timer() {
    struct timeval tp;
    gettimeofday(&tp, NULL);
    return ((double)tp.tv_sec + (double)tp.tv_usec * 1.e-6);
}

int main() {
    size_t bytes = N * N * sizeof(float);
    float *A = (float*)malloc(bytes);
    float *B = (float*)malloc(bytes);
    float *C_add = (float*)malloc(bytes);
    float *C_mul = (float*)malloc(bytes);

    // Check for GPU availability (OpenACC Error Handling Equivalent)
    if (acc_get_num_devices(acc_device_not_host) == 0) {
        printf("WARNING: No GPU found. OpenACC will fall back to slow CPU execution!\n\n");
    }

    // Generating Data Source
    for (int i = 0; i < N * N; i++) {
        A[i] = (float)(rand() % 100) / 10.0f;
        B[i] = (float)(rand() % 100) / 10.0f;
    }

    printf("Matrix Size: %dx%d\n", N, N);

    double start, end;

    // --- MATRIX ADDITION ---
    start = timer();
    #pragma acc data copyin(A[0:N*N], B[0:N*N]) copyout(C_add[0:N*N])
    {
        #pragma acc parallel loop collapse(2)
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                int idx = i * N + j;
                C_add[idx] = A[idx] + B[idx];
            }
        }
    }
    end = timer();
    printf("Matrix Addition Execution Time: %f seconds\n", (end - start));

    // --- MATRIX MULTIPLICATION ---
    start = timer();
    #pragma acc data copyin(A[0:N*N], B[0:N*N]) copyout(C_mul[0:N*N])
    {
        #pragma acc parallel loop collapse(2)
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                float sum = 0.0f;
                // Inner loop not collapsed, sequential dot product for the element
                #pragma acc loop seq
                for (int k = 0; k < N; k++) {
                    sum += A[i * N + k] * B[k * N + j];
                }
                C_mul[i * N + j] = sum;
            }
        }
    }
    end = timer();
    printf("Matrix Multiplication Execution Time: %f seconds\n", (end - start));

    free(A); free(B); free(C_add); free(C_mul);
    return 0;
}