#include <stdio.h>
#include <stdlib.h>

#define N 1000000

int main() {
    float *A = (float*)malloc(N * sizeof(float));
    float *B = (float*)malloc(N * sizeof(float));
    float *C = (float*)malloc(N * sizeof(float)); // For Addition
    float *D = (float*)malloc(N * sizeof(float)); // For Multiplication

    // Initialize arrays
    for (int i = 0; i < N; i++) {
        A[i] = i * 1.0f;
        B[i] = 2.0f;
    }

    printf("Performing basic arithmetic operations on %d elements using OpenACC...\n", N);

    // Using OpenACC to parallelize the vector addition and multiplication
    // The 'kernels' construct tells the compiler to find parallel loops automatically
    #pragma acc data copyin(A[0:N], B[0:N]) copyout(C[0:N], D[0:N])
    {
        // Kernel for Addition
        #pragma acc kernels
        for (int i = 0; i < N; i++) {
            C[i] = A[i] + B[i];
        }

        // Kernel for Multiplication
        #pragma acc kernels
        for (int i = 0; i < N; i++) {
            D[i] = A[i] * B[i];
        }
    }

    // Verify results
    printf("Verification index [500]:\n");
    printf("A[500] = %.1f, B[500] = %.1f\n", A[500], B[500]);
    printf("Addition (C = A + B): %.1f\n", C[500]);
    printf("Multiplication (D = A * B): %.1f\n", D[500]);

    free(A); free(B); free(C); free(D);
    return 0;
}