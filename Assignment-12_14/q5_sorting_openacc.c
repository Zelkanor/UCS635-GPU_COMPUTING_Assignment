#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>

#define N 16384 // Power of 2 for Bitonic Sort

double timer() {
    struct timeval tp;
    gettimeofday(&tp, NULL);
    return ((double)tp.tv_sec + (double)tp.tv_usec * 1.e-6);
}

void init_data(int *arr, int n) {
    for (int i = 0; i < n; i++) arr[i] = rand() % 100000;
}

int main() {
    int *data = (int*)malloc(N * sizeof(int));
    double start, end;

    printf("Sorting array of %d elements using OpenACC...\n\n", N);

    // ---------------------------------------------------------
    // 1. Odd-Even Sort (Parallel equivalent of Bubble Sort)
    // Standard Bubble sort cannot be parallelized without race conditions.
    // Odd-Even sort solves this by separating pairs into independent phases.
    // ---------------------------------------------------------
    init_data(data, N);
    start = timer();
    #pragma acc data copy(data[0:N])
    {
        for (int phase = 0; phase < N; phase++) {
            // Determine if we start at 0 (Even) or 1 (Odd)
            int start_idx = phase % 2;
            
            #pragma acc parallel loop
            for (int i = start_idx; i < N - 1; i += 2) {
                if (data[i] > data[i+1]) {
                    int tmp = data[i];
                    data[i] = data[i+1];
                    data[i+1] = tmp;
                }
            }
        }
    }
    end = timer();
    printf("Odd-Even Sort Time: %f seconds\n", (end - start));

    // ---------------------------------------------------------
    // 2. Bitonic Sort (Highly efficient GPU parallel sort)
    // ---------------------------------------------------------
    init_data(data, N);
    start = timer();
    #pragma acc data copy(data[0:N])
    {
        // Outer loops dictate the sorting network structure (sequential)
        for (int k = 2; k <= N; k *= 2) {
            for (int j = k >> 1; j > 0; j = j >> 1) {
                
                // Inner loop performs the comparisons completely in parallel
                #pragma acc parallel loop
                for (int i = 0; i < N; i++) {
                    int ixj = i ^ j;
                    if (ixj > i) {
                        if ((i & k) == 0) {
                            if (data[i] > data[ixj]) {
                                int tmp = data[i]; data[i] = data[ixj]; data[ixj] = tmp;
                            }
                        } else {
                            if (data[i] < data[ixj]) {
                                int tmp = data[i]; data[i] = data[ixj]; data[ixj] = tmp;
                            }
                        }
                    }
                }
            }
        }
    }
    end = timer();
    printf("Bitonic Sort Time:  %f seconds\n", (end - start));

    free(data);
    return 0;
}