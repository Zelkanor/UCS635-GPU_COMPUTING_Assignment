#include <iostream>
#include <vector>
#include <omp.h>

int main()
{
    // Array large enough to clearly demonstrate the performance difference
    // between Critical and Atomic directives.
    const long ARRAY_SIZE = 10000000;
    std::vector<int> arr(ARRAY_SIZE, 1); // Array of 1s, sum should be exactly 10,000,000

    long total_sum_unsync = 0;
    long total_sum_critical = 0;
    long total_sum_atomic = 0;

    std::cout << "Calculating sum of an array of size " << ARRAY_SIZE << "...\n\n";

    // 1. UNSYNCHRONIZED (Causes Race Conditions - Incorrect Result)
    double start = omp_get_wtime();
#pragma omp parallel for
    for (long i = 0; i < ARRAY_SIZE; i++)
    {
        total_sum_unsync += arr[i]; // DANGEROUS: Race condition!
    }
    double end = omp_get_wtime();
    std::cout << "Unsynchronized Sum: " << total_sum_unsync
              << " (INCORRECT!) | Time: " << (end - start) << " sec\n";

    // 2. SYNCHRONIZED USING CRITICAL
    start = omp_get_wtime();
#pragma omp parallel for
    for (long i = 0; i < ARRAY_SIZE; i++)
    {
// Critical ensures only one thread executes this block at a time.
// It is accurate but extremely slow due to lock overhead.
#pragma omp critical
        {
            total_sum_critical += arr[i];
        }
    }
    end = omp_get_wtime();
    std::cout << "Critical Sum:       " << total_sum_critical
              << " (CORRECT)    | Time: " << (end - start) << " sec\n";

    // 3. SYNCHRONIZED USING ATOMIC
    start = omp_get_wtime();
#pragma omp parallel for
    for (long i = 0; i < ARRAY_SIZE; i++)
    {
// Atomic uses hardware-level instructions for fast, safe memory updates.
#pragma omp atomic
        total_sum_atomic += arr[i];
    }
    end = omp_get_wtime();
    std::cout << "Atomic Sum:         " << total_sum_atomic
              << " (CORRECT)    | Time: " << (end - start) << " sec\n";

    return 0;
}