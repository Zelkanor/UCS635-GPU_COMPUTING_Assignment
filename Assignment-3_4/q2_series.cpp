#include <iostream>
#include <omp.h>

int main()
{
    int series_length = 10; // Number of terms to print per series

    double start_time = omp_get_wtime();

// Use OpenMP sections to assign different tasks to different threads concurrently
#pragma omp parallel sections
    {
// Thread 1 handles the Series of 2
#pragma omp section
        {
            int thread_id = omp_get_thread_num();
            for (int i = 1; i <= series_length; i++)
            {
#pragma omp critical
                {
                    std::cout << "[Thread " << thread_id << "] Series 2: " << (2 * i) << "\n";
                }
            }
        }

// Thread 2 handles the Series of 4
#pragma omp section
        {
            int thread_id = omp_get_thread_num();
            for (int i = 1; i <= series_length; i++)
            {
#pragma omp critical
                {
                    std::cout << "[Thread " << thread_id << "] Series 4: " << (4 * i) << "\n";
                }
            }
        }
    }

    double end_time = omp_get_wtime();

    // Note: Console I/O is very slow, so the execution time here is dominated
    // by printing to the terminal rather than raw computation.
    std::cout << "\nTotal Execution Time for parallel series generation: "
              << (end_time - start_time) << " seconds\n";

    return 0;
}