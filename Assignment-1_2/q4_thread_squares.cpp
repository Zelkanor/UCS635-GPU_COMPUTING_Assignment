#include <iostream>
#include <omp.h>

int main()
{
    int total_sum_of_squares = 0;
    int num_threads = 4;

    omp_set_num_threads(num_threads);

// The reduction(+:total_sum_of_squares) clause safely creates a private copy
// for each thread, adds the squares locally, and combines them globally.
#pragma omp parallel reduction(+ : total_sum_of_squares)
    {
        int thread_id = omp_get_thread_num();
        int square_val = thread_id * thread_id;

// Ensure clean console output using a critical section
#pragma omp critical
        {
            std::cout << "Thread ID: " << thread_id
                      << " | Square of Thread ID: " << square_val << "\n";
        }

        // Safely accumulate into the reduction variable
        total_sum_of_squares += square_val;
    }

    // Print the accumulated sum outside the parallel region
    std::cout << "\nTotal sum of the squares of all thread IDs: "
              << total_sum_of_squares << "\n";

    return 0;
}