#include <iostream>
#include <omp.h>

int main()
{
    int total_sum = 0;
    int last_iteration_value = 0;

// We use 'reduction' for the mathematically correct partial sum,
// and 'lastprivate' on 'last_iteration_value' to safely extract the i value
// from the thread that executes the final loop iteration (i=20).
#pragma omp parallel for reduction(+ : total_sum) lastprivate(last_iteration_value)
    for (int i = 1; i <= 20; i++)
    {
        // Each thread computes its portion of the sum
        total_sum += i;

        // Due to lastprivate, only the value from the logically last iteration (20)
        // will be successfully copied out to the master thread.
        last_iteration_value = i;
    }

    // Printed outside the parallel region as requested
    std::cout << "Correct Partial Sum of the first 20 natural numbers: " << total_sum << "\n";
    std::cout << "Value correctly extracted using lastprivate clause: " << last_iteration_value << "\n";

    return 0;
}