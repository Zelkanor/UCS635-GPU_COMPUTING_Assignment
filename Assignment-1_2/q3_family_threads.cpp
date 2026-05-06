#include <iostream>
#include <vector>
#include <string>
#include <omp.h>

int main()
{

    std::vector<std::string> family_members = {"Alice", "Bob", "Charlie", "Diana"};
    int num_members = family_members.size();

    // Set the number of threads to match the number of family members
    omp_set_num_threads(num_members);

// Start the parallel region
#pragma omp parallel
    {
        // omp_get_thread_num() acts as our "job id"
        int thread_id = omp_get_thread_num();

        // Safety check to ensure we don't access out of bounds
        if (thread_id < num_members)
        {
// Using critical section to prevent std::cout from interleaving output across threads
#pragma omp critical
            {
                std::cout << "Family Member: " << family_members[thread_id]
                          << "\t| Job ID (Thread ID): " << thread_id << "\n";
            }
        }
    }

    return 0;
}