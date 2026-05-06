#include <iostream>
#include <omp.h>

int main()
{

    int Aryabhatta = 10;

// We use 'firstprivate' instead of standard 'private'.
// Standard 'private' creates an uninitialized local copy for each thread (giving garbage values).
// 'firstprivate' initializes the thread's private copy with the variable's original value (10).
#pragma omp parallel firstprivate(Aryabhatta)
    {
        int thread_id = omp_get_thread_num();

        // Perform the multiplication of thread ID and the private variable
        int result = thread_id * Aryabhatta;

#pragma omp critical
        {
            std::cout << "Thread ID: " << thread_id
                      << " | Private Aryabhatta value: " << Aryabhatta
                      << " | Multiplication Result: " << result << "\n";
        }
    }

    return 0;
}