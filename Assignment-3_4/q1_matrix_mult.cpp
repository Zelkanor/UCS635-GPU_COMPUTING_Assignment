#include <iostream>
#include <vector>
#include <omp.h>

// Note: Set to 500 for testing. A 10000x10000 matrix requires ~1.2GB of RAM
// and 1 trillion operations (taking hours on a standard CPU).
const int MATRIX_SIZE = 10000;

using Matrix = std::vector<std::vector<int>>;

// Helper to initialize matrices with dummy data
void initializeMatrices(Matrix &A, Matrix &B, Matrix &C)
{
    for (int i = 0; i < MATRIX_SIZE; i++)
    {
        for (int j = 0; j < MATRIX_SIZE; j++)
        {
            A[i][j] = i + j;
            B[i][j] = i - j;
            C[i][j] = 0;
        }
    }
}

// Serial Multiplication using i-k-j loop order for cache optimization
void multiplySerial(const Matrix &A, const Matrix &B, Matrix &C)
{
    for (int i = 0; i < MATRIX_SIZE; i++)
    {
        for (int k = 0; k < MATRIX_SIZE; k++)
        {
            for (int j = 0; j < MATRIX_SIZE; j++)
            {
                C[i][j] += A[i][k] * B[k][j];
            }
        }
    }
}

// Parallel Multiplication with STATIC scheduling
void multiplyStatic(const Matrix &A, const Matrix &B, Matrix &C)
{
#pragma omp parallel for schedule(static)
    for (int i = 0; i < MATRIX_SIZE; i++)
    {
        for (int k = 0; k < MATRIX_SIZE; k++)
        {
            for (int j = 0; j < MATRIX_SIZE; j++)
            {
                C[i][j] += A[i][k] * B[k][j];
            }
        }
    }
}

// Parallel Multiplication with DYNAMIC scheduling
void multiplyDynamic(const Matrix &A, const Matrix &B, Matrix &C)
{
#pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < MATRIX_SIZE; i++)
    {
        for (int k = 0; k < MATRIX_SIZE; k++)
        {
            for (int j = 0; j < MATRIX_SIZE; j++)
            {
                C[i][j] += A[i][k] * B[k][j];
            }
        }
    }
}

int main()
{
    Matrix A(MATRIX_SIZE, std::vector<int>(MATRIX_SIZE));
    Matrix B(MATRIX_SIZE, std::vector<int>(MATRIX_SIZE));
    Matrix C(MATRIX_SIZE, std::vector<int>(MATRIX_SIZE));

    std::cout << "Matrix Size: " << MATRIX_SIZE << " x " << MATRIX_SIZE << "\n\n";

    // --- Serial ---
    initializeMatrices(A, B, C);
    double start = omp_get_wtime();
    multiplySerial(A, B, C);
    double end = omp_get_wtime();
    std::cout << "Serial Execution Time:  " << (end - start) << " seconds\n";

    // --- Static ---
    initializeMatrices(A, B, C); // Reset C
    start = omp_get_wtime();
    multiplyStatic(A, B, C);
    end = omp_get_wtime();
    std::cout << "Static Execution Time:  " << (end - start) << " seconds\n";

    // --- Dynamic ---
    initializeMatrices(A, B, C); // Reset C
    start = omp_get_wtime();
    multiplyDynamic(A, B, C);
    end = omp_get_wtime();
    std::cout << "Dynamic Execution Time: " << (end - start) << " seconds\n";

    return 0;
}