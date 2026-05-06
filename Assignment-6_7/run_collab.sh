#!/bin/bash

# Ensure we stop if any compilation fails
set -e

echo "============================================="
echo "Compiling CUDA files..."
echo "============================================="
nvcc q3_matrix_ops.cu -o q3_matrix_ops.exe
nvcc q4_curand_generate.cu -o q4_curand_generate.exe -lcurand
nvcc q5_matrix_threads_scaling.cu -o q5_matrix_threads_scaling.exe
echo "Compilation Successful!"

echo -e "\n============================================="
echo "--- Running Q3: Matrix Ops (Add & Mul) ---"
echo "============================================="
./q3_matrix_ops.exe

echo -e "\n============================================="
echo "--- Running Q4: cuRAND Generation ---"
echo "============================================="
./q4_curand_generate.exe

echo -e "\n============================================="
echo "--- Running Q5: Matrix Thread Scaling ---"
echo "============================================="
./q5_matrix_threads_scaling.exe