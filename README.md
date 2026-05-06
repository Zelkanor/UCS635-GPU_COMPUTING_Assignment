# UCS635 GPU Computing - Lab Assignments

This repository contains the laboratory assignments for the **UCS635 GPU Computing** course. The coursework covers multiple parallel computing frameworks and programming models, tracking the progression from basic multi-threading to advanced GPU programming and compiler directives.

## Structure and Contents

Each folder contains specific sub-tasks implemented with various parallel models (C++ threads, CUDA, OpenACC, OpenCL).

### [Assignments 1 & 2](./Assignment-1_2/)
Introduction to multi-threading via C++.
- `q3_family_threads.cpp`: Working with multiple thread families.
- `q4_thread_squares.cpp`: Calculating squares across threads.
- `q5_private_variable.cpp`: Thread privatization.
- `q6_partial_sum.cpp`: Partial sum implementation.

### [Assignments 3 & 4](./Assignment-3_4/)
Focuses on basic array operations and matrix multiplication routines.
- `q1_matrix_mult.cpp`: Implementation of basic matrix multiplication.
- `q2_series.cpp`: Parallelizing series calculation.
- `q3_array_sum.cpp`: Summing arrays in parallel.

### [Assignment 5](./Assignment-5/)
Initial steps into CUDA device querying and Python-based utility scripts.
- `q1_random_num_gen.py` & `q2_collab_script.py`: Scripts for dataset preparation.
- `q3_device_properties.cu`: Discovering GPU specs via CUDA API (`cudaGetDeviceProperties`).

### [Assignments 6 & 7](./Assignment-6_7/)
Introduction to CUDA programming and performance analysis.
- `q3_matrix_ops.cu`: Basic matrix operations on the GPU.
- `q4_curand_generate.cu`: Utilizing the `cuRAND` library for random numbers.
- `q5_matrix_threads_scaling.cu`: Performance scaling analysis across varying block/thread sizes.

### [Assignments 8 through 11](./Assignment-8_11/)
Advanced CUDA optimizations using shared memory, reduction, scaling, and convolutions.
- `q1_tiled_matmul_curand.cu`: Tiled Matrix Multiplication using Shared Memory.
- `q2_coarsening_matmul.cu`: Thread Coarsening for Matrix Multiplication.
- `q3_boundary_matmul.cu`: Boundary condition handling in MatMul contexts.
- `q4_sum_reduction.cu`: Parallel Sum Reduction.
- `q5_bubble_sort_shared.cu` & `q6_even_odd_sort.cu`: Parallel Sorting Algorithms.
- `q7_1d_convolution.cu` & `q8_2d_convolution_const.cu`: 1D and 2D Tiled Convolutions.

### [Assignments 12 through 14](./Assignment-12_14/)
High-level parallel programming with OpenACC directives.
- `q2_openacc_info.c`: Fetching basic OpenACC device properties.
- `q3_arithmetic_openacc.c`: Offloading basic arithmetic math ops via OpenACC pragmas.
- `q4_matrix_openacc.c`: Matrix operations utilizing OpenACC routines.
- `q5_sorting_openacc.c`: Parallel sorting constructs.

### [Assignments 15 & 16](./Assignment-15_16/)
Cross-platform GPU parallelization with OpenCL.
- `q2_opencl_info.c`: Retrieving OpenCL platform and device information constraints.
- `q3_matrix_opencl.c`: Developing basic Matrix computations with OpenCL kernels.
