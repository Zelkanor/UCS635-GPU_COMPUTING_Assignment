# Compiler for CUDA
NVCC = nvcc

# IMPORTANT: -lcurand is absolutely required for Q1, Q5, and Q6
NVCCFLAGS = -O3 -lcurand

TARGETS = \
	q1_tiled_matmul_curand.exe \
	q2_coarsening_matmul.exe \
	q3_boundary_matmul.exe \
	q4_sum_reduction.exe \
	q5_bubble_sort_shared.exe \
	q6_even_odd_sort.exe \
	q7_1d_convolution.exe \
	q8_2d_convolution_const.exe

all: $(TARGETS)

q1_tiled_matmul_curand.exe: q1_tiled_matmul_curand.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

q2_coarsening_matmul.exe: q2_coarsening_matmul.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

q3_boundary_matmul.exe: q3_boundary_matmul.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

q4_sum_reduction.exe: q4_sum_reduction.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

q5_bubble_sort_shared.exe: q5_bubble_sort_shared.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

q6_even_odd_sort.exe: q6_even_odd_sort.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

q7_1d_convolution.exe: q7_1d_convolution.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

q8_2d_convolution_const.exe: q8_2d_convolution_const.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

clean:
	rm -f $(TARGETS)

run: all
	@echo "\n========================================"
	@echo "--- Executing Assignment 8-11 ---"
	@echo "========================================\n"
	@./q1_tiled_matmul_curand.exe
	@./q2_coarsening_matmul.exe
	@./q3_boundary_matmul.exe
	@./q4_sum_reduction.exe
	@./q5_bubble_sort_shared.exe
	@./q6_even_odd_sort.exe
	@./q7_1d_convolution.exe
	@./q8_2d_convolution_const.exe