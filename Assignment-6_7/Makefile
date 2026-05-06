# Compiler for CUDA
NVCC = nvcc
# CRITICAL: We must link the curand library (-lcurand) for Q4 to compile!
NVCCFLAGS = -O3 -lcurand

# Target executables
TARGETS = q3_matrix_ops.exe q4_curand_generate.exe q5_matrix_threads_scaling.exe

# Default rule
all: $(TARGETS)

# Compile the CUDA files
q3_matrix_ops.exe: q3_matrix_ops.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

q4_curand_generate.exe: q4_curand_generate.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

q5_matrix_threads_scaling.exe: q5_matrix_threads_scaling.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

# Clean up
clean:
	rm -f $(TARGETS)

# Run rule
run: all
	@echo "\n============================================="
	@echo "--- Running Q3: Matrix Ops (Add & Mul) ---"
	@echo "=============================================\n"
	@./q3_matrix_ops.exe
	@echo "\n============================================="
	@echo "--- Running Q4: cuRAND Generation ---"
	@echo "=============================================\n"
	@./q4_curand_generate.exe
	@echo "\n============================================="
	@echo "--- Running Q5: Matrix Thread Scaling ---"
	@echo "=============================================\n"
	@./q5_matrix_threads_scaling.exe