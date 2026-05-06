# OpenACC Compiler Settings
# NOTE: To compile this on standard Linux, you need gcc-offload-nvptx installed.
# If you are using the NVIDIA HPC SDK, change 'gcc' to 'nvc' and '-fopenacc' to '-acc'.
CC = gcc
CFLAGS = -O3 -fopenacc

TARGETS = \
	q2_openacc_info.exe \
	q3_arithmetic_openacc.exe \
	q4_matrix_openacc.exe \
	q5_sorting_openacc.exe

all: $(TARGETS)

q2_openacc_info.exe: q2_openacc_info.c
	$(CC) $(CFLAGS) -o $@ $<

q3_arithmetic_openacc.exe: q3_arithmetic_openacc.c
	$(CC) $(CFLAGS) -o $@ $<

q4_matrix_openacc.exe: q4_matrix_openacc.c
	$(CC) $(CFLAGS) -o $@ $<

q5_sorting_openacc.exe: q5_sorting_openacc.c
	$(CC) $(CFLAGS) -o $@ $<

clean:
	rm -f $(TARGETS)

run: all
	@echo "\n========================================"
	@echo "--- Executing OpenACC Lab 12-14 ---"
	@echo "========================================\n"
	@./q2_openacc_info.exe
	@./q3_arithmetic_openacc.exe
	@./q4_matrix_openacc.exe
	@./q5_sorting_openacc.exe