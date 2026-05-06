# OpenCL Compiler Settings
CC = gcc
CFLAGS = -O3 

# Critical: Link the OpenCL library
# On macOS, you would use '-framework OpenCL' instead of '-lOpenCL'
LDFLAGS = -lOpenCL

TARGETS = \
	q2_opencl_info.exe \
	q3_matrix_opencl.exe

all: $(TARGETS)

q2_opencl_info.exe: q2_opencl_info.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

q3_matrix_opencl.exe: q3_matrix_opencl.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

clean:
	rm -f $(TARGETS)

run: all
	@echo "\n========================================"
	@echo "--- Executing OpenCL Lab 15-16 ---"
	@echo "========================================\n"
	@./q2_opencl_info.exe
	@./q3_matrix_opencl.exe