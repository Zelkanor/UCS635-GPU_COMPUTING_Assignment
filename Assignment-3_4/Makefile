# Compiler and flags
CXX = g++
CXXFLAGS = -Wall -fopenmp -O3

# Executable targets
TARGETS = q1_matrix_mult.exe q2_series.exe q3_array_sum.exe

# Default rule to build everything
all: $(TARGETS)

# Compilation rules for each target
q1_matrix_mult.exe: q1_matrix_mult.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

q2_series.exe: q2_series.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

q3_array_sum.exe: q3_array_sum.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

# Clean up build artifacts
clean:
	rm -f $(TARGETS)

# Custom rule to build and run everything in sequence
run: all
	@echo "\n======================================"
	@echo "--- Running Q1: Matrix Multiplication ---"
	@echo "======================================\n"
	@./q1_matrix_mult.exe
	@echo "\n======================================"
	@echo "--- Running Q2: Series 2 & 4 ---"
	@echo "======================================\n"
	@./q2_series.exe
	@echo "\n======================================"
	@echo "--- Running Q3: Synchronized Array Sum ---"
	@echo "======================================\n"
	@./q3_array_sum.exe