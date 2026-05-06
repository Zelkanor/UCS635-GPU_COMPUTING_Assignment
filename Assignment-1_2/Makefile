# Compiler and flags
CXX = g++
CXXFLAGS = -Wall -fopenmp -O2

# Executable targets
TARGETS = q3_family_threads q4_thread_squares q5_private_variable q6_partial_sum

# Default rule to build everything
all: $(TARGETS)

# Compilation rules for each target
q3_family_threads: q3_family_threads.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

q4_thread_squares: q4_thread_squares.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

q5_private_variable: q5_private_variable.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

q6_partial_sum: q6_partial_sum.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

# Clean up build artifacts
clean:
	rm -f $(TARGETS)

# Custom rule to build and run everything in sequence
run: all
	@echo "\n========================"
	@echo "--- Running Q3 ---"
	@echo "========================\n"
	@./q3_family_threads
	@echo "\n========================"
	@echo "--- Running Q4 ---"
	@echo "========================\n"
	@./q4_thread_squares
	@echo "\n========================"
	@echo "--- Running Q5 ---"
	@echo "========================\n"
	@./q5_private_variable
	@echo "\n========================"
	@echo "--- Running Q6 ---"
	@echo "========================\n"
	@./q6_partial_sum