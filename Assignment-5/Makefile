# Compiler for CUDA
NVCC = nvcc
NVCCFLAGS = -O3

# Target executable
TARGET = q3_device_properties.exe

# Default rule
all: $(TARGET)

# Compile the CUDA file
$(TARGET): q3_device_properties.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

# Clean up
clean:
	rm -f $(TARGET)

# Run rule
run: all
	@echo "\n============================================="
	@echo "--- Running Q3: GPU Device Properties ---"
	@echo "=============================================\n"
	@./$(TARGET)