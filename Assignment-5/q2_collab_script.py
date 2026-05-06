# --- Google Colab CUDA Environment Test ---
import numpy as np
import time

try:
    import cupy as cp
    from numba import cuda
    print("Libraries loaded successfully!")
except ImportError:
    print("Please run: !pip install numba cupy-cuda12x")
    exit()

def test_cupy():
    print("\n--- Testing CuPy ---")
    size = 10000
    
    # CPU (Numpy)
    a_cpu = np.random.rand(size, size)
    start_cpu = time.time()
    b_cpu = a_cpu * 2.0
    print(f"NumPy (CPU) Time: {time.time() - start_cpu:.4f} sec")
    
    # GPU (CuPy)
    a_gpu = cp.random.rand(size, size)
    # Warmup step (to avoid measuring CUDA context initialization)
    _ = a_gpu * 2.0 
    cp.cuda.Stream.null.synchronize()
    
    start_gpu = time.time()
    b_gpu = a_gpu * 2.0
    cp.cuda.Stream.null.synchronize() # Wait for GPU to finish
    print(f"CuPy (GPU) Time:  {time.time() - start_gpu:.4f} sec")

def test_numba():
    print("\n--- Testing Numba CUDA ---")
    if cuda.is_available():
        print(f"Numba detected CUDA GPU: {cuda.get_current_device().name}")
    else:
        print("Numba did not detect a CUDA GPU. Check Colab Runtime settings.")

if __name__ == "__main__":
    test_cupy()
    test_numba()