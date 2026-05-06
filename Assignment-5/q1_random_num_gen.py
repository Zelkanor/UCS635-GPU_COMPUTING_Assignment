import numpy as np
import time
import os

def generate_and_save_dataset():
    # Parameters
    rows, cols = 10000, 10000
    filename = "random_dataset.npy" 
    # Note: We use .npy (binary) instead of .csv because a 10000x10000 CSV 
    # would be roughly 1.5 GB to 2 GB in size and take forever to write!
    
    print(f"Generating a {rows}x{cols} matrix of random numbers...")
    
    # Start timer for CPU Execution Time
    start_time = time.time()
    
    # Generate random numbers (e.g., standard normal distribution)
    # This happens on the CPU
    dataset = np.random.randn(rows, cols)
    
    # Save to file
    np.save(filename, dataset)
    
    # End timer
    end_time = time.time()
    cpu_time = end_time - start_time
    
    file_size_mb = os.path.getsize(filename) / (1024 * 1024)
    
    print(f"--- Execution Complete ---")
    print(f"Dataset Size: {rows} x {cols}")
    print(f"File saved as: {filename} ({file_size_mb:.2f} MB)")
    print(f"CPU Execution Time: {cpu_time:.4f} seconds")
    print("--------------------------")
    print("Record this CPU Execution Time in your assignment table!")

if __name__ == "__main__":
    generate_and_save_dataset()