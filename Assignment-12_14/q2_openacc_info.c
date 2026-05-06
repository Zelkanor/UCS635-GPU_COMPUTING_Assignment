#include <stdio.h>
#include <stdlib.h>
#include <openacc.h>

int main() {
    printf("========================================\n");
    printf("--- OpenACC Device Information ---\n");
    printf("========================================\n");

    // Get the total number of devices of any type
    int num_devices = acc_get_num_devices(acc_device_any);
    printf("Total OpenACC-capable devices found: %d\n\n", num_devices);

    if (num_devices == 0) {
        printf("No OpenACC devices detected. The program will run on the Host CPU.\n");
    } else {
        // Query specific device types
        int nvidia_gpus = acc_get_num_devices(acc_device_nvidia);
        int radeon_gpus = acc_get_num_devices(acc_device_radeon);
        int host_devices = acc_get_num_devices(acc_device_host);

        printf("Detected NVIDIA GPUs: %d\n", nvidia_gpus);
        printf("Detected AMD Radeon GPUs: %d\n", radeon_gpus);
        printf("Detected Host (CPU) fallbacks: %d\n\n", host_devices);

        // Display current device type being targeted
        acc_device_t dev_type = acc_get_device_type();
        printf("Currently selected execution device type enum: %d\n", dev_type);
        
        if (nvidia_gpus > 0) {
            acc_set_device_type(acc_device_nvidia);
            printf("Successfully bound context to NVIDIA GPU.\n");
        }
    }
    
    printf("========================================\n");
    return 0;
}