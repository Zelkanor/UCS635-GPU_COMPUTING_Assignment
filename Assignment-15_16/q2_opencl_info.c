// Define the OpenCL version to avoid deprecation warnings on newer compilers
#define CL_TARGET_OPENCL_VERSION 220 

#ifdef __APPLE__
#include <OpenCL/cl.h>
#else
#include <CL/cl.h>
#endif

#include <stdio.h>
#include <stdlib.h>

int main() {
    cl_int err;
    cl_uint numPlatforms;

    printf("========================================\n");
    printf("--- OpenCL Device Information ---\n");
    printf("========================================\n\n");

    // 1. Find all available OpenCL Platforms
    err = clGetPlatformIDs(0, NULL, &numPlatforms);
    if (err != CL_SUCCESS || numPlatforms == 0) {
        printf("Error: No OpenCL platforms found! Make sure OpenCL drivers are installed.\n");
        return -1;
    }

    cl_platform_id *platforms = (cl_platform_id*)malloc(sizeof(cl_platform_id) * numPlatforms);
    clGetPlatformIDs(numPlatforms, platforms, NULL);

    printf("Found %d OpenCL Platform(s):\n", numPlatforms);

    // Iterate through platforms and query their devices
    for (cl_uint i = 0; i < numPlatforms; i++) {
        char platformName[128];
        clGetPlatformInfo(platforms[i], CL_PLATFORM_NAME, sizeof(platformName), platformName, NULL);
        printf("\n[%d] Platform: %s\n", i, platformName);

        cl_uint numDevices;
        err = clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_ALL, 0, NULL, &numDevices);
        
        if (err != CL_SUCCESS || numDevices == 0) {
            printf("  -> No devices found for this platform.\n");
            continue;
        }

        cl_device_id *devices = (cl_device_id*)malloc(sizeof(cl_device_id) * numDevices);
        clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_ALL, numDevices, devices, NULL);

        for (cl_uint j = 0; j < numDevices; j++) {
            char deviceName[128];
            char vendor[128];
            cl_uint computeUnits;
            size_t maxWorkGroupSize;

            // Query device properties
            clGetDeviceInfo(devices[j], CL_DEVICE_NAME, sizeof(deviceName), deviceName, NULL);
            clGetDeviceInfo(devices[j], CL_DEVICE_VENDOR, sizeof(vendor), vendor, NULL);
            clGetDeviceInfo(devices[j], CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(computeUnits), &computeUnits, NULL);
            clGetDeviceInfo(devices[j], CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(maxWorkGroupSize), &maxWorkGroupSize, NULL);

            printf("  --- Device %d ---\n", j);
            printf("  Name:                     %s\n", deviceName);
            printf("  Vendor:                   %s\n", vendor);
            printf("  Max Compute Units:        %u\n", computeUnits);
            printf("  Max Work Group Size:      %zu\n", maxWorkGroupSize);
        }
        free(devices);
    }

    printf("\n========================================\n");
    free(platforms);
    return 0;
}