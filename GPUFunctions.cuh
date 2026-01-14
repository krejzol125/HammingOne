#pragma once
#include <cuda_runtime.h> 


cudaError_t findNeighboursGPU(char* vectors, int nVectors, int vecLen, bool opt_verbose);
__global__ void reverseVectors(const char* vectors, int nVectors, int numOfCharsPerVector, char* reversedVectors);
__global__ void permutate(const char* vectors, int nVectors, int numOfCharsPerVector, int* new_indices, char* permutatedVectors);

void newRadixSortGPU(char* vectors, int nVectors, int numOfCharsPerVector, int* newPositions, char* dev_sortedVectors);
__global__ void newRadixSortKernel(char* vectors, int nVectors, int numOfCharsPerVector, int* bits, int* originalBits, int* indices, int bitPosition, int* sums);
__global__ void newSplitKernel(char* vectors, int nVectors, int numOfCharsPerVector, int* indices, int* newIndices, int* bits, int* originalBits, int* sums);
__device__ void blockScan();
__global__ void getNewPositions(int* indices, int nVectors, int numOfCharsPerVector, int* newPositions);

void xorVectors(const char* vectors, int nVectors, int numOfCharsPerVector);
__global__ void xorKernel(const char* vectors, int nVectors, int numOfCharsPerVector, char* result);

__global__ void constructTable(const char* vectors, int nVectors, int numOfCharsPerVector, int* table);
__global__ void cumOrTableKernel(int* table, int nVectors, int numOfCharsPerVector);
__global__ void cumSumTable(int* table, int nVectors, int numOfCharsPerVector);

__global__ void fillkeys(int* A, int* A_r, int nVectors, int numOfCharsPerVector, int* newPositions, int* newReversedPositions, uint64_t* keys, int* vectorIds);
__global__ void findPairs(uint64_t* keys, int* vectorsIds, char* vectors, int nVectors, int numOfCharsPerVector, uint64_t* count, bool opt_verbose);
__device__ char* vectorToString(char* vectors, int id, int numOfCharsPerVector);