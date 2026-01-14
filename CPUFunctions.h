#pragma once

char* reverseVectors(const char* vectors, int nVectors, int numOfCharsPerVector);

int* radixSort(const char* vectors, int nVectors, int numOfCharsPerVector);

uint64_t findNeighboursCPU(const char* vectors, int nVectors, int numOfCharsPerVector, bool opt_verbose);

uint32_t** constructTableACPU(const char* vectors, int nVectors, int numOfCharsPerVector, int* indices);

int* getNewPositions(int* indices, int nVectors, int numOfCharsPerVector);

int naiveHammingDistanceCPU(const char* vectors, int nVectors, int numOfCharsPerVector);


uint64_t* countSortByKey(int k1[], int k2[], int k3[], int nVectors, int vecLen);