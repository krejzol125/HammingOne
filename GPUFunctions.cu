#include "GPUFunctions.cuh"  
#include <cuda_runtime.h>  
#include "device_launch_parameters.h"  
#include <thrust/device_ptr.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <iostream>	
#include <cstdio>  

#define BLOCKSIZE 1024  

cudaError_t findNeighboursGPU(char* vectors, int nVectors, int numOfCharsPerVector, bool opt_verbose)
{

	cudaError_t cudaStatus;
	int blockCount = (nVectors + BLOCKSIZE - 1) / BLOCKSIZE;
	int blockCountPerChar = (numOfCharsPerVector + BLOCKSIZE - 1) / BLOCKSIZE;
	int blockCountPerCharAndVector = (nVectors * numOfCharsPerVector + BLOCKSIZE - 1) / BLOCKSIZE;
	int blockCountCombined = (nVectors * numOfCharsPerVector * 8 + BLOCKSIZE - 1) / BLOCKSIZE;
	cudaEvent_t start, stop, totalStart, totalStop;
	float milliseconds;

	// ========================================================
	// variables declaration
	// ========================================================
	char* reversedVectors = new char[nVectors * numOfCharsPerVector];
	char* dev_vectors = 0;
	char* dev_sortedVectors = 0;
	char* dev_unsortedVectors = 0;
	char* dev_reversedVectors = 0;
	char* dev_sortedReversedVectors = 0;
	int* dev_newPositions = 0;
	int* dev_newReversedPositions = 0;
	int* newPositions = new int[nVectors];
	int* newReversedPositions = new int[nVectors];
	int* table = new int[nVectors * numOfCharsPerVector * 8];
	int* dev_A = 0;
	int* dev_A_r = 0;
	uint64_t* keys = new uint64_t[nVectors * numOfCharsPerVector * 8];
	uint64_t* dev_keys = 0;
	int* vectorsIds = new int[nVectors * numOfCharsPerVector * 8];
	int* dev_vectorsIds = 0;
	thrust::device_ptr<uint64_t> dev_keys_ptr;
	thrust::device_ptr<int> dev_vectorsIds_ptr;
	uint64_t* dev_neighbourCount = 0;
	uint64_t neighbourCount = 0;
	// ========================================================
	// Setup
	// ========================================================
	cudaStatus = cudaSetDevice(0);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaSetDevice failed!  Do you have a CUDA-capable GPU installed?");
		goto Error;
	}

	// ========================================================
	// variables allocation
	// ======================================================== 
	cudaEventCreate(&start);
	cudaEventCreate(&stop);
	cudaEventCreate(&totalStart);
	cudaEventCreate(&totalStop);

	cudaEventRecord(start);
	cudaEventRecord(totalStart);

	cudaStatus = cudaMalloc((void**)&dev_vectors, nVectors * numOfCharsPerVector);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc failed!");
		goto Error;
	}
	cudaStatus = cudaMemcpy(dev_vectors, vectors, nVectors * numOfCharsPerVector, cudaMemcpyHostToDevice);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemcpy failed!");
		goto Error;
	}
	cudaStatus = cudaMalloc((void**)&dev_sortedVectors, nVectors * numOfCharsPerVector);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc failed!");
		goto Error;
	}
	cudaStatus = cudaMalloc((void**)&dev_reversedVectors, nVectors * numOfCharsPerVector);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc failed!");
		goto Error;
	}
	cudaStatus = cudaMalloc((void**)&dev_sortedReversedVectors, nVectors * numOfCharsPerVector);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc failed!");
		goto Error;
	}
	cudaStatus = cudaDeviceSynchronize();
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaDeviceSynchronize returned error code %d after launching reverseVectors!\n", cudaStatus);
		goto Error;
	}

	cudaEventRecord(stop);
	cudaEventSynchronize(stop);
	milliseconds = 0;
	cudaEventElapsedTime(&milliseconds, start, stop);
	cudaEventDestroy(start);
	cudaEventDestroy(stop);
	std::cout << "czas alokacji i kopiowania na GPU: " << milliseconds << " ms" << std::endl;

	// ========================================================
	// reversing vectors
	// ========================================================
	cudaEventCreate(&start);
	cudaEventCreate(&stop);
	cudaEventRecord(start);

	reverseVectors << <blockCountPerCharAndVector, BLOCKSIZE >> > (dev_vectors, nVectors, numOfCharsPerVector, dev_reversedVectors);
	cudaStatus = cudaDeviceSynchronize();
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaDeviceSynchronize returned error code %d after launching reverseVectors!\n", cudaStatus);
		goto Error;
	}


	cudaEventRecord(stop);
	cudaEventSynchronize(stop);
	milliseconds = 0;
	cudaEventElapsedTime(&milliseconds, start, stop);
	cudaEventDestroy(start);
	cudaEventDestroy(stop);
	std::cout << "czas odwracania wektorów: " << milliseconds << " ms" << std::endl;


	// ========================================================
	// sorting
	// ========================================================
	cudaEventCreate(&start);
	cudaEventCreate(&stop);
	cudaEventRecord(start);

	cudaStatus = cudaMalloc((void**)&dev_newPositions, nVectors * sizeof(int));
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc failed!");
		goto Error;
	}
	cudaStatus = cudaMalloc((void**)&dev_newReversedPositions, nVectors * sizeof(int));
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc failed!");
		goto Error;
	}

	newRadixSortGPU(dev_vectors, nVectors, numOfCharsPerVector, dev_newPositions, dev_sortedVectors);
	newRadixSortGPU(dev_reversedVectors, nVectors, numOfCharsPerVector, dev_newReversedPositions, dev_sortedReversedVectors);

	cudaStatus = cudaDeviceSynchronize();
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaDeviceSynchronize returned error code %d after launching radixSort!\n", cudaStatus);
		goto Error;
	}
	dev_unsortedVectors = dev_vectors;
	dev_vectors = dev_sortedVectors;
	dev_reversedVectors = dev_sortedReversedVectors;

	cudaEventRecord(stop);
	cudaEventSynchronize(stop);
	milliseconds = 0;
	cudaEventElapsedTime(&milliseconds, start, stop);
	cudaEventDestroy(start);
	cudaEventDestroy(stop);
	std::cout << "czas sortowania na GPU: " << milliseconds << " ms" << std::endl;

	// ========================================================
	// xor
	// ========================================================
	cudaEventCreate(&start);
	cudaEventCreate(&stop);
	cudaEventRecord(start);

	xorVectors(dev_vectors, nVectors, numOfCharsPerVector);
	xorVectors(dev_reversedVectors, nVectors, numOfCharsPerVector);
	cudaStatus = cudaDeviceSynchronize();
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaDeviceSynchronize returned error code %d after launching xorVectors!\n", cudaStatus);
		goto Error;
	}

	cudaEventRecord(stop);
	cudaEventSynchronize(stop);
	milliseconds = 0;
	cudaEventElapsedTime(&milliseconds, start, stop);
	cudaEventDestroy(start);
	cudaEventDestroy(stop);
	std::cout << "czas xorowania na GPU: " << milliseconds << " ms" << std::endl;

	// ========================================================
	// table contstruction
	// ========================================================
	cudaEventCreate(&start);
	cudaEventCreate(&stop);
	cudaEventRecord(start);

	cudaStatus = cudaMalloc((void**)&dev_A, nVectors * numOfCharsPerVector * 8 * sizeof(int));
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc failed!");
		goto Error;
	}
	cudaStatus = cudaMalloc((void**)&dev_A_r, nVectors * numOfCharsPerVector * 8 * sizeof(int));
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc failed!");
		goto Error;
	}
	constructTable << <blockCountPerCharAndVector, BLOCKSIZE >> > (dev_vectors, nVectors, numOfCharsPerVector, dev_A);
	constructTable << <blockCountPerCharAndVector, BLOCKSIZE >> > (dev_reversedVectors, nVectors, numOfCharsPerVector, dev_A_r);
	cudaStatus = cudaDeviceSynchronize();
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaDeviceSynchronize returned error code %d after launching constructTable!\n", cudaStatus);
		goto Error;
	}

	cudaEventRecord(stop);
	cudaEventSynchronize(stop);
	milliseconds = 0;
	cudaEventElapsedTime(&milliseconds, start, stop);
	cudaEventDestroy(start);
	cudaEventDestroy(stop);
	std::cout << "czas konstrukcji tabeli na GPU: " << milliseconds << " ms" << std::endl;

	// ========================================================
	// table cumOr
	// ========================================================
	cudaEventCreate(&start);
	cudaEventCreate(&stop);
	cudaEventRecord(start);

	cumOrTableKernel << <blockCount, BLOCKSIZE >> > (dev_A, nVectors, numOfCharsPerVector);
	cumOrTableKernel << <blockCount, BLOCKSIZE >> > (dev_A_r, nVectors, numOfCharsPerVector);
	cudaStatus = cudaDeviceSynchronize();
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaDeviceSynchronize returned error code %d after launching cumOrTable!\n", cudaStatus);
		goto Error;
	}

	cudaEventRecord(stop);
	cudaEventSynchronize(stop);
	milliseconds = 0;
	cudaEventElapsedTime(&milliseconds, start, stop);
	cudaEventDestroy(start);
	cudaEventDestroy(stop);
	std::cout << "czas cumOr na GPU: " << milliseconds << " ms" << std::endl;

	// ========================================================
	// table cumSum
	// ========================================================
	cudaEventCreate(&start);
	cudaEventCreate(&stop);
	cudaEventRecord(start);

	cumSumTable << <blockCountPerChar, BLOCKSIZE >> > (dev_A, nVectors, numOfCharsPerVector);
	cumSumTable << <blockCountPerChar, BLOCKSIZE >> > (dev_A_r, nVectors, numOfCharsPerVector);
	cudaStatus = cudaDeviceSynchronize();
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaDeviceSynchronize returned error code %d after launching cumsumTable!\n", cudaStatus);
		goto Error;
	}

	cudaEventRecord(stop);
	cudaEventSynchronize(stop);
	milliseconds = 0;
	cudaEventElapsedTime(&milliseconds, start, stop);
	cudaEventDestroy(start);
	cudaEventDestroy(stop);
	std::cout << "czas cumSum na GPU: " << milliseconds << " ms" << std::endl;

	// ========================================================
	// array of tuples
	// ========================================================
	cudaEventCreate(&start);
	cudaEventCreate(&stop);
	cudaEventRecord(start);

	cudaStatus = cudaMalloc((void**)&dev_keys, nVectors * numOfCharsPerVector * 8 * sizeof(uint64_t));
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc failed(dev_keys)!");
		goto Error;
	}
	cudaStatus = cudaMalloc((void**)&dev_vectorsIds, nVectors * numOfCharsPerVector * 8 * sizeof(int));
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc failed(dev_vectorsIds)!");
		goto Error;
	}
	fillkeys << <blockCount, BLOCKSIZE >> > (dev_A, dev_A_r, nVectors, numOfCharsPerVector, dev_newPositions, dev_newReversedPositions, dev_keys, dev_vectorsIds);
	cudaStatus = cudaDeviceSynchronize();
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaDeviceSynchronize returned error code %d after launching fillkeys!\n", cudaStatus);
		goto Error;
	}

	cudaEventRecord(stop);
	cudaEventSynchronize(stop);
	milliseconds = 0;
	cudaEventElapsedTime(&milliseconds, start, stop);
	cudaEventDestroy(start);
	cudaEventDestroy(stop);
	std::cout << "czas tworzenia kluczy na GPU: " << milliseconds << " ms" << std::endl;

	// ========================================================
	// tuples sort
	// ========================================================
	cudaEventCreate(&start);
	cudaEventCreate(&stop);
	cudaEventRecord(start);

	dev_keys_ptr = thrust::device_pointer_cast(dev_keys);
	dev_vectorsIds_ptr = thrust::device_pointer_cast(dev_vectorsIds);
	thrust::sort_by_key(dev_keys_ptr, dev_keys_ptr + nVectors * numOfCharsPerVector * 8, dev_vectorsIds_ptr);
	cudaStatus = cudaDeviceSynchronize();
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaDeviceSynchronize returned error code %d after launching thrust::sort_by_key!\n", cudaStatus);
		goto Error;
	}

	cudaEventRecord(stop);
	cudaEventSynchronize(stop);
	milliseconds = 0;
	cudaEventElapsedTime(&milliseconds, start, stop);
	cudaEventDestroy(start);
	cudaEventDestroy(stop);
	std::cout << "czas sortowania kluczy na GPU: " << milliseconds << " ms" << std::endl;

	// ========================================================
	// counting neighbours
	// ========================================================
	cudaEventCreate(&start);
	cudaEventCreate(&stop);
	cudaEventRecord(start);

	cudaStatus = cudaMalloc((void**)&dev_neighbourCount, sizeof(uint64_t));
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc failed(dev_neighbourCount)!");
		goto Error;
	}
	cudaStatus = cudaMemset((void*)dev_neighbourCount, 0, sizeof(uint64_t));
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemset failed(dev_neighbourCount)!");
		goto Error;
	}
	if (opt_verbose)
	{
		std::cout << "------------------------------------------" << std::endl;
		std::cout << "Pierwsze 10 par:" << std::endl;
	}
	std::cout << std::flush;
	findPairs << <blockCountCombined, BLOCKSIZE >> > (dev_keys, dev_vectorsIds, dev_unsortedVectors, nVectors, numOfCharsPerVector, dev_neighbourCount, opt_verbose);
	fflush(stdout);
	cudaStatus = cudaDeviceSynchronize();
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaDeviceSynchronize returned error code %d after launching findPairs!\n", cudaStatus);
		goto Error;
	}
	if (opt_verbose)
	{
		std::cout << "------------------------------------------" << std::endl;
	}

	cudaStatus = cudaMemcpy((void*)&neighbourCount, (void*)dev_neighbourCount, sizeof(uint64_t), cudaMemcpyDeviceToHost);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemcpy failed(neighbourCount)!");
		goto Error;
	}

	cudaEventRecord(stop);
	cudaEventSynchronize(stop);
	milliseconds = 0;
	cudaEventElapsedTime(&milliseconds, start, stop);
	cudaEventDestroy(start);
	cudaEventDestroy(stop);
	std::cout << "czas zliczania sasiadow na GPU: " << milliseconds << " ms" << std::endl;
	cudaEventRecord(totalStop);
	cudaEventSynchronize(totalStop);
	milliseconds = 0;
	cudaEventElapsedTime(&milliseconds, totalStart, totalStop);
	cudaEventDestroy(totalStart);
	cudaEventDestroy(totalStop);
	std::cout << "------------------------------------------" << std::endl;
	std::cout << "Liczba par na GPU: " << neighbourCount << std::endl;
	std::cout << "------------------------------------------" << std::endl;
	std::cout << "czas GPU: " << milliseconds << " ms" << std::endl;




	// ========================================================
	// final synchronization
	// ========================================================
	cudaStatus = cudaDeviceSynchronize();
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaDeviceSynchronize returned error code %d after launching reverseVectors!\n", cudaStatus);
		goto Error;
	}



Error:
	cudaFree(dev_vectors);
	cudaFree(dev_sortedVectors);
	cudaFree(dev_unsortedVectors);
	cudaFree(dev_reversedVectors);
	cudaFree(dev_sortedReversedVectors);
	cudaFree(dev_A);
	cudaFree(dev_A_r);
	cudaFree(dev_newPositions);
	cudaFree(dev_newReversedPositions);
	cudaFree(dev_keys);


	return cudaStatus;

}


__global__ void reverseVectors(const char* vectors, int nVectors, int numOfCharsPerVector, char* reversedVectors)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < nVectors * numOfCharsPerVector) {
		int vectorId = idx / numOfCharsPerVector;
		int byteId = idx % numOfCharsPerVector;
		char byteToReverse = vectors[vectorId * numOfCharsPerVector + (numOfCharsPerVector - 1 - byteId)];
		char reversedByte = 0;
		for (int bit = 0; bit < 8; ++bit) {
			if (byteToReverse & (1 << bit)) {
				reversedByte |= (1 << (7 - bit));
			}
		}
		reversedVectors[vectorId * numOfCharsPerVector + byteId] = reversedByte;
	}
}

void newRadixSortGPU(char* vectors, int nVectors, int numOfCharsPerVector, int* newPositions, char* dev_sortedVectors)
{
	int blockCount = (nVectors + BLOCKSIZE - 1) / BLOCKSIZE;

	cudaError_t cudaStatus;
	int* dev_sums = 0;
	cudaStatus = cudaMalloc((void**)&dev_sums, blockCount * sizeof(int));
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc failed!");
	}
	int* dev_bits = 0;
	cudaStatus = cudaMalloc((void**)&dev_bits, blockCount * BLOCKSIZE * sizeof(int));
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc failed!");
	}
	int* dev_originalBits = 0;
	cudaStatus = cudaMalloc((void**)&dev_originalBits, blockCount * BLOCKSIZE * sizeof(int));
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc failed!");
	}
	int* dev_newIndices = 0;
	cudaStatus = cudaMalloc((void**)&dev_newIndices, nVectors * sizeof(int));
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc failed!");
	}
	int* indices = new int[nVectors];
	for (int i = 0; i < nVectors; i++)
	{
		indices[i] = i;
	}

	int* dev_indices = 0;
	cudaStatus = cudaMalloc((void**)&dev_indices, nVectors * sizeof(int));
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc failed!");
	}
	cudaStatus = cudaMemcpy(dev_indices, indices, nVectors * sizeof(int), cudaMemcpyHostToDevice);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemcpy failed!");
	}

	for (int bitPosition = numOfCharsPerVector * 8 - 1; bitPosition >= 0; bitPosition--)
	{
		newRadixSortKernel << <blockCount, BLOCKSIZE / 2, BLOCKSIZE * sizeof(int) >> > (vectors, nVectors, numOfCharsPerVector, dev_bits, dev_originalBits, dev_indices, bitPosition, dev_sums);
		cudaStatus = cudaGetLastError();
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "cudaDeviceSynchronize returned error code %d after launching newRadixSortKernel!\n", cudaStatus);
		}
		thrust::device_ptr<int> dev_sums_ptr(dev_sums);
		thrust::exclusive_scan(dev_sums_ptr, dev_sums_ptr + blockCount, dev_sums_ptr);
		cudaStatus = cudaGetLastError();
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "thrust exclusive_scan failed: %s\n", cudaGetErrorString(cudaStatus));
		}
		newSplitKernel << <blockCount, BLOCKSIZE >> > (vectors, nVectors, numOfCharsPerVector, dev_indices, dev_newIndices, dev_bits, dev_originalBits, dev_sums);
		cudaStatus = cudaGetLastError();
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "cudaDeviceSynchronize returned error code %d after launching newSplitKernel!\n", cudaStatus);
		}

		int* temp = dev_indices;
		dev_indices = dev_newIndices;
		dev_newIndices = temp;

	}
	permutate << <blockCount, BLOCKSIZE >> > (vectors, nVectors, numOfCharsPerVector, dev_indices, dev_sortedVectors);
	cudaStatus = cudaGetLastError();
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaDeviceSynchronize returned error code %d after launching permutate!\n", cudaStatus);
	}
	getNewPositions << <blockCount, BLOCKSIZE >> > (dev_indices, nVectors, numOfCharsPerVector, newPositions);
	cudaStatus = cudaGetLastError();
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaDeviceSynchronize returned error code %d after launching getNewPositions!\n", cudaStatus);
	}
	cudaFree(dev_sums);
	cudaFree(dev_bits);
	cudaFree(dev_originalBits);
	cudaFree(dev_newIndices);
	cudaFree(dev_indices);
	delete[] indices;

}

__global__ void newRadixSortKernel(char* vectors, int nVectors, int numOfCharsPerVector, int* bits, int* originalBits, int* indices, int bitPosition, int* sums)
{
	extern __shared__ int tempBits[];
	int gid = blockIdx.x * blockDim.x + threadIdx.x;
	int tid = threadIdx.x;
	tempBits[2 * tid] = 0;
	tempBits[2 * tid + 1] = 0;
	__syncthreads();
	if (gid < nVectors / 2)
	{
		int byteIndex = bitPosition / 8;
		int bitIndex = bitPosition % 8;
		char byteValue1 = vectors[indices[2 * gid] * numOfCharsPerVector + byteIndex];
		char byteValue2 = vectors[indices[2 * gid + 1] * numOfCharsPerVector + byteIndex];
		int bitValue1 = (byteValue1 >> (7 - bitIndex)) & 1;
		int bitValue2 = (byteValue2 >> (7 - bitIndex)) & 1;
		tempBits[2 * tid] = bitValue1;
		tempBits[2 * tid + 1] = bitValue2;
		originalBits[2 * gid] = bitValue1;
		originalBits[2 * gid + 1] = bitValue2;
	}
	else if (nVectors % 2 == 1 && gid == nVectors / 2)
	{
		int byteIndex = bitPosition / 8;
		int bitIndex = bitPosition % 8;
		char byteValue1 = vectors[indices[2 * gid] * numOfCharsPerVector + byteIndex];
		int bitValue1 = (byteValue1 >> (7 - bitIndex)) & 1;
		tempBits[2 * tid] = bitValue1;
		originalBits[2 * gid] = bitValue1;
	}
	__syncthreads();
	blockScan();
	__syncthreads();
	if (tid == 1)
	{
		sums[blockIdx.x] = tempBits[BLOCKSIZE - 1] + originalBits[(blockIdx.x + 1) * BLOCKSIZE - 1];
	}
	bits[2 * gid] = tempBits[2 * tid];
	bits[2 * gid + 1] = tempBits[2 * tid + 1];
}

__global__ void newSplitKernel(char* vectors, int nVectors, int numOfCharsPerVector, int* indices, int* newIndices, int* bits, int* originalBits, int* sums)
{
	int gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid < nVectors)
	{
		if (originalBits[gid] == 0)
		{
			int pos = gid - (sums[blockIdx.x] + bits[gid]);
			newIndices[pos] = indices[gid];
		}
		else
		{
			int totalZeros = nVectors - (sums[gridDim.x - 1] + bits[nVectors - 1] + originalBits[nVectors - 1]);
			int pos = totalZeros + sums[blockIdx.x] + bits[gid];
			newIndices[pos] = indices[gid];
		}
	}
}

__device__ void blockScan()
{
	int thid = threadIdx.x;
	extern __shared__ int temp[];
	int offset = 1;
	int n = BLOCKSIZE;

	for (int d = n >> 1; d > 0; d >>= 1)
	{
		__syncthreads();
		if (thid < d)
		{
			int ai = offset * (2 * thid + 1) - 1;
			int bi = offset * (2 * thid + 2) - 1;
			temp[bi] += temp[ai];
		}
		offset *= 2;
	}
	if (thid == 0) { temp[n - 1] = 0; }
	for (int d = 1; d < n; d *= 2)
	{
		offset >>= 1;
		__syncthreads();
		if (thid < d)
		{
			int ai = offset * (2 * thid + 1) - 1;
			int bi = offset * (2 * thid + 2) - 1;
			int t = temp[ai];
			temp[ai] = temp[bi];
			temp[bi] += t;
		}
	}
}

__global__ void permutate(const char* vectors, int nVectors, int numOfCharsPerVector, int* new_indices, char* permutatedVectors)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < nVectors)
	{
		for (int j = 0; j < numOfCharsPerVector; ++j) {
			permutatedVectors[idx * numOfCharsPerVector + j] = vectors[new_indices[idx] * numOfCharsPerVector + j];
		}
	}
}

__global__ void getNewPositions(int* indices, int nVectors, int numOfCharsPerVector, int* newPositions)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < nVectors)
		newPositions[indices[idx]] = idx;
}

void xorVectors(const char* vectors, int nVectors, int numOfCharsPerVector)
{
	char* temp = 0;
	cudaError_t cudaStatus;
	cudaStatus = cudaMalloc((void**)&temp, nVectors * numOfCharsPerVector);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc failed!");
	}
	cudaStatus = cudaMemset(temp, 0, nVectors * numOfCharsPerVector);
	int blockCount = (nVectors + BLOCKSIZE - 1) / BLOCKSIZE;
	xorKernel << <blockCount, BLOCKSIZE >> > (vectors, nVectors, numOfCharsPerVector, temp);
	cudaStatus = cudaDeviceSynchronize();
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaDeviceSynchronize returned error code %d after launching xorKernel!\n", cudaStatus);
	}
	cudaStatus = cudaMemcpy((void*)vectors, temp, nVectors * numOfCharsPerVector, cudaMemcpyDeviceToDevice);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemcpy failed!");
	}
	cudaFree(temp);

}

__global__ void xorKernel(const char* vectors, int nVectors, int numOfCharsPerVector, char* result)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < nVectors - 1)
	{
		for (int j = 0; j < numOfCharsPerVector; ++j) {
			result[idx * numOfCharsPerVector + j] = vectors[idx * numOfCharsPerVector + j] ^ vectors[(idx + 1) * numOfCharsPerVector + j];
		}
	}
}

__global__ void constructTable(const char* vectors, int nVectors, int numOfCharsPerVector, int* table)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < nVectors * numOfCharsPerVector)
	{
		int i = idx / numOfCharsPerVector;
		int j = idx % numOfCharsPerVector;
		char byte = vectors[i * numOfCharsPerVector + j];
		for (int bit = 0; bit < 8; ++bit) {
			int bitValue = (byte >> (7 - bit)) & 1;
			table[(i * numOfCharsPerVector + j) * 8 + bit] = bitValue;

		}
	}
}

__global__ void cumOrTableKernel(int* table, int nVectors, int numOfCharsPerVector)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < nVectors)
	{
		int cumOr = 0;
		for (int i = 0; i < numOfCharsPerVector * 8; i++)
		{
			int val = table[idx * numOfCharsPerVector * 8 + i];
			table[idx * numOfCharsPerVector * 8 + i] = cumOr;
			cumOr |= val;
		}
	}
}

__global__ void cumSumTable(int* table, int nVectors, int numOfCharsPerVector)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < numOfCharsPerVector * 8)
	{
		int sum = 0;
		for (int i = 0; i < nVectors; i++)
		{
			int val = table[i * numOfCharsPerVector * 8 + idx];
			table[i * numOfCharsPerVector * 8 + idx] = sum;
			sum += val;
		}
	}
}

__global__ void fillkeys(int* A, int* A_r, int nVectors, int numOfCharsPerVector, int* newPositions, int* newReversedPositions, uint64_t* keys, int* vectorIds)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < nVectors)
	{
		for (int j = 0; j < numOfCharsPerVector * 8; ++j) {
			vectorIds[idx * numOfCharsPerVector * 8 + j] = idx;
			uint64_t N2 = (uint64_t)nVectors * (uint64_t)nVectors;
			keys[idx * numOfCharsPerVector * 8 + j] = (uint64_t)j * N2 + (uint64_t)A[newPositions[idx] * numOfCharsPerVector * 8 + j] * (uint64_t)nVectors + (uint64_t)A_r[newReversedPositions[idx] * numOfCharsPerVector * 8 + numOfCharsPerVector * 8 - j - 1];
		}
	}
}

__global__ void findPairs(uint64_t* keys, int* vectorsIds, char* vectors, int nVectors, int numOfCharsPerVector, uint64_t* count, bool opt_verbose)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < nVectors * numOfCharsPerVector * 8 - 1)
	{
		if (keys[idx] == keys[idx + 1])
		{
			uint64_t i = atomicAdd((uint64_t*)count, 1);
			if (opt_verbose && i < 10)
			{
				char* vec1 = vectorToString(vectors, vectorsIds[idx], numOfCharsPerVector);
				char* vec2 = vectorToString(vectors, vectorsIds[idx + 1], numOfCharsPerVector);

				printf("-------- %d --------\n%s\n%s\n", i, vec1, vec2);
			}
		}
	}
}

__device__ char* vectorToString(char* vectors, int id, int numOfCharsPerVector)
{
	char* bits = new char[numOfCharsPerVector * 8 + 1];
	for (int i = 0; i < numOfCharsPerVector * 8; ++i) {
		int byteIndex = i / 8;
		int bitIndex = i % 8;
		char byte = vectors[id * numOfCharsPerVector + byteIndex];
		int bitValue = (byte >> (7 - bitIndex)) & 1;
		bits[i] = bitValue ? '1' : '0';
	}
	bits[numOfCharsPerVector * 8] = '\0';
	return bits;
}
