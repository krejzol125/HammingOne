
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <stdio.h>
#include <string>
#include <iostream>
#include "CPUFunctions.h"
#include "GPUFunctions.cuh"
#include "GeneralFunctions.h"
#include <chrono>
#include <thrust/scan.h>
#include <thrust/device_vector.h>
#include <thrust/count.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>
#define NUM_BANKS 16
#define LOG_NUM_BANKS 4
#define CONFLICT_FREE_OFFSET(n)((n) >> NUM_BANKS + (n) >> (2 * LOG_NUM_BANKS))


cudaError_t findNeighboursGPU(char* vectors, int nVectors, int vecLen);
__global__ void reverseVectors(const char* vectors, int nVectors, int numOfCharsPerVector, char* reversedVectors);
__global__ void permutate(const char* vectors, int nVectors, int numOfCharsPerVector, int* new_indices, char* permutatedVectors);

void radixSortGPU(char* vectors, int nVectors, int numOfCharsPerVector, int* newPositions);
__global__ void getNewPositions(int* indices, int nVectors, int numOfCharsPerVector, int* newPositions);
__global__ void getBits(const char* vectors, int nVectors, int numOfCharsPerVector, int* indices, int bitPosition, int* bits);
void split(const char* vectors, int nVectors, int numOfCharsPerVector, int* old_indices, int* sorted_indices, int* bits);
__global__ void splitKernel(int nVectors, int* old_indices, int* sorted_indices, int* bits, int* i_down, int* i_up, int total_zeros);
void xorVectors(const char* vectors, int nVectors, int numOfCharsPerVector);
__global__ void xorKernel(const char* vectors, int nVectors, int numOfCharsPerVector, char* result);
__global__ void constructTable(const char* vectors, int nVectors, int numOfCharsPerVector, int* table);
void cumOrTableThrust(int* table, int nVectors, int numOfCharsPerVector);
__global__ void cumOrTableKernel(int* table, int nVectors, int numOfCharsPerVector);
__global__ void cumSumTable(int* table, int nVectors, int numOfCharsPerVector);
__global__ void fillkeys(int* A, int* A_r, int nVectors, int numOfCharsPerVector, int* newPositions, int* newReversedPositions, uint64_t* keys, int* vectorIds);
__global__ void findPairs(uint64_t* keys, int nVectors, int numOfCharsPerVector, volatile int* count);
//__global__ void small_prescan(int* values, int* result, int n, int* sum);
//void sum_prescan(int* values, int size);
//__global__ void addBlockSums(int* values, int blockSum, int n);

int main(int argc, char* argv[])
{
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    char* path = argv[1];
    bool opt_cpu = false;
    bool opt_verbose = false;

    // parsujemy opcje od argv[2] wzwyż
    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];

        if (arg == "-c") {
            opt_cpu = true;
        }
        else if (arg == "-v") {
            opt_verbose = true;
        }
        else {
            std::cerr << "Nieznana opcja: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

	printf("Sciezka do pliku: %s\n", path);
	if (opt_cpu)
		printf("Opcja CPU wlaczona.\n");
	if (opt_verbose)
		printf("Opcja verbose wlaczona.\n");


	int nVectors = 0;
	int vecLen = 0;

	auto begin = std::chrono::steady_clock::now();
	std::string buffer = readFile(path, &nVectors, &vecLen);

	char* vectors = parseVectors(buffer, nVectors, vecLen);
	auto end = std::chrono::steady_clock::now();
	std::cout << "czas wczytywania danych: " << std::chrono::duration_cast<std::chrono::milliseconds>(end - begin).count() << " ms" << std::endl;

    int numOfCharsPerVector = vecLen / 8 + 1;


    begin = std::chrono::steady_clock::now();
    int CPUResult = findNeighboursCPU(vectors, nVectors, numOfCharsPerVector);
    end = std::chrono::steady_clock::now();
    printf("liczba par CPU: %d\n", CPUResult);
    std::cout << "czas: " << std::chrono::duration_cast<std::chrono::milliseconds>(end - begin).count() << " ms" << std::endl;

	begin = std::chrono::steady_clock::now();
    // Add vectors in parallel.
    cudaError_t cudaStatus = findNeighboursGPU(vectors, nVectors, numOfCharsPerVector);
    if (cudaStatus != cudaSuccess) {
        fprintf(stderr, "addWithCuda failed!");
        return 1;
    }
	end = std::chrono::steady_clock::now();
	std::cout << "czas GPU: " << std::chrono::duration_cast<std::chrono::milliseconds>(end - begin).count() << " ms" << std::endl;


    // cudaDeviceReset must be called before exiting in order for profiling and
    // tracing tools such as Nsight and Visual Profiler to show complete traces.
    cudaStatus = cudaDeviceReset();
    if (cudaStatus != cudaSuccess) {
        fprintf(stderr, "cudaDeviceReset failed!");
        return 1;
    }

    return 0;
}


#define BLOCKSIZE 1024  

// Helper function for using CUDA to add vectors in parallel.  
cudaError_t findNeighboursGPU(char* vectors, int nVectors, int numOfCharsPerVector)
{
	
    cudaError_t cudaStatus;
    int blockCount = (nVectors + BLOCKSIZE - 1) / BLOCKSIZE;
    int blockCountPerChar = (numOfCharsPerVector + BLOCKSIZE - 1) / BLOCKSIZE;
	int blockCountPerCharAndVector = (nVectors * numOfCharsPerVector + BLOCKSIZE - 1) / BLOCKSIZE;
	int blockCountCombined = (nVectors * numOfCharsPerVector * 8 + BLOCKSIZE - 1) / BLOCKSIZE;
	cudaEvent_t start, stop;
	auto begin = std::chrono::steady_clock::now();
	auto end = std::chrono::steady_clock::now();
	float milliseconds;
	// ========================================================
	// variables declaration
	// ========================================================
	char* reversedVectors = new char[nVectors * numOfCharsPerVector];
    char* dev_vectors = 0;
    char* dev_reversedVectors = 0;
	//char* dev_tempVectors = 0;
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
	volatile int* dev_neighbourCount = 0;
	int neighbourCount = 0;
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
	cudaEventRecord(start);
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


    cudaStatus = cudaMalloc((void**)&dev_reversedVectors, nVectors * numOfCharsPerVector);
    if (cudaStatus != cudaSuccess) {
        fprintf(stderr, "cudaMalloc failed!");
		goto Error;
    }
	cudaStatus = cudaDeviceSynchronize();
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaDeviceSynchronize returned error code %d after launching reverseVectors!\n", cudaStatus);
		goto Error;
	}
	/*cudaStatus = cudaMalloc((void**)&dev_tempVectors, nVectors * numOfCharsPerVector);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc failed!");
		goto Error;
	}*/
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


	//// ========================================================
	//// reverse test
	//// ========================================================
	// // Copy output vector from GPU buffer to host memory.  
	/*cudaStatus = cudaMemcpy(reversedVectors, dev_reversedVectors, nVectors * numOfCharsPerVector, cudaMemcpyDeviceToHost);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemcpy failed!");
		goto Error;
	}*/
	//printf("First 10 vectors: \n");
	//for (int i = 0; i < 10; ++i) {
	//	printf("Wektor %d: ", i);
	//	for (int j = 0; j < numOfCharsPerVector; ++j) {
	//		printf("%s ", charToBits(vectors[i * numOfCharsPerVector + j]));
	//	}
	//	printf("\n");
	//}
	//printf("First 10 reversed vectors: \n");
	//for (int i = 0; i < 10; ++i) {
	//	printf("Wektor %d: ", i);
	//	for (int j = 0; j < numOfCharsPerVector; ++j) {
	//		printf("%s ", charToBits(reversedVectors[i * numOfCharsPerVector + j]));
	//	}
	//	printf("\n");
	//}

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

	radixSortGPU(dev_vectors, nVectors, numOfCharsPerVector, dev_newPositions);
	radixSortGPU(dev_reversedVectors, nVectors, numOfCharsPerVector, dev_newReversedPositions);
	cudaStatus = cudaDeviceSynchronize();
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaDeviceSynchronize returned error code %d after launching radixSort!\n", cudaStatus);
		goto Error;
	}
	cudaEventRecord(stop);
	cudaEventSynchronize(stop);
	milliseconds = 0;
	cudaEventElapsedTime(&milliseconds, start, stop);
	cudaEventDestroy(start);
	cudaEventDestroy(stop);
	std::cout << "czas sortowania na GPU: " << milliseconds << " ms" << std::endl;

	//// ========================================================
	//// sort test
	//// ========================================================
	//cudaStatus = cudaMemcpy(vectors, dev_vectors, nVectors * numOfCharsPerVector, cudaMemcpyDeviceToHost);
	//if (cudaStatus != cudaSuccess) {
	//	fprintf(stderr, "cudaMemcpy failed!");
	//	goto Error;
	//}
	//cudaStatus = cudaMemcpy(reversedVectors, dev_reversedVectors, nVectors * numOfCharsPerVector, cudaMemcpyDeviceToHost);
	//if (cudaStatus != cudaSuccess) {
	//	fprintf(stderr, "cudaMemcpy failed!");
	//	goto Error;
	//}

	//printf("First 10 vectors after sort: \n");
	//for (int i = 0; i < 10; ++i) {
	//	printf("Wektor %d: ", i);
	//	for (int j = 0; j < numOfCharsPerVector; ++j) {
	//		printf("%s ", charToBits(vectors[i * numOfCharsPerVector + j]));
	//	}
	//	printf("\n");
	//}
	//printf("First 10 reversed vectors after sort: \n");
	//for (int i = 0; i < 10; ++i) {
	//	printf("Wektor %d: ", i);
	//	for (int j = 0; j < numOfCharsPerVector; ++j) {
	//		printf("%s ", charToBits(reversedVectors[i * numOfCharsPerVector + j]));
	//	}
	//	printf("\n");
	//}
	//cudaStatus = cudaMemcpy(newPositions, dev_newPositions, nVectors * sizeof(int), cudaMemcpyDeviceToHost);
	//if (cudaStatus != cudaSuccess) {
	//	fprintf(stderr, "cudaMemcpy failed!");
	//	goto Error;
	//}

	//printf("Vectors on old positions: \n");
	//for (int i = 0; i < 10; ++i) {
	//	printf("Wektor %d (nowa pozycja %d): ", i, newPositions[i]);
	//	for (int j = 0; j < numOfCharsPerVector; ++j) {
	//		printf("%s ", charToBits(vectors[newPositions[i] * numOfCharsPerVector + j]));
	//	}
	//	printf("\n");
	//}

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

	//// ========================================================
	//// xor test
	//// ========================================================
	//cudaStatus = cudaMemcpy(vectors, dev_vectors, nVectors * numOfCharsPerVector, cudaMemcpyDeviceToHost);
	//if (cudaStatus != cudaSuccess) {
	//	fprintf(stderr, "cudaMemcpy failed!");
	//	goto Error;
	//}
	//cudaStatus = cudaMemcpy(reversedVectors, dev_reversedVectors, nVectors * numOfCharsPerVector, cudaMemcpyDeviceToHost);
	//if (cudaStatus != cudaSuccess) {
	//	fprintf(stderr, "cudaMemcpy failed!");
	//	goto Error;
	//}

	//printf("First 10 vectors after xor: \n");
	//for (int i = 0; i < 10; ++i) {
	//	printf("Wektor %d: ", i);
	//	for (int j = 0; j < numOfCharsPerVector; ++j) {
	//		printf("%s ", charToBits(vectors[i * numOfCharsPerVector + j]));
	//	}
	//	printf("\n");
	//}
	//printf("First 10 reversed vectors after xor: \n");
	//for (int i = 0; i < 10; ++i) {
	//	printf("Wektor %d: ", i);
	//	for (int j = 0; j < numOfCharsPerVector; ++j) {
	//		printf("%s ", charToBits(reversedVectors[i * numOfCharsPerVector + j]));
	//	}
	//	printf("\n");
	//}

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
	constructTable << <blockCount, BLOCKSIZE>> > (dev_vectors, nVectors, numOfCharsPerVector, dev_A);
	constructTable << <blockCount, BLOCKSIZE >> > (dev_reversedVectors, nVectors, numOfCharsPerVector, dev_A_r);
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

	//// ========================================================
	//// table test
	//// ========================================================
	//cudaStatus = cudaMemcpy(table, dev_A, nVectors * numOfCharsPerVector * 8 * sizeof(int), cudaMemcpyDeviceToHost);
	//if (cudaStatus != cudaSuccess) {
	//	fprintf(stderr, "cudaMemcpy failed!");
	//	goto Error;
	//}
	//printf("First 10 vectors table: \n");
	//for (int i = 0; i < 10; ++i) {
	//	printf("Wektor %d: ", i);
	//	for (int j = 0; j < numOfCharsPerVector * 8; ++j) {
	//		printf("%d", table[i * numOfCharsPerVector * 8 + j]);
	//	}
	//	printf("\n");
	//}

	// ========================================================
	// table cumOr
	// ========================================================
	cudaEventCreate(&start);
	cudaEventCreate(&stop);
	cudaEventRecord(start);
	cumOrTableKernel <<<blockCount, BLOCKSIZE >>>(dev_A, nVectors, numOfCharsPerVector);
	cudaStatus = cudaDeviceSynchronize();
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaDeviceSynchronize returned error code %d after launching cumOrTable!\n", cudaStatus);
		goto Error;
	}
	cumOrTableKernel <<<blockCount, BLOCKSIZE >>>(dev_A_r, nVectors, numOfCharsPerVector);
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


	//// ========================================================
	//// cumOr test
	//// ========================================================
	//cudaStatus = cudaMemcpy(table, dev_A, nVectors * numOfCharsPerVector * 8 * sizeof(int), cudaMemcpyDeviceToHost);
	//if (cudaStatus != cudaSuccess) {
	//	fprintf(stderr, "cudaMemcpy failed!");
	//	goto Error;
	//}
	//printf("First 10 vectors cumOr table: \n");
	//for (int i = 0; i < 10; ++i) {
	//	printf("Wektor %d: ", i);
	//	for (int j = 0; j < numOfCharsPerVector * 8; ++j) {
	//		printf("%d", table[i * numOfCharsPerVector * 8 + j]);
	//	}
	//	printf("\n");
	//}

	// ========================================================
	// table cumSum
	// ========================================================
	cudaEventCreate(&start);
	cudaEventCreate(&stop);
	cudaEventRecord(start);
	cumSumTable << <blockCountPerChar, BLOCKSIZE >> > (dev_A, nVectors, numOfCharsPerVector);
	cudaStatus = cudaDeviceSynchronize();
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaDeviceSynchronize returned error code %d after launching cumsumTable!\n", cudaStatus);
		goto Error;
	}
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


	//// ========================================================
	//// cumSum test
	//// ========================================================
	//cudaStatus = cudaMemcpy(table, dev_A, nVectors * numOfCharsPerVector * 8 * sizeof(int), cudaMemcpyDeviceToHost);
	//if (cudaStatus != cudaSuccess) {
	//	fprintf(stderr, "cudaMemcpy failed!");
	//	goto Error;
	//}	
	//printf("First 10 vectors final table: \n");
	//for (int i = 0; i < 10; ++i) {
	//	printf("Wektor %d: ", i);
	//	for (int j = 0; j < numOfCharsPerVector * 8; ++j) {
	//		printf("%d", table[i * numOfCharsPerVector * 8 + j]);
	//	}
	//	printf("\n");
	//}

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
	cudaStatus = cudaMemset(dev_vectorsIds, 0, nVectors * numOfCharsPerVector * 8 * sizeof(int));
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemset failed(dev_vectorsIds)!");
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


	//// ========================================================
	//// tuples test
	//// ========================================================
	//cudaStatus = cudaMemcpy(keys, dev_keys, nVectors * numOfCharsPerVector * 8 * sizeof(uint64_t), cudaMemcpyDeviceToHost);
	//if (cudaStatus != cudaSuccess) {
	//	fprintf(stderr, "cudaMemcpy failed(keys)!");
	//	goto Error;
	//}
	//cudaStatus = cudaMemcpy(vectorsIds, dev_vectorsIds, nVectors * numOfCharsPerVector * 8 * sizeof(int), cudaMemcpyDeviceToHost);
	//if (cudaStatus != cudaSuccess) {
	//	fprintf(stderr, "cudaMemcpy failed(vectorsIds)!");
	//	goto Error;
	//}
	//printf("First 10 keys: \n");
	//for (int i = 0; i < 10; ++i) {
	//	int id = vectorsIds[i];
	//	int k1 = (int)(keys[i] / (nVectors * nVectors));
	//	int k2 = (int)((keys[i] / nVectors) % nVectors);
	//	int k3 = (int)(keys[i] % (nVectors));	
	//	//printf("%d %d %d %d\n", vectorsIds[i], (int)(keys[i]/(nVectors*nVectors)), (int)((keys[i]/nVectors)%nVectors), (int)(keys[i]%(nVectors)));
	//	printf("Key %d (vector id %d): (%d, %d, %d)\n", i, id, k1, k2, k3);
	//}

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

	//// ========================================================
	//// tuples sort test
	//// ========================================================
	//cudaStatus = cudaMemcpy(keys, dev_keys, nVectors * numOfCharsPerVector * 8 * sizeof(uint64_t), cudaMemcpyDeviceToHost);
	//if (cudaStatus != cudaSuccess) {
	//	fprintf(stderr, "cudaMemcpy failed(keys)!");
	//	goto Error;
	//}
	//cudaStatus = cudaMemcpy(vectorsIds, dev_vectorsIds, nVectors * numOfCharsPerVector * 8 * sizeof(int), cudaMemcpyDeviceToHost);
	//if (cudaStatus != cudaSuccess) {
	//	fprintf(stderr, "cudaMemcpy failed(vectorsIds)!");
	//	goto Error;
	//}
	//printf("First 10 sorted keys: \n");
	//for (int i = 0; i < 10; ++i) {
	//	int id = vectorsIds[i];
	//	int k1 = (int)(keys[i] / (nVectors * nVectors));
	//	int k2 = (int)((keys[i] / nVectors) % nVectors);
	//	int k3 = (int)(keys[i] % (nVectors));
	//	//printf("%d %d %d %d\n", vectorsIds[i], (int)(keys[i]/(nVectors*nVectors)), (int)((keys[i]/nVectors)%nVectors), (int)(keys[i]%(nVectors)));
	//	printf("Key %d (vector id %d): (%d, %d, %d)\n", i, id, k1, k2, k3);
	//}


	// ========================================================
	// counting neighbours
	// ========================================================
	cudaEventCreate(&start);
	cudaEventCreate(&stop);
	cudaEventRecord(start);
	cudaStatus = cudaMalloc((void**)&dev_neighbourCount, sizeof(int));
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc failed(dev_neighbourCount)!");
		goto Error;
	}
	cudaStatus = cudaMemset((void*)dev_neighbourCount, 0, sizeof(int));
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemset failed(dev_neighbourCount)!");
		goto Error;
	}
	findPairs << <blockCountCombined, BLOCKSIZE >> > (dev_keys, nVectors, numOfCharsPerVector, dev_neighbourCount);
	cudaStatus = cudaDeviceSynchronize();
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaDeviceSynchronize returned error code %d after launching findPairs!\n", cudaStatus);
		goto Error;
	}
	cudaStatus = cudaMemcpy((void*)&neighbourCount, (void*)dev_neighbourCount, sizeof(int), cudaMemcpyDeviceToHost);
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
	printf("Liczba par na GPU: %d\n", neighbourCount);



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
    cudaFree(dev_reversedVectors);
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




void radixSortGPU(char* vectors, int nVectors, int numOfCharsPerVector, int* newPositions)
{
	char* dev_sortedVectors;
	int* dev_sortedIndices;
	int* sortedIndices = new int[nVectors];
	int blockCount = (nVectors + BLOCKSIZE - 1) / BLOCKSIZE;
	cudaError_t cudaStatus;
	for (int i = 0; i < nVectors; i++)
	{
		sortedIndices[i] = i;
	}
	cudaStatus = cudaMalloc((void**)&dev_sortedIndices, nVectors * sizeof(int));
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc failed!");
	}
	cudaStatus = cudaMemcpy(dev_sortedIndices, sortedIndices, nVectors * sizeof(int), cudaMemcpyHostToDevice);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemcpy failed!");
	}
	cudaStatus = cudaMalloc((void**)&dev_sortedVectors, nVectors * numOfCharsPerVector);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc failed!");
	}
	for (int bitPosition = numOfCharsPerVector * 8 - 1; bitPosition >= 0; bitPosition--)
	{
		int* dev_bits;
		int* dev_newSortedIndices;
		cudaStatus = cudaMalloc((void**)&dev_bits, nVectors * sizeof(int));
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "cudaMalloc failed!");
		}
		cudaStatus = cudaMemset(dev_bits, 0, nVectors * sizeof(int));
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "cudaMemset failed!");
		}
		cudaStatus = cudaMalloc((void**)&dev_newSortedIndices, nVectors * sizeof(int));
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "cudaMalloc failed!");
		}
        
        getBits << <blockCount, BLOCKSIZE >> > (vectors, nVectors, numOfCharsPerVector, dev_sortedIndices, bitPosition, dev_bits);
        cudaStatus = cudaDeviceSynchronize();
        if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "cudaDeviceSynchronize returned error after launching getBits: %s\n", cudaGetErrorString(cudaStatus));
        }
		/*printf("Bits for position %d:\n", bitPosition);
		for (int i = 0; i < nVectors; i++)
		{
			int bit;
			int id;
			cudaMemcpy(&id, &dev_sortedIndices[i], sizeof(int), cudaMemcpyDeviceToHost);
			cudaMemcpy(&bit, &dev_bits[id], sizeof(int), cudaMemcpyDeviceToHost);
			printf("Bit %d: %d\n", i, bit);
		}*/
		split(vectors, nVectors, numOfCharsPerVector, dev_sortedIndices, dev_newSortedIndices, dev_bits);
		cudaStatus = cudaMemcpy(dev_sortedIndices, dev_newSortedIndices, nVectors * sizeof(int), cudaMemcpyDeviceToDevice);
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "cudaMemcpy failed!");
		}
		cudaFree(dev_newSortedIndices);
		//cudaFree(dev_sortedIndices);
		//cudaFree(dev_bits);
	}
	permutate << <blockCount, BLOCKSIZE >> > (vectors, nVectors, numOfCharsPerVector, dev_sortedIndices, dev_sortedVectors);
	cudaStatus = cudaDeviceSynchronize();
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaDeviceSynchronize returned error code %d after launching permutate!\n", cudaStatus);
	}
	getNewPositions << <blockCount, BLOCKSIZE >> > (dev_sortedIndices, nVectors, numOfCharsPerVector, newPositions);
	cudaStatus = cudaDeviceSynchronize();
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaDeviceSynchronize returned error code %d after launching getNewPositions!\n", cudaStatus);
	}
	cudaFree(dev_sortedIndices);
	cudaStatus = cudaMemcpy(vectors, dev_sortedVectors, nVectors * numOfCharsPerVector, cudaMemcpyDeviceToHost);
	/*printf("First 10 vectors after full radix sort: \n");
	for (int i = 0; i < 10; ++i) {
		printf("Wektor %d: ", i);
		for (int j = 0; j < numOfCharsPerVector; ++j) {
			char byte;
			cudaMemcpy(&byte, &vectors[i * numOfCharsPerVector + j], sizeof(char), cudaMemcpyDeviceToHost);
			printf("%s ", charToBits(byte));
		}
		printf("\n");
	}*/
	cudaFree(dev_sortedVectors);
}

void split(const char* vectors, int nVectors, int numOfCharsPerVector, int* old_indices, int* sorted_indices, int* bits)
{
	int* i_down;
	int* i_up;
	cudaError_t cudaStatus;
	cudaStatus = cudaMalloc((void**)&i_down, nVectors * sizeof(int));
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc failed(i_down)!");
	}
	cudaStatus = cudaMalloc((void**)&i_up, nVectors * sizeof(int));
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc failed(i_up)!");
	}

	thrust::device_ptr<int> dev_bits_ptr(bits);
    cudaStatus = cudaGetLastError();
    if (cudaStatus != cudaSuccess) {
        fprintf(stderr, "thrust device pointer cast failed (bits): %s\n", cudaGetErrorString(cudaStatus));
    }
	thrust::device_ptr<int> dev_i_down_ptr = thrust::device_pointer_cast(i_down);
	cudaStatus = cudaGetLastError();
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "thrust device pointer cast failed (i_down): %s\n", cudaGetErrorString(cudaStatus));
	}
	thrust::device_ptr<int> dev_i_up_ptr = thrust::device_pointer_cast(i_up);
	cudaStatus = cudaGetLastError();
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "thrust device pointer cast failed (i_up): %s\n", cudaGetErrorString(cudaStatus));
	}

    

	thrust::exclusive_scan(dev_bits_ptr, dev_bits_ptr + nVectors, dev_i_up_ptr);
	thrust::transform(dev_bits_ptr, dev_bits_ptr + nVectors, dev_i_down_ptr, [] __device__(int x) { return 1 - x; });
	thrust::exclusive_scan(dev_i_down_ptr, dev_i_down_ptr + nVectors, dev_i_down_ptr);
	int total_zeros = thrust::count(dev_bits_ptr, dev_bits_ptr + nVectors, 0);
	int blockCount = (nVectors + BLOCKSIZE - 1) / BLOCKSIZE;
	splitKernel << <blockCount, BLOCKSIZE >> > (nVectors, old_indices, sorted_indices, bits, i_down, i_up, total_zeros);
	cudaFree(i_down);
	cudaFree(i_up);
	cudaStatus = cudaDeviceSynchronize();
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaDeviceSynchronize returned error code %d after launching splitKernel!\n", cudaStatus);
	}
}

__global__ void getBits(const char* vectors, int nVectors, int numOfCharsPerVector, int* indices, int bitPosition, int* bits)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < nVectors)
	{
		int byteIndex = bitPosition / 8;
		int bitIndex = bitPosition % 8;
		char byteValue = vectors[indices[idx] * numOfCharsPerVector + byteIndex];
		//printf("idx: %d, vector: %d, byte %d: %s\n", idx, indices[idx], byteIndex, charToBits1(byteValue));
		int bitValue = (byteValue >> (7 - bitIndex)) & 1;
		bits[idx] = bitValue;
	}
}

__global__ void splitKernel(int nVectors, int* old_indices, int* sorted_indices, int* bits, int* i_down, int* i_up, int total_zeros)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < nVectors)
	{
		if (bits[idx] == 0)
		{
			int pos = i_down[idx];
			sorted_indices[pos] = old_indices[idx];
		}
		else
		{
			int pos = total_zeros + i_up[idx];
			sorted_indices[pos] = old_indices[idx];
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
			char v1 = vectors[idx * numOfCharsPerVector + j];
			char v2 = vectors[(idx + 1) * numOfCharsPerVector + j];
			char xorResult = v1 ^ v2;
			result[idx * numOfCharsPerVector + j] = xorResult;
		}
	}
}

__global__ void constructTable(const char* vectors, int nVectors, int numOfCharsPerVector, int* table)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < nVectors)
	{
		for (int j = 0; j < numOfCharsPerVector; ++j) {
			char byte = vectors[idx * numOfCharsPerVector + j];
			for (int bit = 0; bit < 8; ++bit) {
				int bitValue = (byte >> (7 - bit)) & 1;
				table[(idx*numOfCharsPerVector + j) * 8 + bit] = bitValue;
				
			}
		}
	}
}

void cumOrTableThrust(int* table, int nVectors, int numOfCharsPerVector)
{
	thrust::device_ptr<int> dev_table_ptr = thrust::device_pointer_cast(table);
	for (int i = 0; i < nVectors; i++)
	{
		thrust::exclusive_scan(dev_table_ptr + i * numOfCharsPerVector * 8, dev_table_ptr + (i + 1) * numOfCharsPerVector * 8, dev_table_ptr + i * numOfCharsPerVector * 8, 0, thrust::bit_or<int>()); //boolean type scan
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
	if (idx < numOfCharsPerVector*8)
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
			//int val;
			//val = table[(idx * numOfCharsPerVector + (j / 8)) * 8 + (j % 8)];
			//keys[idx * numOfCharsPerVector * 8 + j] = val;
			vectorIds[idx * numOfCharsPerVector * 8 + j] = idx;
			uint64_t N2 = (uint64_t)nVectors * (uint64_t)nVectors;
			keys[idx * numOfCharsPerVector * 8 + j] = (uint64_t)j * N2 + (uint64_t)A[newPositions[idx] * numOfCharsPerVector * 8 + j] * (uint64_t)nVectors + (uint64_t)A_r[newReversedPositions[idx] * numOfCharsPerVector * 8 + numOfCharsPerVector * 8 - j - 1];
		}
	}
}

__global__ void findPairs(uint64_t* keys, int nVectors, int numOfCharsPerVector, volatile int* count)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < nVectors * numOfCharsPerVector * 8 - 1)
	{
		if (keys[idx] == keys[idx + 1])
		{
			atomicAdd((int*)count, 1);
		}
	}
}

//
//void sum_prescan(int* values, int size)
//{
//	int B = 1024; // block size
//	int numBlocks = (size + B - 1) / B;
//	int* dev_sums;
//	cudaError_t cudaStatus;
//	cudaStatus = cudaMalloc((void**)&dev_sums, numBlocks * sizeof(int));
//	if (cudaStatus != cudaSuccess)
//	{
//		printf("mallocFailed");
//	}
//	cudaStatus = cudaMemset(dev_sums, 0, numBlocks * sizeof(int));
//	if (cudaStatus != cudaSuccess)
//	{
//		printf("memsetFailed");
//	}
//
//	// Step 1: Scan each block
//    int blockSize;
//	for (int i = 0; i < numBlocks; i++)
//	{
//		if (B > size - i * B)
//			blockSize = size - i * B;
//		else
//			blockSize = B;
//		small_prescan << <1, blockSize / 2, blockSize * sizeof(int) >> > (&values[i * B], &values[i * B], blockSize, &dev_sums[i]);
//	}
//	// Step 2: Scan the block sums
//	if (numBlocks > 1)
//	{
//		/*printf("numBlocks: %d, blockSize: %d", numBlocks, blockSize);
//		for (int i = 0; i < numBlocks; i++)
//		{
//			cudaMemcpy(&dev_sums[i], &values[(i + 1) * B - 1], sizeof(int), cudaMemcpyDeviceToDevice);
//			
//		}*/
//		sum_prescan(dev_sums, numBlocks);
//		// Step 3: Add the block sums to each block
//		for (int i = 1; i < numBlocks; i++)
//		{
//			int BlockSize;
//			if (B > size - i * B)
//				BlockSize = size - i * B;
//			else
//				BlockSize = B;
//			int val;
//			cudaMemcpy(&val, &dev_sums[i], sizeof(int), cudaMemcpyDeviceToHost);
//			printf("block sum %d: %d\n", i, val);
//			/*cudaMemcpy(&val, &values[i * B], sizeof(int), cudaMemcpyDeviceToHost);
//			printf("vla: %d", val);*/
//
//			addBlockSums << <1, BlockSize >> > (&values[i * B], val, BlockSize);
//		}
//	}
//	cudaFree(dev_sums);
//}
//
//__global__ void addBlockSums(int* values, int blockSum, int n)
//{
//	int idx = threadIdx.x;
//	if (idx < n)
//	{
//		values[idx] += blockSum;
//	}
//}
//
//__global__ void small_prescan(int* values, int* result, int n, int* sum)
//{
//    extern __shared__ int temp[];
//	int thid = threadIdx.x;
//	int offset = 1;
//
//    int ai = thid;
//    int bi = thid + (n / 2);
//    int bankOffsetA = CONFLICT_FREE_OFFSET(ai);
//    int bankOffsetB = CONFLICT_FREE_OFFSET(bi);
//    temp[ai + bankOffsetA] = values[ai];
//    temp[bi + bankOffsetB] = values[bi];
//
//	for (int d = n >> 1; d > 0; d >>= 1)
//	{
//		__syncthreads();
//		if (thid < d)
//		{
//			int ai = offset * (2 * thid + 1) - 1;
//			int bi = offset * (2 * thid + 2) - 1;
//            ai += CONFLICT_FREE_OFFSET(ai);
//            bi += CONFLICT_FREE_OFFSET(bi);
//			temp[bi] += temp[ai];
//		}
//		offset *= 2;
//	}
//	// Clear the last element.
//	*sum = temp[n - 1 + CONFLICT_FREE_OFFSET(n - 1)];
//	if (thid == 0) { temp[n - 1 + CONFLICT_FREE_OFFSET(n - 1)] = 0;; } // Clear the last element
//	// Traverse down tree & build scan.
//	for (int d = 1; d < n; d *= 2)
//	{
//		offset >>= 1;
//		__syncthreads();
//		if (thid < d)
//		{
//			int ai = offset * (2 * thid + 1) - 1;
//			int bi = offset * (2 * thid + 2) - 1;
//			int t = temp[ai];
//			temp[ai] = temp[bi];
//			temp[bi] += t;
//		}
//	}
//	__syncthreads();
//	// Write results to device memory.
//    result[ai] = temp[ai + bankOffsetA];
//    result[bi] = temp[bi + bankOffsetB];
//}
