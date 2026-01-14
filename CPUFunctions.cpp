
#include <stdio.h>
#include <cuda_runtime.h>
#include "GeneralFunctions.h"
#include "CPUFunctions.h"

char* reverseVectors(const char* vectors, int nVectors, int numOfCharsPerVector)
{
	//int numOfCharsPerVector = vecLen / 8 + 1;
	char* reversedVectors = (char*)malloc(nVectors * numOfCharsPerVector);
	for (int i = 0; i < nVectors; ++i) {
		for (int j = 0; j < numOfCharsPerVector; ++j) {
			char byteToReverse = vectors[i * numOfCharsPerVector + (numOfCharsPerVector - 1 - j)];
			char reversedByte = 0;
			for (int bit = 0; bit < 8; ++bit) {
				if (byteToReverse & (1 << bit)) {
					reversedByte |= (1 << (7 - bit));
				}
			}
			reversedVectors[i * numOfCharsPerVector + j] = reversedByte;
		}
	}
	return reversedVectors;
}

int* radixSort(const char* vectors, int nVectors, int numOfCharsPerVector)
{
	//int numOfCharsPerVector = vecLen / 8 + 1;
	int* indices = new int[nVectors];
	for (int i = 0; i < nVectors; ++i) {
		indices[i] = i;
	}
	//sortowanie pozycyjne od najmniej znacz¹cego bajtu do najbardziej
	for (int bytePos = numOfCharsPerVector - 1; bytePos >= 0; --bytePos) {
		//liczenie wyst¹pieñ ka¿dej wartoœci bajtu
		int count[256] = { 0 };
		for (int i = 0; i < nVectors; ++i) {
			unsigned char byteValue = vectors[indices[i] * numOfCharsPerVector + bytePos];
			count[byteValue]++;
		}
		//przekszta³cenie count w tablicê pozycji
		for (int i = 1; i < 256; ++i) {
			count[i] += count[i - 1];
		}

		//budowanie posortowanej tablicy indeksów
		int* sortedIndices = new int[nVectors];
		for (int i = nVectors - 1; i >= 0; --i) {
			unsigned char byteValue = vectors[indices[i] * numOfCharsPerVector + bytePos];
			sortedIndices[count[byteValue] - 1] = indices[i];
			count[byteValue]--;
		}
		delete[] indices;
		indices = sortedIndices;
	}
	return indices;
}

uint64_t findNeighboursCPU(const char* vectors, int nVectors, int numOfCharsPerVector, bool opt_verbose)
{
	int pairCount = 0;

	char* reversedVectors = reverseVectors(vectors, nVectors, numOfCharsPerVector);

	int* sortedIndices = radixSort(vectors, nVectors, numOfCharsPerVector);
	int* sortedReversedIndices = radixSort(reversedVectors, nVectors, numOfCharsPerVector);


	uint32_t** A = constructTableACPU(vectors, nVectors, numOfCharsPerVector, sortedIndices);
	uint32_t** A_r = constructTableACPU(reversedVectors, nVectors, numOfCharsPerVector, sortedReversedIndices);


	int* newPositions = getNewPositions(sortedIndices, nVectors, numOfCharsPerVector);
	int* newReversedPositions = getNewPositions(sortedReversedIndices, nVectors, numOfCharsPerVector);

	int vecLen = numOfCharsPerVector * 8;

	int* t1 = new int[nVectors* vecLen];
	int* k1 = new int[nVectors * vecLen];
	int* k2 = new int[nVectors * vecLen];
	int* k3 = new int[nVectors * vecLen];
	uint64_t N2 = (uint64_t)nVectors * (uint64_t)nVectors;
	for (int i = 0; i < nVectors; ++i) {
		for (int j = 0; j < vecLen; ++j) {
			t1[i * vecLen + j] = i;
			k1[i * vecLen + j] = j;
			k2[i * vecLen + j] = A[newPositions[i]][j];
			k3[i * vecLen + j] = A_r[newReversedPositions[i]][vecLen - j - 1];
		}
	}

	uint64_t* sortedIndices2 = countSortByKey(k1, k2, k3, nVectors, vecLen);

	if (opt_verbose)
	{
		printf("Pierwsze 10 par:\n");
	}
	uint64_t pairsFound = 0;
	for (int i = 0; i < nVectors * vecLen - 1; i++)
	{
		if (k1[sortedIndices2[i]] == k1[sortedIndices2[i + 1]] &&
			k2[sortedIndices2[i]] == k2[sortedIndices2[i + 1]] &&
			k3[sortedIndices2[i]] == k3[sortedIndices2[i + 1]])
		{
			pairsFound++;
			if (opt_verbose && pairsFound <= 10) {
				printf("-------- %d --------\n", pairsFound-1);
				int index1 = t1[sortedIndices2[i]];
				int index2 = t1[sortedIndices2[i + 1]];
				for (int j = 0; j < numOfCharsPerVector; ++j) {
					printf("%s", charToBits(vectors[index1 * numOfCharsPerVector + j]));
				}
				printf("\n");
				for (int j = 0; j < numOfCharsPerVector; ++j) {
					printf("%s", charToBits(vectors[index2 * numOfCharsPerVector + j]));
				}
				printf("\n");
			}
		}
	}
	if (opt_verbose)
	{
		printf("------------------------------------------\n");
	}


	free(reversedVectors);
	free(A);
	free(A_r);
	delete[] newPositions;
	delete[] newReversedPositions;
	delete[] t1;
	delete[] k1;
	delete[] k2;
	delete[] k3;
	delete[] sortedIndices;
	delete[] sortedReversedIndices;
	delete[] sortedIndices2;



	return pairsFound;
}

uint64_t* countSortByKey(int k1[], int k2[], int k3[], int nVectors, int vecLen)
{
	uint64_t* indices = new uint64_t[nVectors * vecLen];
	for (int i = 0; i < nVectors * vecLen; ++i) {
		indices[i] = i;
	}
	int size = 0;
	if (nVectors > vecLen)
		size = nVectors;
	else
		size = vecLen;
	int* count = new int[size];
	int* keyTables[3] = { k1, k2, k3 };
	for (int pass = 2; pass >= 0; --pass) {
		for (int i = 0; i < size; ++i) {
			count[i] = 0;
		}
		for (int i = 0; i < nVectors * vecLen; ++i) {
			int keyValue = keyTables[pass][i];
			count[keyValue]++;
		}
		for (int i = 1; i < size; ++i) {
			count[i] += count[i - 1];
		}
		uint64_t* sortedIndices = new uint64_t[nVectors * vecLen];
		for (int i = nVectors * vecLen - 1; i >= 0; --i) {
			int keyValue = keyTables[pass][indices[i]];
			sortedIndices[count[keyValue] - 1] = indices[i];
			count[keyValue]--;
		}
		delete[] indices;
		indices = sortedIndices;
	}
	return indices;
}

uint32_t** constructTableACPU(const char* vectors, int nVectors, int numOfCharsPerVector, int* indices)
{
	int vecLen = numOfCharsPerVector * 8;
	uint32_t** A = (uint32_t**)malloc(nVectors * sizeof(uint32_t*));


	for (int i = 0; i < nVectors - 1; ++i) {
		A[i] = (uint32_t*)malloc(vecLen * sizeof(uint32_t));
		for (int j = 0; j < numOfCharsPerVector; ++j) {
			char byte1 = vectors[indices[i] * numOfCharsPerVector + j];
			char byte2 = vectors[(indices[i + 1]) * numOfCharsPerVector + j];
			char xored = byte1 ^ byte2;
			for (int bit = 0; bit < 8; ++bit) {
				A[i][j * 8 + bit] = (xored >> (7 - bit)) & 1;
			}
		}
	}
	A[nVectors - 1] = (uint32_t*)calloc(vecLen, sizeof(uint32_t));

	for (int i = 0; i < nVectors; ++i) {
		int curr = 0;
		for (int j = 0; j < vecLen ; ++j) {
			int tmp = A[i][j];
			A[i][j] = curr;
			if (tmp == 1) {
				curr = 1;
			}
		}
	}

	for (int j = 0; j < vecLen; ++j) {
		int curr = 0;
		for (int i = 0; i < nVectors; ++i) {
			int tmp = A[i][j];
			A[i][j] = curr;
			curr += tmp;
		}
	}
	return A;
}

int* getNewPositions(int* indices, int nVectors, int numOfCharsPerVector)
{
	int* newPositions = new int[nVectors];
	for (int i = 0; i < nVectors; ++i) {
		newPositions[indices[i]] = i;
	}
	return newPositions;
}

int naiveHammingDistanceCPU(const char* vectors, int nVectors, int numOfCharsPerVector)
{
	int pairs = 0;
	for (int i = 0; i < nVectors; ++i) {
		for (int j = i + 1; j < nVectors; ++j) {
			int hammingDistance = 0;
			for (int k = 0; k < numOfCharsPerVector; ++k) {
				char byte1 = vectors[i * numOfCharsPerVector + k];
				char byte2 = vectors[j * numOfCharsPerVector + k];
				char xored = byte1 ^ byte2;
				for (int bit = 0; bit < 8; ++bit) {
					if (xored & (1 << bit)) {
						hammingDistance++;
					}
				}
			}
			if (hammingDistance == 1) {
				pairs++;
			}
		}
	}
	return pairs;
}