#include <stdio.h>
#include <string>
#include <iostream>
#include <fstream>
#include "CPUFunctions.h"
#include "GPUFunctions.cuh"
#include "GeneralFunctions.h"
#include <chrono>

int main(int argc, char* argv[])
{
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    char* path = argv[1];
    bool opt_cpu = false;
    bool opt_verbose = false;
	bool opt_log = false;
	std::string logPath = "log.txt";
    std::ofstream logFile;

    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];

        if (arg == "-c") {
            opt_cpu = true;
        }
        else if (arg == "-v") {
            opt_verbose = true;
        }
        else if (arg == "-cv" || arg == "-vc") {
            opt_cpu = true;
            opt_verbose = true;
        }
        else if (arg == "-l")
        {
			opt_log = true;
			if (i + 1 < argc) {
				logPath = argv[++i];
			}
        }
        else {
            std::cerr << "Nieznana opcja: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }
    if (opt_log)
    {
		logFile.open(logPath);
        if (!logFile) {
            std::cerr << "Nie mozna otworzyc pliku logu: " << logPath << "\n";
            return 1;
        }
        std::cout.rdbuf(logFile.rdbuf());
        freopen(logPath.c_str(), "w", stdout);
        std::ios::sync_with_stdio(true);
        std::cout.setf(std::ios::unitbuf);
    }
   

    std::cout << "Sciezka do pliku: " << path << std::endl;
    if (opt_cpu)
        std::cout << "Opcja CPU wlaczona." << std::endl;
    if (opt_verbose)
        std::cout << "Opcja verbose wlaczona." << std::endl;
	if (opt_log)
		std::cout << "Logowanie do pliku: " << logPath << std::endl;

    int nVectors = 0;
    int vecLen = 0;

    auto begin = std::chrono::steady_clock::now();
    std::string buffer = readFile(path, &nVectors, &vecLen);

    char* vectors = parseVectors(buffer, nVectors, vecLen);
    auto end = std::chrono::steady_clock::now();
    std::cout << "czas wczytywania danych: " << std::chrono::duration_cast<std::chrono::milliseconds>(end - begin).count() << " ms" << std::endl;

    int numOfCharsPerVector = vecLen / 8 + 1;

    if (opt_cpu)
    {
        std::cout << "\n=================== CPU ==================" << std::endl;
        begin = std::chrono::steady_clock::now();
        uint64_t CPUResult = findNeighboursCPU(vectors, nVectors, numOfCharsPerVector, opt_verbose);
        end = std::chrono::steady_clock::now();
        std::cout << "liczba par CPU: " << CPUResult << std::endl;
        std::cout << "------------------------------------------" << std::endl;
        std::cout << "czas: " << std::chrono::duration_cast<std::chrono::milliseconds>(end - begin).count() << " ms" << std::endl;
        std::cout << "==========================================" << std::endl;
    }

    std::cout << "\n=================== GPU ==================" << std::endl;
    std::cout << std::flush;
    cudaError_t cudaStatus = findNeighboursGPU(vectors, nVectors, numOfCharsPerVector, opt_verbose);
    if (cudaStatus != cudaSuccess) {
        std::cerr << "addWithCuda failed!" << std::endl;
        return 1;
    }
    std::cout << "==========================================" << std::endl;

    cudaStatus = cudaDeviceReset();
    if (cudaStatus != cudaSuccess) {
        std::cerr << "cudaDeviceReset failed!" << std::endl;
        return 1;
    }

    return 0;
}
