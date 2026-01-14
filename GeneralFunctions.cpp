#include <iostream>
#include <cuda_runtime.h>
#include <string>

#include "GeneralFunctions.h"

void print_usage(const char* progname) {
    std::cout << "U¿ycie:\n    " << progname << " input_file [-c] [-v] [-l log_file_path]\n  -c  obliczenia na CPU i GPU (domyœlnie tylko GPU)\n  -v  verbose – wypisuje wszystkie pary, nie tylko liczbe\n  -l  log – przekierowuje wyniki do pliku log_file_path (nie dzia³a z -v)\n";
}

char* charToBits(char byte)
{
    char* bits = new char[9];
    for (int i = 0; i < 8; ++i) {
        bits[7 - i] = (byte & (1 << i)) ? '1' : '0';
    }
    bits[8] = '\0';
    return bits;
}

std::string readFile(const char* path, int* nVectors, int* vecLen)
{
    FILE* file = fopen(path, "rb");
    if (!file) {
        perror("Nie mozna otworzyc pliku");
        exit(1);
    }

    fseek(file, 0, SEEK_END);
    long fileSize = ftell(file);
    rewind(file);

    std::string buffer;
    buffer.resize(fileSize);

    size_t bytesRead = fread(&buffer[0], 1, fileSize, file);
    if (bytesRead != fileSize) {
        perror("Blsd odczytu pliku");
    }

    fclose(file);

    std::cout << "Wczytano " << bytesRead << " bajtow." << std::endl;

    size_t posNewline = buffer.find('\n');
    if (posNewline == std::string::npos) {
        perror("Brak znaku nowej linii w pliku\n");
        exit(1);
    }

    std::string header = buffer.substr(0, posNewline);
    if (!header.empty() && header.back() == '\r')
        header.pop_back();

    size_t commaPos = header.find(',');
    if (commaPos == std::string::npos) {
        perror("Nie znaleziono przecinka w naglowku\n");
        exit(1);
    }

    *nVectors = std::stoi(header.substr(0, commaPos));
    *vecLen = std::stoi(header.substr(commaPos + 1));

    std::cout << "Liczba wektorow: " << *nVectors << ", dlugosc: " << *vecLen << std::endl;

    return buffer;
}

char* parseVectors(std::string buffer, int nVectors, int vecLen)
{
    int numOfCharsPerVector = vecLen / 8 + 1;

    char* vectors = new char[nVectors * numOfCharsPerVector];

    size_t offset = buffer.find("\r\n") + 2;
    for (int i = 0; i < nVectors; i++)
    {
        size_t endOfLine = buffer.find("\r\n", offset);
        for (int j = 0; j < vecLen; j += 8)
        {
            size_t indexInFile = offset + j;
            if (indexInFile >= buffer.size()) {
                perror("Indeks poza zakresem podczas przetwarzania wektorow\n");
                free(vectors);
                exit(1);
            }
            char resultByte = 0;
            for (int bit = 0; bit < 8; ++bit)
            {
                size_t charIndex = indexInFile + bit;
                if (charIndex < buffer.size() && charIndex < endOfLine && buffer[charIndex] == '1')
                {
                    resultByte |= (1 << (7 - bit));
                }
            }
            vectors[i * numOfCharsPerVector + j / 8] = resultByte;
        }
        offset = endOfLine + 2;
    }
    return vectors;
}