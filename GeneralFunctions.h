#pragma once
#include <string>

void print_usage(const char* progname);

char* charToBits(char byte);

std::string readFile(const char* path, int* nVectors, int* vecLen);

char* parseVectors(std::string buffer, int nVectors, int vecLen);