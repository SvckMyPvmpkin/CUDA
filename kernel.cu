#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <stdio.h>
#include <iostream>
#include <vector>
#include <chrono>
#include <thread>
#include <iomanip>

// --- CUDA Ядро ---
__global__ void addKernel(int* c, const int* a, const int* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

// --- Последовательное сложение на CPU ---
void addCPU_Sequential(int* c, const int* a, const int* b, int n) {
    for (int i = 0; i < n; i++) {
        c[i] = a[i] + b[i];
    }
}

// --- Многопоточное сложение на CPU (Аналог POSIX) ---
void threadFunc(int* c, const int* a, const int* b, int start, int end) {
    for (int i = start; i < end; i++) {
        c[i] = a[i] + b[i];
    }
}

void addCPU_Parallel(int* c, const int* a, const int* b, int n, int numThreads) {
    std::vector<std::thread> threads;
    int chunkSize = n / numThreads;
    for (int i = 0; i < numThreads; i++) {
        int start = i * chunkSize;
        int end = (i == numThreads - 1) ? n : (i + 1) * chunkSize;
        threads.push_back(std::thread(threadFunc, c, a, b, start, end));
    }
    for (auto& t : threads) t.join();
}

// --- Функция запуска на GPU ---
double runCUDA(int* c, const int* a, const int* b, int n) {
    int* d_a, * d_b, * d_c;
    size_t size = n * sizeof(int);

    auto start = std::chrono::high_resolution_clock::now();

    cudaMalloc(&d_a, size);
    cudaMalloc(&d_b, size);
    cudaMalloc(&d_c, size);

    cudaMemcpy(d_a, a, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b, size, cudaMemcpyHostToDevice);

    // Вычисляем сетку: 1 нить на 1 элемент (Задание 3)
    int threadsPerBlock = 256;
    int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;

    addKernel << <blocksPerGrid, threadsPerBlock >> > (d_c, d_a, d_b, n);
    cudaDeviceSynchronize();

    cudaMemcpy(c, d_c, size, cudaMemcpyDeviceToHost);

    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);

    auto end = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(end - start).count();
}

int main() {
    // Набор размеров векторов для тестов
    std::vector<int> sizes = { 1000, 10000, 100000, 1000000, 10000000 };

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Size\t\tCPU Seq (ms)\tCPU Parallel (ms)\tGPU (ms)\n";
    std::cout << "--------------------------------------------------------------------------\n";

    for (int n : sizes) {
        int* a = new int[n];
        int* b = new int[n];
        int* c = new int[n];

        for (int i = 0; i < n; i++) { a[i] = i; b[i] = i * 2; }

        // 1. CPU Последовательно
        auto start = std::chrono::high_resolution_clock::now();
        addCPU_Sequential(c, a, b, n);
        auto end = std::chrono::high_resolution_clock::now();
        double timeSeq = std::chrono::duration<double, std::milli>(end - start).count();

        // 2. CPU Потоки (возьмем 8 потоков для примера)
        start = std::chrono::high_resolution_clock::now();
        addCPU_Parallel(c, a, b, n, 8);
        end = std::chrono::high_resolution_clock::now();
        double timePar = std::chrono::duration<double, std::milli>(end - start).count();

        // 3. GPU
        double timeGPU = runCUDA(c, a, b, n);

        std::cout << n << "\t\t" << timeSeq << "\t\t" << timePar << "\t\t" << timeGPU << "\n";

        delete[] a; delete[] b; delete[] c;
    }

    // Тест для Задания 2: Поиск оптимального кол-ва потоков
    std::cout << "\nTask 2: Testing threads count for size 10,000,000\n";
    int testSize = 10000000;
    int* ta = new int[testSize], * tb = new int[testSize], * tc = new int[testSize];
    for (int threads : {1, 2, 4, 8, 16, 32}) {
        auto start = std::chrono::high_resolution_clock::now();
        addCPU_Parallel(tc, ta, tb, testSize, threads);
        auto end = std::chrono::high_resolution_clock::now();
        std::cout << "Threads: " << threads << " Time: " << std::chrono::duration<double, std::milli>(end - start).count() << " ms\n";
    }

    return 0;
}