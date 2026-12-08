// Extreme Numerical Integration - CUDA C++ (timings in ms)
// Same mathematical integrand, interval, midpoint method, and Kahan summation
// as hard_integration_sequential.cpp.
// CUDA uses small chunks to avoid Windows GPU watchdog timeouts (TDR).
// Build for RTX 5060: nvcc -O2 -std=c++17 -gencode=arch=compute_120,code=sm_120 hard_integration_cuda_ms.cu -o CudaHard.exe
// Run: CudaHard.exe                     (100M .. 500M, 256 threads/block)
//      CudaHard.exe --quick             (100K, 1M, 10M)
//      CudaHard.exe --threads=128       (alternative block size)
//      CudaHard.exe --threads=512 --quick
//      CudaHard.exe --reverse         (500M down to 100M)

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

constexpr double LOWER = 0.0;
constexpr double UPPER = 2.0;
constexpr int REPETITIONS = 5;
constexpr double ACCURACY_TOLERANCE = 1e-6;
constexpr long long MAX_RECTS_PER_LAUNCH = 2'000'000LL;
constexpr int BLOCKS_PER_SM = 16;

#define CUDA_CHECK(call) do {                                            \
    cudaError_t err = (call);                                             \
    if (err != cudaSuccess) {                                             \
        std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__       \
                  << ": " << cudaGetErrorString(err) << '\n';             \
        std::exit(EXIT_FAILURE);                                        \
    }                                                                   \
} while (0)

// Mathematical expression matches the Sequential version exactly.
__device__ inline double hardIntegrand(double x) {
    const double q = 1.0 + x;
    const double logTerm = log1p(x * x);
    const double phase = 60.0 * x * x + 12.0 * sin(5.0 * x);
    const double phaseDerivative = 120.0 * x + 60.0 * cos(5.0 * x);
    const double amplitude = exp(-x) * sqrt(q);

    const double oscillating = amplitude * (
        ((0.5 / q - 1.0) * logTerm + 2.0 * x / (1.0 + x * x)) * sin(phase)
        + logTerm * phaseDerivative * cos(phase)
    );

    const double d = x - 1.25;
    const double gaussian = exp(-250.0 * d * d);
    const double a = atan(5.0 * x);
    const double narrowPeak = gaussian * (
        (5.0 / (1.0 + 25.0 * x * x) - 500.0 * d * a) * cos(30.0 * x)
        - 30.0 * a * sin(30.0 * x)
    );

    const double smooth = 0.4 * sqrt(q) * (1.0 + 1.5 * log1p(x));
    return oscillating + narrowPeak + smooth;
}

// Exact analytical reference computed on CPU, outside the timed region.
double antiderivative(double x) {
    const double q = 1.0 + x;
    const double d = x - 1.25;
    return std::exp(-x) * std::sqrt(q) * std::log1p(x * x)
            * std::sin(60.0 * x * x + 12.0 * std::sin(5.0 * x))
        + std::exp(-250.0 * d * d) * std::atan(5.0 * x) * std::cos(30.0 * x)
        + 0.4 * q * std::sqrt(q) * std::log1p(x);
}

struct KahanSum {
    double sum = 0.0;
    double correction = 0.0;

    void add(double value) {
        const double y = value - correction;
        const double t = sum + y;
        correction = (t - sum) - y;
        sum = t;
    }
};

// Each GPU thread integrates several midpoints in a grid-stride loop.
// Each block outputs one sum. Final reduction happens on the CPU.
__global__ void midpointKernel(long long firstIndex, long long count,
                               double dx, double* blockSums) {
    extern __shared__ double shared[];
    const unsigned tid = threadIdx.x;
    const long long threadIndex = static_cast<long long>(blockIdx.x) * blockDim.x + tid;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    double sum = 0.0;
    double correction = 0.0;

    for (long long local = threadIndex; local < count; local += stride) {
        const double x = LOWER +
            (static_cast<double>(firstIndex + local) + 0.5) * dx;
        const double value = hardIntegrand(x);
        const double y = value - correction;
        const double t = sum + y;
        correction = (t - sum) - y;
        sum = t;
    }

    shared[tid] = sum;
    __syncthreads();
    for (unsigned offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) shared[tid] += shared[tid + offset];
        __syncthreads();
    }
    if (tid == 0) blockSums[blockIdx.x] = shared[0];
}

struct RunResult {
    double area;
    double endToEndMilliseconds;
    double kernelMilliseconds;
};

// Times all chunks of one N; includes kernel launches/synchronization,
// device-to-host transfers, and CPU final reduction. Excludes allocation.
RunResult integrateCuda(long long n, int blocks, int threads,
                        double* deviceBlockSums, std::vector<double>& hostBlockSums,
                        cudaEvent_t kernelStart, cudaEvent_t kernelStop) {
    const double dx = (UPPER - LOWER) / static_cast<double>(n);
    KahanSum total;
    double kernelMilliseconds = 0.0;
    const auto start = std::chrono::steady_clock::now();

    for (long long first = 0; first < n; first += MAX_RECTS_PER_LAUNCH) {
        const long long count = std::min(MAX_RECTS_PER_LAUNCH, n - first);
        CUDA_CHECK(cudaEventRecord(kernelStart));
        midpointKernel<<<blocks, threads, threads * sizeof(double)>>>(
            first, count, dx, deviceBlockSums);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(kernelStop));
        CUDA_CHECK(cudaEventSynchronize(kernelStop));

        float elapsedMs = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&elapsedMs, kernelStart, kernelStop));
        kernelMilliseconds += static_cast<double>(elapsedMs);

        CUDA_CHECK(cudaMemcpy(hostBlockSums.data(), deviceBlockSums,
                              blocks * sizeof(double), cudaMemcpyDeviceToHost));
        for (int block = 0; block < blocks; ++block) {
            total.add(hostBlockSums[block]);
        }
    }

    const auto stop = std::chrono::steady_clock::now();
    const double endToEndMilliseconds =
        std::chrono::duration<double, std::milli>(stop - start).count();
    return {total.sum * dx, endToEndMilliseconds, kernelMilliseconds};
}

struct TimingStats {
    double mean;
    double median;
    double fastest;
};

TimingStats statsOf(const std::vector<double>& times) {
    std::vector<double> sorted = times;
    std::sort(sorted.begin(), sorted.end());
    return {std::accumulate(times.begin(), times.end(), 0.0) / times.size(),
            sorted[sorted.size() / 2], sorted.front()};
}

int main(int argc, char** argv) {
    bool quick = false;
    bool reverseOrder = false;
    int threads = 256;
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "--quick") quick = true;
        else if (arg == "--reverse") reverseOrder = true;
        else if (arg == "--threads=128") threads = 128;
        else if (arg == "--threads=256") threads = 256;
        else if (arg == "--threads=512") threads = 512;
        else {
            std::cerr << "Unknown argument: " << arg
                      << "\nAllowed: --quick --reverse --threads=128|256|512\n";
            return EXIT_FAILURE;
        }
    }

    std::vector<long long> datasets = quick
        ? std::vector<long long>{100'000LL, 1'000'000LL, 10'000'000LL}
        : std::vector<long long>{100'000'000LL, 200'000'000LL, 300'000'000LL,
                                 400'000'000LL, 500'000'000LL};
    if (reverseOrder) std::reverse(datasets.begin(), datasets.end());
    const double exact = antiderivative(UPPER) - antiderivative(LOWER);

    // CUDA context initialization and allocations are excluded from timing.
    CUDA_CHECK(cudaSetDevice(0));
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, 0));
    const int blocks = properties.multiProcessorCount * BLOCKS_PER_SM;
    double* deviceBlockSums = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&deviceBlockSums),
                          blocks * sizeof(double)));
    std::vector<double> hostBlockSums(blocks);
    cudaEvent_t kernelStart, kernelStop;
    CUDA_CHECK(cudaEventCreate(&kernelStart));
    CUDA_CHECK(cudaEventCreate(&kernelStop));

    std::cout << "=============================================\n"
              << " EXTREME NUMERICAL INTEGRATION - CUDA\n"
              << "=============================================\n"
              << "GPU             : " << properties.name << "\n"
              << "Method          : Midpoint Riemann Sum\n"
              << "Precision       : double (FP64)\n"
              << "Summation       : Thread-local Kahan + block reduction\n"
              << "SM count        : " << properties.multiProcessorCount << "\n"
              << "CUDA blocks     : " << blocks << "\n"
              << "Threads/block   : " << threads << "\n"
              << "Logical threads : " << blocks * threads << "\n"
              << "Rectangles/chunk: " << MAX_RECTS_PER_LAUNCH << "\n"
              << "Repetitions     : " << REPETITIONS << "\n"
              << "Main time       : End-to-end in ms (kernel + copy + CPU reduction)\n"
              << "Excluded        : initial CUDA setup and memory allocation\n"
              << "Mode            : " << (quick ? "QUICK" : "FULL") << "\n"
              << "Dataset order   : " << (reverseOrder ? "Descending" : "Ascending") << "\n";

    // Warm-up before benchmarks; excluded from reported times.
    (void)integrateCuda(100'000LL, blocks, threads, deviceBlockSums,
                        hostBlockSums, kernelStart, kernelStop);

    bool allAccurate = true;
    for (long long n : datasets) {
        std::vector<double> endTimes, kernelTimes;
        endTimes.reserve(REPETITIONS);
        kernelTimes.reserve(REPETITIONS);
        double lastArea = 0.0, maxAbsError = 0.0;

        std::cout << "\n---------------------------------------------\n"
                  << "Testing N = " << n << "\n";
        for (int run = 1; run <= REPETITIONS; ++run) {
            const RunResult r = integrateCuda(n, blocks, threads, deviceBlockSums,
                                              hostBlockSums, kernelStart, kernelStop);
            endTimes.push_back(r.endToEndMilliseconds);
            kernelTimes.push_back(r.kernelMilliseconds);
            lastArea = r.area;
            const double absError = std::abs(r.area - exact);
            if (std::isfinite(absError)) {
                maxAbsError = std::max(maxAbsError, absError);
            } else {
                maxAbsError = std::numeric_limits<double>::infinity();
            }
            std::cout << "  Run " << run << ": " << std::fixed << std::setprecision(6)
                      << r.endToEndMilliseconds << " ms"
                      << "  (Kernel total: " << r.kernelMilliseconds << " ms)\n";
        }

        const TimingStats endStats = statsOf(endTimes);
        const TimingStats kernelStats = statsOf(kernelTimes);
        const bool accurate = maxAbsError <= ACCURACY_TOLERANCE;
        allAccurate = allAccurate && accurate;
        std::cout << std::scientific << std::setprecision(12)
                  << "  Estimated Area      : " << lastArea << "\n"
                  << "  Exact Area          : " << exact << "\n"
                  << "  Maximum Error       : " << maxAbsError << "\n"
                  << std::fixed << std::setprecision(6)
                  << "  Average Time        : " << endStats.mean << " ms\n"
                  << "  Median Time         : " << endStats.median << " ms\n"
                  << "  Fastest Time        : " << endStats.fastest << " ms\n"
                  << "  Median Kernel Time  : " << kernelStats.median << " ms\n"
                  << "  Accuracy Check      : "
                  << (accurate ? "PASS" : "FAIL") << "\n";
    }

    CUDA_CHECK(cudaEventDestroy(kernelStart));
    CUDA_CHECK(cudaEventDestroy(kernelStop));
    CUDA_CHECK(cudaFree(deviceBlockSums));
    std::cout << "\nBENCHMARK COMPLETED\n";
    return allAccurate ? EXIT_SUCCESS : EXIT_FAILURE;
}
