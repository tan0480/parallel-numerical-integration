// AI-assisted benchmark reference for comparison and study.
// Build from the Visual Studio x64 Native Tools Command Prompt:
//   set "INCLUDE=%MSMPI_INC%;%INCLUDE%"
//   set "LIB=%MSMPI_LIB64%;%LIB%"
//   cl /nologo /W4 /O2 /EHsc /std:c++17 mpi_integration_reference.cpp /Fe:MpiIntegrationReference.exe /link msmpi.lib
// Check the local toolchain: mpiexec -n 3 MpiIntegrationReference.exe --check-setup
// Run the reference: mpiexec -n 3 MpiIntegrationReference.exe 100000

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

constexpr double LOWER = 0.0;
constexpr double UPPER = 2.0;
constexpr int REPETITIONS = 5;
constexpr double ACCURACY_TOLERANCE = 1e-6;

// IMPORTANT: Keep this mathematical expression identical to the CUDA version.
inline double hardIntegrand(double x) {
    const double q = 1.0 + x;
    const double logTerm = std::log1p(x * x);
    const double phase = 60.0 * x * x + 12.0 * std::sin(5.0 * x);
    const double phaseDerivative = 120.0 * x + 60.0 * std::cos(5.0 * x);
    const double amplitude = std::exp(-x) * std::sqrt(q);

    const double oscillating = amplitude * (
        ((0.5 / q - 1.0) * logTerm + 2.0 * x / (1.0 + x * x))
            * std::sin(phase)
        + logTerm * phaseDerivative * std::cos(phase)
    );

    const double d = x - 1.25;
    const double gaussian = std::exp(-250.0 * d * d);
    const double a = std::atan(5.0 * x);
    const double narrowPeak = gaussian * (
        (5.0 / (1.0 + 25.0 * x * x) - 500.0 * d * a) * std::cos(30.0 * x)
        - 30.0 * a * std::sin(30.0 * x)
    );

    const double smooth = 0.4 * std::sqrt(q) * (1.0 + 1.5 * std::log1p(x));
    return oscillating + narrowPeak + smooth;
}

// The exact answer is calculated OUTSIDE the timed region.
inline double antiderivative(double x) {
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

struct TimingStats {
    double mean;
    double median;
    double fastest;
};

TimingStats statsOf(const std::vector<double>& times) {
    std::vector<double> sorted = times;
    std::sort(sorted.begin(), sorted.end());
    return {
        std::accumulate(times.begin(), times.end(), 0.0) / times.size(),
        sorted[sorted.size() / 2],
        sorted.front()
    };
}

struct IndexRange {
    long long begin;
    long long end;
};

// The first "remainder" ranks each get one extra rectangle.
// The range includes begin and excludes end.
IndexRange splitMidpointIndices(long long n, int rank, int processCount) {
    const long long base = n / processCount;
    const long long remainder = n % processCount;
    const long long earlierExtras = std::min(static_cast<long long>(rank), remainder);
    const long long begin = rank * base + earlierExtras;
    const long long count = base + (rank < remainder ? 1 : 0);
    return {begin, begin + count};
}

// All ranks call this function together. Rank 0 returns the final integral.
// The other ranks may return 0.0 after participating in the reduction.
double integrateMpi(long long n, int rank, int processCount) {
    const IndexRange local = splitMidpointIndices(n, rank, processCount);
    const double dx = (UPPER - LOWER) / static_cast<double>(n);

    KahanSum localSum;
    for (long long i = local.begin; i < local.end; ++i) {
        const double x = LOWER + (static_cast<double>(i) + 0.5) * dx;
        localSum.add(hardIntegrand(x));
    }

    double totalSum = 0.0;
    MPI_Reduce(&localSum.sum, &totalSum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    return rank == 0 ? totalSum * dx : 0.0;
}

long long parseRectangleCount(const std::string& argument) {
    std::size_t parsed = 0;
    const long long rectangles = std::stoll(argument, &parsed);
    if (parsed != argument.size() || rectangles <= 0) {
        throw std::invalid_argument("expected a positive integer");
    }
    return rectangles;
}

int runBenchmark(long long n, int rank, int processCount) {
    const double exact = antiderivative(UPPER) - antiderivative(LOWER);
    const double warmup = integrateMpi(10'000, rank, processCount);
    int ready = rank == 0 && std::isfinite(warmup);
    MPI_Bcast(&ready, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!ready) {
        if (rank == 0) {
            std::cerr << "Complete integrateMpi before running the benchmark.\n";
        }
        return 2;
    }

    std::vector<double> times;
    times.reserve(REPETITIONS);
    double lastArea = 0.0;
    double maxAbsError = 0.0;

    if (rank == 0) {
        std::cout << "Rectangles = " << n << ", processes = " << processCount << '\n';
    }
    for (int run = 1; run <= REPETITIONS; ++run) {
        MPI_Barrier(MPI_COMM_WORLD);
        const double start = MPI_Wtime();
        const double area = integrateMpi(n, rank, processCount);
        const double elapsedMs = (MPI_Wtime() - start) * 1'000.0;
        double maxElapsedMs = 0.0;
        MPI_Reduce(&elapsedMs, &maxElapsedMs, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            lastArea = area;
            const double error = std::isfinite(area) ? std::abs(area - exact)
                                                     : std::numeric_limits<double>::infinity();
            maxAbsError = std::max(maxAbsError, error);
            times.push_back(maxElapsedMs);
            std::cout << "  Run " << run << ": " << std::fixed << std::setprecision(6)
                      << maxElapsedMs << " ms\n";
        }
    }

    int passed = 0;
    if (rank == 0) {
        const TimingStats timing = statsOf(times);
        passed = maxAbsError <= ACCURACY_TOLERANCE;
        std::cout << std::scientific << std::setprecision(12)
                  << "  Estimated Area : " << lastArea << '\n'
                  << "  Exact Area     : " << exact << '\n'
                  << "  Maximum Error  : " << maxAbsError << '\n'
                  << std::fixed << std::setprecision(6)
                  << "  Average Time   : " << timing.mean << " ms\n"
                  << "  Median Time    : " << timing.median << " ms\n"
                  << "  Fastest Time   : " << timing.fastest << " ms\n"
                  << "  Accuracy Check : " << (passed ? "PASS" : "FAIL") << '\n';
    }
    MPI_Bcast(&passed, 1, MPI_INT, 0, MPI_COMM_WORLD);
    return passed ? 0 : 1;
}

int main(int argc, char** argv) {
    const bool checkSetup = argc == 2 && std::string(argv[1]) == "--check-setup";
    long long n = 100'000;
    try {
        if (argc == 2 && !checkSetup) {
            n = parseRectangleCount(argv[1]);
        } else if (argc > 2) {
            throw std::invalid_argument("expected one argument at most");
        }
    } catch (const std::exception&) {
        std::cerr << "Usage: MpiIntegrationReference.exe [positive rectangle count | --check-setup]\n";
        return 2;
    }

    MPI_Init(&argc, &argv);
    int rank = 0;
    int processCount = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processCount);

    int result = 0;
    if (checkSetup) {
        const int worker = 1;
        int workersReached = 0;
        MPI_Allreduce(&worker, &workersReached, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        result = workersReached == processCount ? 0 : 1;
        if (rank == 0) {
            std::cout << "MPI setup " << (result == 0 ? "PASS" : "FAIL")
                      << " (" << workersReached << '/' << processCount << " ranks reached)\n"
                      << "Analytical reference: " << std::setprecision(14)
                      << antiderivative(UPPER) - antiderivative(LOWER) << '\n';
        }
    } else {
        result = runBenchmark(n, rank, processCount);
    }

    MPI_Finalize();
    return result;
}
