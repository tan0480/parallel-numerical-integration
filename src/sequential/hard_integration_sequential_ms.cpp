// Extreme Numerical Integration - Sequential C++ baseline (timings in ms)
// f(x) = F'(x), integral on [0,2] = F(2)-F(0).
// Build (MSVC): cl /O2 /EHsc /std:c++17 hard_integration_sequential_ms.cpp /Fe:SequentialHard.exe
// Build (g++): g++ -O2 -std=c++17 hard_integration_sequential_ms.cpp -o SequentialHard.exe
// Run: SequentialHard.exe           (100M, 200M, 300M, 400M, 500M)
//      SequentialHard.exe --quick   (100K, 1M, 10M)
//      SequentialHard.exe --reverse (500M, 400M, 300M, 200M, 100M)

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

double integrateSequential(long long n) {
    const double dx = (UPPER - LOWER) / static_cast<double>(n);
    KahanSum accumulator;
    for (long long i = 0; i < n; ++i) {
        const double x = LOWER + (static_cast<double>(i) + 0.5) * dx;
        accumulator.add(hardIntegrand(x));
    }
    return accumulator.sum * dx;
}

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

int main(int argc, char** argv) {
    bool quick = false;
    bool reverseOrder = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--quick") quick = true;
        else if (std::string(argv[i]) == "--reverse") reverseOrder = true;
        else {
            std::cerr << "Unknown argument: " << argv[i] << "\nUse --quick, --reverse or no arguments.\n";
            return EXIT_FAILURE;
        }
    }

    std::vector<long long> datasets = quick
        ? std::vector<long long>{100'000LL, 1'000'000LL, 10'000'000LL}
        : std::vector<long long>{100'000'000LL, 200'000'000LL, 300'000'000LL,
                                 400'000'000LL, 500'000'000LL};
    if (reverseOrder) std::reverse(datasets.begin(), datasets.end());
    const double exact = antiderivative(UPPER) - antiderivative(LOWER);

    std::cout << "=============================================\n"
              << " EXTREME NUMERICAL INTEGRATION - SEQUENTIAL\n"
              << "=============================================\n"
              << "Method          : Midpoint Riemann Sum\n"
              << "Precision       : double (FP64)\n"
              << "Summation       : Kahan compensated summation\n"
              << "Repetitions     : " << REPETITIONS << "\n"
              << "Time metric     : Median calculation time (ms)\n"
              << "Mode            : " << (quick ? "QUICK" : "FULL") << "\n"
              << "Dataset order   : " << (reverseOrder ? "Descending" : "Ascending") << "\n";

    // Initialization / warm-up is excluded from benchmark timing.
    volatile double warmup = integrateSequential(10'000LL);
    (void)warmup;

    bool allAccurate = true;
    for (long long n : datasets) {
        std::vector<double> times;
        times.reserve(REPETITIONS);
        double lastArea = 0.0;
        double maxAbsError = 0.0;

        std::cout << "\n---------------------------------------------\n"
                  << "Testing N = " << n << "\n";
        for (int run = 1; run <= REPETITIONS; ++run) {
            const auto start = std::chrono::steady_clock::now();
            const double area = integrateSequential(n);
            const auto stop = std::chrono::steady_clock::now();
            const double milliseconds =
                std::chrono::duration<double, std::milli>(stop - start).count();

            lastArea = area;
            const double absError = std::abs(area - exact);
            if (std::isfinite(absError)) {
                maxAbsError = std::max(maxAbsError, absError);
            } else {
                maxAbsError = std::numeric_limits<double>::infinity();
            }
            times.push_back(milliseconds);
            std::cout << "  Run " << run << ": " << std::fixed << std::setprecision(6)
                      << milliseconds << " ms\n";
        }

        const TimingStats t = statsOf(times);
        const bool accurate = maxAbsError <= ACCURACY_TOLERANCE;
        allAccurate = allAccurate && accurate;
        std::cout << std::scientific << std::setprecision(12)
                  << "  Estimated Area : " << lastArea << "\n"
                  << "  Exact Area     : " << exact << "\n"
                  << "  Maximum Error  : " << maxAbsError << "\n"
                  << std::fixed << std::setprecision(6)
                  << "  Average Time   : " << t.mean << " ms\n"
                  << "  Median Time    : " << t.median << " ms\n"
                  << "  Fastest Time   : " << t.fastest << " ms\n"
                  << "  Accuracy Check : "
                  << (accurate ? "PASS" : "FAIL") << "\n";
    }
    std::cout << "\nBENCHMARK COMPLETED\n";
    return allAccurate ? EXIT_SUCCESS : EXIT_FAILURE;
}
