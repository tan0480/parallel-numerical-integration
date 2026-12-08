
#include <iostream>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <vector>
#include <fstream>
#include <sstream>
#include <string>
#include <stdexcept>
#include <omp.h>

using namespace std;

// Experimental Configuration
const double A = 0.0;
const double B = 2.0;
const double TOL = 1e-6;
const int REPS = 5;

// Analytical Antiderivative F(x)
double F(double x) {
    const double u = 1.0 + x;

    return exp(-x) * sqrt(u) * log1p(x * x)
        * sin(60 * x * x + 12 * sin(5 * x))
        + exp(-250 * (x - 1.25) * (x - 1.25))
        * atan(5 * x) * cos(30 * x)
        + 0.4 * u * sqrt(u) * log(u);
}

// Complex Mathematical Function: f(x) = F'(x)
double hardIntegrand(double x) {
    const double u = 1.0 + x;
    const double root = sqrt(u);
    const double L = log1p(x * x);

    const double theta =
        60 * x * x + 12 * sin(5 * x);

    const double dtheta =
        120 * x + 60 * cos(5 * x);

    const double term1 = exp(-x) * (
        ((0.5 / root - root) * L
            + root * 2 * x / (1 + x * x)) * sin(theta)
        + root * L * cos(theta) * dtheta
        );

    const double d = x - 1.25;
    const double at = atan(5 * x);

    const double term2 = exp(-250 * d * d) * (
        (-500 * d * at + 5 / (1 + 25 * x * x))
        * cos(30 * x)
        - 30 * at * sin(30 * x)
        );

    const double term3 =
        0.4 * root * (1.5 * log(u) + 1.0);

    return term1 + term2 + term3;
}

// Kahan Summation
// Reduces floating-point rounding errors
struct Kahan {
    double sum = 0.0;
    double correction = 0.0;

    void add(double value) {
        double y = value - correction;
        double t = sum + y;

        correction = (t - sum) - y;
        sum = t;
    }
};

// Sequential Implementation
double sequentialIntegration(long long n) {

    const double dx = (B - A) / n;

    Kahan acc;

    for (long long i = 0; i < n; ++i) {

        double midpoint = A + (i + 0.5) * dx;

        acc.add(hardIntegrand(midpoint));
    }

    return acc.sum * dx;
}

// OpenMP Parallel Implementation
double parallelIntegration(
    long long n,
    int requested,
    int& actual,
    bool spmd
) {
    const double dx = (B - A) / n;

    double total = 0.0;

#pragma omp parallel num_threads(requested) reduction(+:total)
    {
        // Thread-local Kahan accumulator
        Kahan local;

        // Record actual number of threads
#pragma omp single nowait
        {
            actual = omp_get_num_threads();
        }

        // Model 1: Loop Parallelism
        if (!spmd) {

#pragma omp for schedule(static) nowait
            for (long long i = 0; i < n; ++i) {

                double midpoint =
                    A + (i + 0.5) * dx;

                local.add(hardIntegrand(midpoint));
            }
        }

        // Model 2: SPMD
        else {

            const int id = omp_get_thread_num();
            const int p = omp_get_num_threads();

            const long long q = n / p;
            const long long r = n % p;

            const long long begin =
                id * q + min(static_cast<long long>(id), r);

            const long long end =
                begin + q + (id < r ? 1 : 0);

            for (long long i = begin; i < end; ++i) {

                double midpoint =
                    A + (i + 0.5) * dx;

                local.add(hardIntegrand(midpoint));
            }
        }

        // Reduction of thread-local partial sums
        total += local.sum;
    }

    return total * dx;
}

// Calculate Median Execution Time
double median(vector<double> v) {

    sort(v.begin(), v.end());

    return v[v.size() / 2];
}

// Main Program
int main(int argc, char** argv) {

    try {

        bool quick = false;
        bool spmd = false;

        vector<int> threads;

        // Command-line Arguments
        for (int i = 1; i < argc; ++i) {

            string arg = argv[i];

            if (arg == "--quick") {
                quick = true;
            }

            else if (arg == "--spmd") {
                spmd = true;
            }

            else if (arg.rfind("--threads=", 0) == 0) {

                string list = arg.substr(10);
                string token;

                if (list.empty() || list.back() == ',') {
                    throw runtime_error("Empty thread list");
                }

                stringstream ss(list);

                while (getline(ss, token, ',')) {

                    size_t used = 0;
                    int p = stoi(token, &used);

                    if (used != token.size()
                        || p < 1
                        || p > omp_get_num_procs()) {

                        throw runtime_error(
                            "Invalid thread count"
                        );
                    }

                    threads.push_back(p);
                }
            }

            else {
                throw runtime_error(
                    "Use --quick, --spmd or --threads=1,2,4,8"
                );
            }
        }

        // Disable dynamic thread adjustment
        omp_set_dynamic(0);

        // Default Thread Configurations
        if (threads.empty()) {

            for (int p : {1, 2, 4, 8}) {

                if (p <= omp_get_max_threads()) {
                    threads.push_back(p);
                }
            }

            if (threads.empty()) {
                threads.push_back(1);
            }
        }

        sort(threads.begin(), threads.end());

        threads.erase(
            unique(threads.begin(), threads.end()),
            threads.end()
        );

        // Dataset Sizes
        vector<long long> sizes =
            quick
            ? vector<long long>{100000, 100003}
        : vector<long long>{
            100000000,
            200000000,
            300000000,
            400000000,
            500000000
        };

        // Analytical Reference Value
        const double ref = F(B) - F(A);

        const string mode =
            spmd ? "spmd" : "loop";

        const string stem =
            "openmp_" + mode + (quick ? "_quick" : "");

        // Create CSV Output Files
        ofstream raw(stem + "_raw.csv");
        ofstream summary(stem + "_summary.csv");

        if (!raw || !summary) {
            throw runtime_error("Cannot open CSV output files");
        }

        raw << "N,method,requested_threads,actual_threads,"
            << "run,time_ms,result,absolute_error,pass\n";

        summary << "N,method,requested_threads,actual_threads,"
            << "median_ms,max_absolute_error,all_pass,"
            << "speedup,efficiency_percent\n";

        raw << setprecision(17);
        summary << setprecision(17);

        // Display Experimental Configuration
        cout << "========================================\n";
        cout << "     NUMERICAL INTEGRATION BENCHMARK\n";
        cout << "========================================\n";

        cout << "Method: Midpoint Riemann Sum\n";

        cout << "Parallel Model: "
            << (spmd ? "SPMD" : "Loop Parallelism")
            << endl;

        cout << "Test Mode: "
            << (quick ? "Quick Test" : "Full Benchmark")
            << endl;

        cout << "Integration Interval: [0, 2]\n";

        cout << "Reference Value: "
            << setprecision(15) << ref << endl;

        cout << "Available Logical Processors: "
            << omp_get_num_procs() << endl;

        cout << "Repetitions: " << REPS << endl;

        cout << "Accuracy Tolerance: " << TOL << endl;

        bool allValid = true;

        // Sequential Warm-up
        volatile double warm =
            sequentialIntegration(10000);

        (void)warm;

        // Benchmark All Dataset Sizes
        for (long long n : sizes) {

            double ts = 0.0;
            bool baselinePass = false;

            cout << "\n========================================\n";
            cout << "Number of Subintervals: " << n << endl;
            cout << "========================================\n";

            // Sequential Benchmark
            {
                vector<double> times;

                double maxErr = 0.0;
                bool pass = true;

                cout << "\n===== Sequential Results =====\n";

                for (int run = 1; run <= REPS; ++run) {

                    double start = omp_get_wtime();

                    double result =
                        sequentialIntegration(n);

                    double ms =
                        (omp_get_wtime() - start) * 1000;

                    double error = abs(result - ref);

                    bool ok =
                        isfinite(result)
                        && error <= TOL
                        && ms > 0;

                    pass &= ok;

                    times.push_back(ms);

                    maxErr = max(maxErr, error);

                    cout << fixed << setprecision(4);

                    cout << "Run " << run << ": "
                        << ms << " ms"
                        << endl;

                    raw << n << ",sequential,1,1,"
                        << run << ','
                        << ms << ','
                        << result << ','
                        << error << ','
                        << ok << '\n';
                }

                ts = median(times);

                baselinePass = pass;
                allValid &= pass;

                summary << n << ",sequential,1,1,"
                    << ts << ','
                    << maxErr << ','
                    << pass << ",1,100\n";

                cout << "Median Execution Time: "
                    << fixed << setprecision(4)
                    << ts << " ms" << endl;

                cout << "Maximum Absolute Error: "
                    << scientific << maxErr << endl;

                cout << "Accuracy Validation: "
                    << (pass ? "PASS" : "FAIL")
                    << endl;
            }

            // OpenMP Benchmark
            for (int p : threads) {

                int warmActual = 0;

                // Parallel Warm-up
                volatile double warmParallel =
                    parallelIntegration(
                        10000, p, warmActual, spmd
                    );

                (void)warmParallel;

                vector<double> times;

                double maxErr = 0.0;

                bool pass = true;
                bool stable = true;

                int actualCount = 0;

                cout << "\n===== OpenMP Results =====\n";

                cout << "Requested Threads: "
                    << p << endl;

                for (int run = 1; run <= REPS; ++run) {

                    int actual = 0;

                    double start = omp_get_wtime();

                    double result =
                        parallelIntegration(
                            n, p, actual, spmd
                        );

                    double ms =
                        (omp_get_wtime() - start) * 1000;

                    double error = abs(result - ref);

                    bool ok =
                        isfinite(result)
                        && error <= TOL
                        && ms > 0
                        && actual > 0;

                    if (run == 1) {
                        actualCount = actual;
                    }
                    else {
                        stable &= actual == actualCount;
                    }

                    pass &= ok;

                    times.push_back(ms);

                    maxErr = max(maxErr, error);

                    cout << fixed << setprecision(4);

                    cout << "Run " << run << ": "
                        << ms << " ms" << endl;

                    cout << "Integration Result: "
                        << setprecision(12)
                        << result << endl;

                    raw << n << ','
                        << mode << ','
                        << p << ','
                        << actual << ','
                        << run << ','
                        << ms << ','
                        << result << ','
                        << error << ','
                        << ok << '\n';
                }

                // Performance Evaluation
                const double tp = median(times);

                bool valid =
                    pass && stable && baselinePass && tp > 0;

                allValid &= valid;

                summary << n << ','
                    << mode << ','
                    << p << ','
                    << (stable ? actualCount : 0) << ','
                    << tp << ','
                    << maxErr << ','
                    << pass << ',';

                if (valid) {

                    double speedup = ts / tp;

                    double efficiency =
                        (speedup / actualCount) * 100.0;

                    summary << speedup << ','
                        << efficiency;
                }
                else {
                    summary << ',';
                }

                summary << '\n';

                // Display Performance Results
                cout << "\n===== Performance Evaluation =====\n";

                cout << "Actual Threads: "
                    << (stable ? actualCount : 0)
                    << endl;

                cout << fixed << setprecision(4);

                cout << "Sequential Median Time: "
                    << ts << " ms" << endl;

                cout << "Parallel Median Time: "
                    << tp << " ms" << endl;

                if (valid) {

                    double speedup = ts / tp;

                    double efficiency =
                        (speedup / actualCount) * 100.0;

                    cout << "Speedup: "
                        << speedup << "x" << endl;

                    cout << "Efficiency: "
                        << efficiency << " %" << endl;
                }

                cout << "Maximum Absolute Error: "
                    << scientific << maxErr << endl;

                cout << "Accuracy Validation: "
                    << (valid ? "PASS" : "CHECK RUNS")
                    << endl;

                raw.flush();
                summary.flush();
            }
        }

        // Final Output
        cout << "\n========================================\n";
        cout << "          BENCHMARK COMPLETED\n";
        cout << "========================================\n";

        cout << "Raw Results: "
            << stem << "_raw.csv" << endl;

        cout << "Summary Results: "
            << stem << "_summary.csv" << endl;

        return allValid ? 0 : 1;
    }

    catch (const exception& e) {

        cerr << "Error: " << e.what() << endl;

        return 1;
    }
}
