# Parallel Numerical Integration

AMCS2103 Parallel Computing group project. The four implementations approximate the same integral on `[0, 2]` with the midpoint rule. The sequential program supplies the baseline for the recorded OpenMP, MPI and CUDA comparisons.

## Browser demo

Open [`dist/index.html`](dist/index.html) in a browser. The benchmark panel shows the group's recorded median execution times for 100–500 million rectangles, including the 12-thread OpenMP and 4-process MPI configurations. The implementations ran on different benchmark machines. The interactive panel uses `f(x) = x²` to show how changing the rectangle count changes the estimate and absolute error.

The demo works offline and uses JavaScript for the illustration. The recorded timings come from the native programs.

## Source and quick runs

Run the commands from the indicated source directory. Quick runs use smaller inputs for a build check. Use the full workloads for benchmark comparisons.

### Sequential

From [`src/sequential`](src/sequential) with a C++17 compiler such as MinGW-w64 GCC:

```powershell
g++ -O2 -std=c++17 hard_integration_sequential_ms.cpp -o Sequential_ms.exe
.\Sequential_ms.exe --quick
```

### OpenMP

Open [`src/openmp/assignment(parallel).vcxproj`](src/openmp/assignment%28parallel%29.vcxproj) in Visual Studio with the v143 C++ toolset, then build **Release | x64**. In the output directory, run the built executable with `--quick --threads=1,2,4,6,8,12`. Add `--spmd` to select the SPMD implementation.

### MPI

Install the Microsoft MPI runtime and SDK. From [`src/mpi`](src/mpi) in an x64 Native Tools Command Prompt for Visual Studio, run:

```cmd
set "INCLUDE=%MSMPI_INC%;%INCLUDE%"
set "LIB=%MSMPI_LIB64%;%LIB%"
cl /nologo /W4 /O2 /EHsc /std:c++17 MPI_Junyi.cpp /Fe:MPI_Junyi.exe /link msmpi.lib
mpiexec -n 3 MPI_Junyi.exe --check-setup
mpiexec -n 4 MPI_Junyi.exe 100000
```

See the [MPI run notes](src/mpi/README.txt) for benchmark commands.

### CUDA

From [`src/cuda`](src/cuda) in an x64 Native Tools Command Prompt with the NVIDIA CUDA Toolkit on `PATH`, run:

```cmd
nvcc -O2 -std=c++17 -gencode=arch=compute_120,code=sm_120 hard_integration_cuda_ms.cu -o CUDA_ms.exe
CUDA_ms.exe --quick
```

The example targets compute capability 12.0. Set the `-gencode` target to match your GPU and toolkit when using a different architecture.

For the full benchmark workloads, run Sequential and CUDA without `--quick`, use the relevant OpenMP thread options without `--quick`, or pass each rectangle count to MPI. Keep the hardware, build options, thread and process counts, and individual trial times with any new measurements.
