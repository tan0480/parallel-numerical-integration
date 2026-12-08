MPI_Junyi - MPI Numerical Integration
======================================

Contents
- MPI_Junyi.cpp: MPI implementation of the assignment's numerical integration workload.

Requirements
- Windows x64
- Visual Studio 2022 C++ Build Tools
- Microsoft MPI runtime and SDK

Build and run (Visual Studio 2022 x64 Native Tools Command Prompt)
1. Open the folder containing MPI_Junyi.cpp in the terminal.
2. Run:

   set "INCLUDE=%MSMPI_INC%;%INCLUDE%"
   set "LIB=%MSMPI_LIB64%;%LIB%"
   cl /nologo /W4 /O2 /EHsc /std:c++17 MPI_Junyi.cpp /Fe:MPI_Junyi.exe /link msmpi.lib

3. Check that MPI launches correctly:

   mpiexec -n 3 MPI_Junyi.exe --check-setup

4. Run a small correctness check:

   mpiexec -n 4 MPI_Junyi.exe 100000

5. Run the workload sizes used for the MPI table (four processes):

   mpiexec -n 4 MPI_Junyi.exe 100000000
   mpiexec -n 4 MPI_Junyi.exe 200000000
   mpiexec -n 4 MPI_Junyi.exe 300000000
   mpiexec -n 4 MPI_Junyi.exe 400000000
   mpiexec -n 4 MPI_Junyi.exe 500000000

6. Run the 300M strong-scaling cases:

   mpiexec -n 1 MPI_Junyi.exe 300000000
   mpiexec -n 2 MPI_Junyi.exe 300000000
   mpiexec -n 4 MPI_Junyi.exe 300000000

The program performs five timed trials for each run and prints the average, median,
fastest time, maximum absolute error, and accuracy check. Use the median time for
speedup calculations. Each large run may take several seconds; do not run other
heavy workloads during benchmarking.

For the report, the recorded experiment uses the same PC and compiler settings for
all MPI and sequential comparisons. Keep raw results and report the measured values;
results can vary with background workload and power settings.

AI assistance note: This is an AI-assisted reference implementation. Review it,
understand it, and follow the course's disclosure requirements before submission.

简要说明：先在 Visual Studio x64 Native Tools Command Prompt 编译，再用 mpiexec 运行。
程序每个设置会测量五次；表格建议使用 Median Time（中位数）。正式测量时尽量不要同时运行大型程序。
