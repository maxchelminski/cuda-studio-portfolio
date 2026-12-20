<#
.SYNOPSIS
  Standalone build & benchmark script for this case study (Windows + NVIDIA CUDA Toolkit + VS C++ Build Tools).
  Run from inside this folder using x64 Native Tools Command Prompt for VS (or any shell with cl.exe, nvcc.exe, cmake, ninja on PATH).
#>
param([int]$CustomK = 256)
$ErrorActionPreference = 'Stop'
if ($env:CUDA_PATH) {
    $env:Path = (Join-Path $env:CUDA_PATH 'bin') + ';' + $env:Path
}
$nvcc = (Get-Command nvcc.exe -ErrorAction Stop).Source
$cl   = (Get-Command cl.exe   -ErrorAction Stop).Source
cmake -S src -B build -G Ninja "-DCMAKE_CUDA_COMPILER=$nvcc" "-DCMAKE_CXX_COMPILER=$cl" -DCMAKE_CUDA_ARCHITECTURES=native -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
if ($LASTEXITCODE) { throw 'CMake configuration failed.' }
cmake --build build --parallel
if ($LASTEXITCODE) { throw 'Build failed.' }
$lab = '.\build\compute_lab.exe'
@(
    '=== digits 1797 ===';            & $lab digits 1797
    if ($LASTEXITCODE) { throw 'digits 1797 failed.' }
    '=== gemm 360 1437 64 ===';       & $lab gemm 360 1437 64
    if ($LASTEXITCODE) { throw 'gemm 360 1437 64 failed.' }
    "=== gemm 360 1437 $CustomK ==="; & $lab gemm 360 1437 $CustomK
    if ($LASTEXITCODE) { throw "gemm 360 1437 $CustomK failed." }
) | Tee-Object -FilePath '.\runs.txt'
