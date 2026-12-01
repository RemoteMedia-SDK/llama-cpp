@echo off
rem Windows (MSVC + CUDA) build wrapper for the llama-cpp plugin.
rem
rem   scripts\build-windows.bat build --release
rem   scripts\build-windows.bat run --release --example lfm3_smoke -- model.gguf mmproj.gguf speech.wav
rem
rem Any arguments are passed straight to `cargo`. Why this exists:
rem   * CUDA 13.0 only accepts MSVC from VS 2019-2022; VS 2026 is rejected by
rem     nvcc, so we enter a VS 2022 developer environment explicitly.
rem   * Anaconda ships its own (old) clang 5 / libclang, nvcc and cmake on PATH.
rem     bindgen then parses with clang 5 headers and fails, and CMake picks up
rem     conda's nvcc. Pin LLVM, CUDA and CMake to the system installs instead.
rem   * The first build compiles ~150 CUDA kernels; argsort.cu (CUB) alone can
rem     take 40+ minutes under MSVC. Later builds reuse the cached C++ build.
rem
rem Override any of these by setting the variable before calling the script.

if not defined VS2022_VCVARS set "VS2022_VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not defined LLAMA_CUDA_PATH set "LLAMA_CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0"
if not defined LLVM_BIN set "LLVM_BIN=C:\Program Files\LLVM\bin"
if not defined CMAKE set "CMAKE=C:\Program Files\CMake\bin\cmake.exe"

call "%VS2022_VCVARS%" >nul || (echo failed to load VS 2022 environment from "%VS2022_VCVARS%" & exit /b 1)

set "CUDA_PATH=%LLAMA_CUDA_PATH%"
set "CUDACXX=%CUDA_PATH%\bin\nvcc.exe"
set "LIBCLANG_PATH=%LLVM_BIN%"
set "CLANG_PATH=%LLVM_BIN%\clang.exe"
for %%I in ("%CMAKE%") do set "CMAKE_DIR=%%~dpI"
set "PATH=%CUDA_PATH%\bin;%LLVM_BIN%;%CMAKE_DIR%;%PATH%"

cd /d "%~dp0.."
if "%~1"=="" (cargo build --release) else (cargo %*)
