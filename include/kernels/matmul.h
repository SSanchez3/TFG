/**
 * @file matmul.h
 * @brief Dense matrix multiplication kernel declarations.
 *
 * Provides sequential, OpenMP, ARM NEON, and hybrid implementations
 * of dense square matrix multiplication for float matrices.
 *
 *   C = A * B
 *
 * where:
 *   C[i][j] = sum(A[i][k] * B[k][j]) for k in [0, N)
 */

#ifndef MATMUL_H
#define MATMUL_H

#include <stddef.h>

/**
 * @brief Computes matrix multiplication sequentially.
 *
 * Computes C = A * B using the standard triple-nested loop.
 *
 * @param C Output matrix (N x N), row-major format.
 * @param A Input matrix A (N x N), row-major format.
 * @param B Input matrix B (N x N), row-major format.
 * @param N Matrix dimension.
 */
void matmul_seq(float* C, const float* A, const float* B, size_t N);

/**
 * @brief Computes matrix multiplication using OpenMP.
 *
 * Parallelizes the outer loops to distribute rows or tiles
 * across multiple threads.
 *
 * @param C Output matrix (N x N), row-major format.
 * @param A Input matrix A (N x N), row-major format.
 * @param B Input matrix B (N x N), row-major format.
 * @param N Matrix dimension.
 */
void matmul_omp(float* C, const float* A, const float* B, size_t N);

/**
 * @brief Computes matrix multiplication using ARM NEON SIMD instructions.
 *
 * Uses SIMD vectorization to process multiple floating-point
 * multiplications and accumulations simultaneously.
 *
 * @param C Output matrix (N x N), row-major format.
 * @param A Input matrix A (N x N), row-major format.
 * @param B Input matrix B (N x N), row-major format.
 * @param N Matrix dimension.
 */
void matmul_neon(float* C, const float* A, const float* B, size_t N);

/**
 * @brief Computes matrix multiplication using NEON SIMD and OpenMP.
 *
 * Combines thread-level parallelism via OpenMP with SIMD
 * vectorization using ARM NEON.
 *
 * @param C Output matrix (N x N), row-major format.
 * @param A Input matrix A (N x N), row-major format.
 * @param B Input matrix B (N x N), row-major format.
 * @param N Matrix dimension.
 */
void matmul_neon_omp(float* C, const float* A, const float* B, size_t N);

#endif