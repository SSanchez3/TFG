/**
 * @file dot.h
 * @brief Dot product kernel declarations.
 *
 * Declares sequential, OpenMP, ARM NEON, and hybrid
 * implementations of the dot product.
 */

#ifndef KERNELS_DOT_H
#define KERNELS_DOT_H

#include <stddef.h>

/*
 * Dot product:
 *   result = sum(x[i] * y[i]) for i in [0, n)
 */

/**
 * @brief Computes the dot product sequentially.
 *
 * Iterates over both input vectors and accumulates the sum of
 * element-wise multiplications.
 *
 * @param x Pointer to first input array.
 * @param y Pointer to second input array.
 * @param n Number of elements.
 * @return Dot product result.
 */
float dot_seq(const float* x, const float* y, size_t n);

/**
 * @brief Computes the dot product using OpenMP.
 *
 * Parallelizes the main loop and performs a reduction
 * over the accumulated result.
 *
 * @param x Pointer to first input array.
 * @param y Pointer to second input array.
 * @param n Number of elements.
 * @return Dot product result.
 */
float dot_omp(const float* x, const float* y, size_t n);

/**
 * @brief Computes the dot product using ARM NEON SIMD instructions.
 *
 * Processes elements in blocks of four using vector operations.
 * Remaining elements are handled with a scalar tail loop.
 *
 * @param x Pointer to first input array.
 * @param y Pointer to second input array.
 * @param n Number of elements.
 * @return Dot product result.
 */
float dot_neon(const float* x, const float* y, size_t n);

/**
 * @brief Computes the dot product using NEON SIMD and OpenMP.
 *
 * Combines thread-level parallelism via OpenMP with four-wide
 * SIMD vectorization using ARM NEON.
 *
 * @param x Pointer to first input array.
 * @param y Pointer to second input array.
 * @param n Number of elements.
 * @return Dot product result.
 */
float dot_neon_omp(const float* x, const float* y, size_t n);

#endif