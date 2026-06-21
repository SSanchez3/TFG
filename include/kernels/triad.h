/**
 * @file triad.h
 * @brief STREAM triad kernel declarations.
 *
 * Declares sequential, OpenMP, ARM NEON, and hybrid
 * implementations of the STREAM triad operation.
 *
 *   a[i] = b[i] + scalar * c[i]
 */

#ifndef KERNELS_TRIAD_H
#define KERNELS_TRIAD_H

#include <stddef.h>

/**
 * @brief Computes the triad operation sequentially.
 *
 * Performs element-wise computation using a scalar loop.
 *
 * @param a Output array.
 * @param b First input array.
 * @param c Second input array.
 * @param scalar Scalar multiplier.
 * @param n Number of elements.
 */
void triad_seq(float* a, const float* b, const float* c, float scalar,
               size_t n);

/**
 * @brief Computes the triad operation using OpenMP.
 *
 * Parallelizes element processing across threads.
 *
 * @param a Output array.
 * @param b First input array.
 * @param c Second input array.
 * @param scalar Scalar multiplier.
 * @param n Number of elements.
 */
void triad_omp(float* a, const float* b, const float* c, float scalar,
               size_t n);

/**
 * @brief Computes the triad operation using ARM NEON SIMD instructions.
 *
 * Processes elements in blocks of four using vector operations.
 * Remaining elements are handled with a scalar tail loop.
 *
 * @param a Output array.
 * @param b First input array.
 * @param c Second input array.
 * @param scalar Scalar multiplier.
 * @param n Number of elements.
 */
void triad_neon(float* a, const float* b, const float* c, float scalar,
                size_t n);

/**
 * @brief Computes the triad operation using NEON SIMD and OpenMP.
 *
 * Combines thread-level parallelism with SIMD vectorization.
 *
 * @param a Output array.
 * @param b First input array.
 * @param c Second input array.
 * @param scalar Scalar multiplier.
 * @param n Number of elements.
 */
void triad_neon_omp(float* a, const float* b, const float* c, float scalar,
                    size_t n);

#endif