/**
 * @file conv2d.h
 * @brief 2D Sobel edge detection kernel implementations.
 *
 * Provides sequential, OpenMP, ARM NEON, and hybrid implementations
 * of a Sobel edge detection filter for grayscale float images.
 *
 *   M[i][j] = sqrt(Gx^2 + Gy^2)
 *
 * where Gx and Gy are the horizontal and vertical Sobel gradients.
 * Border pixels are left unchanged.
 */

#ifndef KERNELS_CONV2D_H
#define KERNELS_CONV2D_H

#include <stddef.h>

/**
 * @brief Applies the Sobel filter sequentially.
 *
 * Iterates over every interior pixel and computes the gradient magnitude
 * using the 3x3 Sobel kernels Gx and Gy.
 *
 * @param M Output image (gradient magnitude). Must be rows*cols floats.
 * @param I Input grayscale image. Must be rows*cols floats.
 * @param rows Number of rows in the image.
 * @param cols Number of columns in the image.
 */
void conv2d_seq(float* M, const float* I, size_t rows, size_t cols);

/**
 * @brief Applies the Sobel filter using OpenMP parallelization.
 *
 * Distributes rows among threads. Each thread computes the gradient
 * magnitude independently for its assigned rows.
 *
 * @param M Output image (gradient magnitude). Must be rows*cols floats.
 * @param I Input grayscale image. Must be rows*cols floats.
 * @param rows Number of rows in the image.
 * @param cols Number of columns in the image.
 */
void conv2d_omp(float* M, const float* I, size_t rows, size_t cols);

/**
 * @brief Applies the Sobel filter using ARM NEON 128-bit SIMD instructions.
 *
 * Processes four consecutive columns simultaneously using NEON vector
 * loads and arithmetic. Remaining columns are handled with a scalar
 * tail loop.
 *
 * @param M Output image (gradient magnitude). Must be rows*cols floats.
 * @param I Input grayscale image. Must be rows*cols floats.
 * @param rows Number of rows in the image.
 * @param cols Number of columns in the image.
 */
void conv2d_neon(float* M, const float* I, size_t rows, size_t cols);

/**
 * @brief Applies the Sobel filter using NEON SIMD and OpenMP.
 *
 * Combines row-level parallelism via OpenMP with four-wide SIMD vector
 * operations per thread. Each thread processes its assigned rows using
 * NEON intrinsics.
 *
 * @param M Output image (gradient magnitude). Must be rows*cols floats.
 * @param I Input grayscale image. Must be rows*cols floats.
 * @param rows Number of rows in the image.
 * @param cols Number of columns in the image.
 */
void conv2d_neon_omp(float* M, const float* I, size_t rows, size_t cols);

#endif