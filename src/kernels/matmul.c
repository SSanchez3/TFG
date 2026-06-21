/**
 * @file matmul.c
 * @brief Dense matrix multiplication kernel implementations.
 *
 * Implements sequential, OpenMP, ARM NEON, and hybrid versions
 * of dense square matrix multiplication for float matrices.
 */

#include "kernels/matmul.h"

#include <arm_neon.h>
#include <omp.h>

/*
 * Matrix multiplication:
 *
 *   C = A * B
 *
 * B is accessed directly in column-major order (B[k * N + j]).
 * No transposition is performed.
 */

// ---------------- Sequential ----------------

void matmul_seq(float* C, const float* A, const float* B, size_t N) {
    for (size_t i = 0; i < N; i++) {
        for (size_t j = 0; j < N; j++) {
            float sum = 0.0f;

            for (size_t k = 0; k < N; k++) {
                sum += A[i * N + k] * B[k * N + j];
            }

            C[i * N + j] = sum;
        }
    }
}

// ---------------- OpenMP ----------------

void matmul_omp(float* C, const float* A, const float* B, size_t N) {
#pragma omp parallel for collapse(2) schedule(static)
    for (size_t i = 0; i < N; i++) {
        for (size_t j = 0; j < N; j++) {
            float sum = 0.0f;

            for (size_t k = 0; k < N; k++) {
                sum += A[i * N + k] * B[k * N + j];
            }

            C[i * N + j] = sum;
        }
    }
}

// ---------------- ARM NEON ----------------

/*
 * The inner loop iterates over k, but B[k * N + j] strides by N between
 * elements, so SIMD loads are not contiguous. To vectorize, we accumulate
 * four consecutive j columns at once, loading contiguous rows of B.
 */

void matmul_neon(float* C, const float* A, const float* B, size_t N) {
    for (size_t i = 0; i < N; i++) {
        size_t j;

        for (j = 0; j + 4 <= N; j += 4) {
            float32x4_t vsum = vdupq_n_f32(0.0f);

            for (size_t k = 0; k < N; k++) {
                float32x4_t va = vdupq_n_f32(A[i * N + k]);
                float32x4_t vb = vld1q_f32(&B[k * N + j]);

                vsum = vmlaq_f32(vsum, va, vb);
            }

            vst1q_f32(&C[i * N + j], vsum);
        }

        for (; j < N; j++) {
            float sum = 0.0f;

            for (size_t k = 0; k < N; k++) {
                sum += A[i * N + k] * B[k * N + j];
            }

            C[i * N + j] = sum;
        }
    }
}

// ---------------- Hybrid (NEON + OpenMP) ----------------

/*
 * Combines OpenMP parallelism across rows of C with SIMD
 * vectorization across four consecutive output columns.
 */

void matmul_neon_omp(float* C, const float* A, const float* B, size_t N) {
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; i++) {
        size_t j;

        for (j = 0; j + 4 <= N; j += 4) {
            float32x4_t vsum = vdupq_n_f32(0.0f);

            for (size_t k = 0; k < N; k++) {
                float32x4_t va = vdupq_n_f32(A[i * N + k]);
                float32x4_t vb = vld1q_f32(&B[k * N + j]);

                vsum = vmlaq_f32(vsum, va, vb);
            }

            vst1q_f32(&C[i * N + j], vsum);
        }

        for (; j < N; j++) {
            float sum = 0.0f;

            for (size_t k = 0; k < N; k++) {
                sum += A[i * N + k] * B[k * N + j];
            }

            C[i * N + j] = sum;
        }
    }
}