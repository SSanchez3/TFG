/**
 * @file dot.c
 * @brief Dot product kernel implementations.
 *
 * Implements sequential, OpenMP, ARM NEON, and hybrid
 * versions of the dot product between two float arrays.
 */

#include <arm_neon.h>
#include <omp.h>

#include "kernels/dot.h"

// ---------------- Sequential ----------------

float dot_seq(const float* x, const float* y, size_t n) {
    float sum = 0.0f;

    for (size_t i = 0; i < n; i++) {
        sum += x[i] * y[i];
    }

    return sum;
}

// ---------------- OpenMP ----------------

float dot_omp(const float* x, const float* y, size_t n) {
    float sum = 0.0f;

#pragma omp parallel for reduction(+ : sum) schedule(static)
    for (size_t i = 0; i < n; i++) {
        sum += x[i] * y[i];
    }

    return sum;
}

// ---------------- ARM NEON ----------------

/*
 * Processes four elements per iteration using 128-bit SIMD registers.
 * Partial sums are accumulated in a vector register and reduced to
 * a scalar at the end.
 */

float dot_neon(const float* x, const float* y, size_t n) {
    float32x4_t vsum = vdupq_n_f32(0.f);
    size_t i;

    for (i = 0; i + 4 <= n; i += 4) {
        float32x4_t vx = vld1q_f32(x + i);
        float32x4_t vy = vld1q_f32(y + i);
        vsum = vmlaq_f32(vsum, vx, vy);
    }

    /*
     * Horizontal reduction:
     * vsum = [a, b, c, d]
     * v2   = [a + c, b + d]
     * total = a + b + c + d
     */
    float32x2_t v2 = vadd_f32(vget_low_f32(vsum), vget_high_f32(vsum));
    float sum = vget_lane_f32(vpadd_f32(v2, v2), 0);

    // Scalar tail
    for (; i < n; i++) {
        sum += x[i] * y[i];
    }

    return sum;
}

// ---------------- Hybrid (NEON + OpenMP) ----------------

/*
 * Combines thread-level parallelism with SIMD vectorization.
 * Each thread accumulates its own vector partial sum, then all
 * thread-local sums are reduced using OpenMP reduction.
 */

float dot_neon_omp(const float* x, const float* y, size_t n) {
    float sum = 0.0f;
    size_t n_vec = n & ~(size_t)3; // Largest multiple of 4 <= n

#pragma omp parallel reduction(+ : sum)
    {
        float32x4_t vsum = vdupq_n_f32(0.f);

#pragma omp for schedule(static)
        for (size_t i = 0; i < n_vec; i += 4) {
            float32x4_t vx = vld1q_f32(x + i);
            float32x4_t vy = vld1q_f32(y + i);
            vsum = vmlaq_f32(vsum, vx, vy);
        }

        float32x2_t v2 = vadd_f32(vget_low_f32(vsum), vget_high_f32(vsum));
        sum += vget_lane_f32(vpadd_f32(v2, v2), 0);
    }

    for (size_t i = n_vec; i < n; i++) {
        sum += x[i] * y[i];
    }

    return sum;
}