/**
 * @file triad.c
 * @brief STREAM Triad kernel implementations.
 *
 * Implements sequential, OpenMP, ARM NEON, and hybrid versions
 * of the STREAM Triad benchmark over float arrays.
 */

#include <arm_neon.h>
#include <omp.h>

#include "kernels/triad.h"

/*
 * STREAM Triad operation:
 *
 *   a[i] = b[i] + scalar * c[i]
 */

// ---------------- Sequential ----------------

void triad_seq(float* a, const float* b, const float* c, float scalar, size_t n) {
    for (size_t i = 0; i < n; i++) {
        a[i] = b[i] + scalar * c[i];
    }
}

// ---------------- OpenMP ----------------

void triad_omp(float* a, const float* b, const float* c, float scalar, size_t n) {
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++) {
        a[i] = b[i] + scalar * c[i];
    }
}

// ---------------- ARM NEON ----------------

/*
 * Processes four elements simultaneously using 128-bit NEON vectors.
 * A scalar tail handles remaining elements when n is not divisible by 4.
 */

void triad_neon(float* a, const float* b, const float* c, float scalar, size_t n) {
    float32x4_t vsc = vdupq_n_f32(scalar);
    size_t i;

    for (i = 0; i + 4 <= n; i += 4) {
        float32x4_t vb = vld1q_f32(b + i);
        float32x4_t vc = vld1q_f32(c + i);
        float32x4_t va = vmlaq_f32(vb, vsc, vc);

        vst1q_f32(a + i, va);
    }

    for (; i < n; i++) {
        a[i] = b[i] + scalar * c[i];
    }
}

// ---------------- Hybrid (NEON + OpenMP) ----------------

/*
 * Combines OpenMP thread-level parallelism with NEON SIMD.
 * Each thread processes an independent chunk of the vectorized loop.
 */

void triad_neon_omp(float* a, const float* b, const float* c, float scalar, size_t n) {
    size_t n_vec = n & ~(size_t)3;

#pragma omp parallel
{
    float32x4_t vsc = vdupq_n_f32(scalar);  // privado, uno por hilo
    #pragma omp for schedule(static)
    for (size_t i = 0; i < n_vec; i += 4) {
        float32x4_t vb = vld1q_f32(b + i);
        float32x4_t vc = vld1q_f32(c + i);
        vst1q_f32(a + i, vmlaq_f32(vb, vsc, vc));
    }
}

    for (size_t i = n_vec; i < n; i++) {
        a[i] = b[i] + scalar * c[i];
    }
}