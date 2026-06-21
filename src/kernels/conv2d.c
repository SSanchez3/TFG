/**
 * @file conv2d.c
 * @brief Sobel 2D convolution kernel implementations.
 *
 * Implements sequential, OpenMP, ARM NEON, and hybrid versions
 * of a Sobel edge detection filter over grayscale float images.
 */

#include <arm_neon.h>
#include <math.h>
#include <omp.h>

#include "kernels/conv2d.h"

/*
 * 3x3 Sobel kernels
 *
 * Gx:  -1  0  1      Gy: -1 -2 -1
 *      -2  0  2           0  0  0
 *      -1  0  1           1  2  1
 *
 * Gradient magnitude:
 *   M[i][j] = sqrt(Gx^2 + Gy^2)
 *
 * Border pixels are ignored.
 */

// ---------------- Sequential ----------------

void conv2d_seq(float* M, const float* I, size_t rows, size_t cols) {
    for (size_t i = 1; i < rows - 1; i++) {
        for (size_t j = 1; j < cols - 1; j++) {
            float gx =
                -1.f * I[(i-1)*cols + (j-1)] + 1.f * I[(i-1)*cols + (j+1)]
                -2.f * I[(i  )*cols + (j-1)] + 2.f * I[(i  )*cols + (j+1)]
                -1.f * I[(i+1)*cols + (j-1)] + 1.f * I[(i+1)*cols + (j+1)];

            float gy =
                -1.f * I[(i-1)*cols + (j-1)] - 2.f * I[(i-1)*cols + (j  )] - 1.f * I[(i-1)*cols + (j+1)]
                +1.f * I[(i+1)*cols + (j-1)] + 2.f * I[(i+1)*cols + (j  )] + 1.f * I[(i+1)*cols + (j+1)];

            M[i * cols + j] = sqrtf(gx * gx + gy * gy);
        }
    }
}

// ---------------- OpenMP ----------------

void conv2d_omp(float* M, const float* I, size_t rows, size_t cols) {
#pragma omp parallel for schedule(static)
    for (size_t i = 1; i < rows - 1; i++) {
        for (size_t j = 1; j < cols - 1; j++) {
            float gx =
                -1.f * I[(i-1)*cols + (j-1)] + 1.f * I[(i-1)*cols + (j+1)]
                -2.f * I[(i  )*cols + (j-1)] + 2.f * I[(i  )*cols + (j+1)]
                -1.f * I[(i+1)*cols + (j-1)] + 1.f * I[(i+1)*cols + (j+1)];

            float gy =
                -1.f * I[(i-1)*cols + (j-1)] - 2.f * I[(i-1)*cols + (j  )] - 1.f * I[(i-1)*cols + (j+1)]
                +1.f * I[(i+1)*cols + (j-1)] + 2.f * I[(i+1)*cols + (j  )] + 1.f * I[(i+1)*cols + (j+1)];

            M[i * cols + j] = sqrtf(gx * gx + gy * gy);
        }
    }
}

// ---------------- ARM NEON ----------------

/*
 * Strategy:
 * For each row, four columns are processed simultaneously using
 * 128-bit NEON vectors.
 *
 * Vector notation (4 pixels in parallel):
 *   vTL = top-left
 *   vTC = top-center
 *   vTR = top-right
 *   vML = middle-left
 *   vMR = middle-right
 *   vBL = bottom-left
 *   vBC = bottom-center
 *   vBR = bottom-right
 */

void conv2d_neon(float* M, const float* I, size_t rows, size_t cols) {
    for (size_t i = 1; i < rows - 1; i++) {
        const float* rT = I + (i-1)*cols;
        const float* rM = I + (i  )*cols;
        const float* rB = I + (i+1)*cols;
        float*       rO = M + i*cols;

        size_t j;
        for (j = 1; j + 4 <= cols - 1; j += 4) {
            float32x4_t vTL = vld1q_f32(rT + j - 1);
            float32x4_t vTC = vld1q_f32(rT + j);
            float32x4_t vTR = vld1q_f32(rT + j + 1);

            float32x4_t vML = vld1q_f32(rM + j - 1);
            float32x4_t vMR = vld1q_f32(rM + j + 1);
            /* vMC is unused: center coefficient is zero in Sobel kernels */

            float32x4_t vBL = vld1q_f32(rB + j - 1);
            float32x4_t vBC = vld1q_f32(rB + j);
            float32x4_t vBR = vld1q_f32(rB + j + 1);

            float32x4_t vGx = vsubq_f32(vTR, vTL);
            vGx = vmlaq_n_f32(vGx, vML, -2.f);
            vGx = vmlaq_n_f32(vGx, vMR, 2.f);
            vGx = vsubq_f32(vGx, vBL);
            vGx = vaddq_f32(vGx, vBR);

            float32x4_t vGy = vsubq_f32(vBL, vTL);
            vGy = vmlaq_n_f32(vGy, vTC, -2.f);
            vGy = vmlaq_n_f32(vGy, vBC, 2.f);
            vGy = vsubq_f32(vGy, vTR);
            vGy = vaddq_f32(vGy, vBR);

            float32x4_t vMag = vaddq_f32(vmulq_f32(vGx, vGx), vmulq_f32(vGy, vGy));

            vMag = vsqrtq_f32(vMag);
            vst1q_f32(rO + j, vMag);
        }

        // Scalar tail
        for (; j < cols - 1; j++) {
            float gx =
                -1.f*rT[j-1] + 1.f*rT[j+1]
                -2.f*rM[j-1] + 2.f*rM[j+1]
                -1.f*rB[j-1] + 1.f*rB[j+1];

            float gy =
                -1.f*rT[j-1] - 2.f*rT[j] - 1.f*rT[j+1]
                +1.f*rB[j-1] + 2.f*rB[j] + 1.f*rB[j+1];

            rO[j] = sqrtf(gx * gx + gy * gy);
        }
    }
}

// ---------------- Hybrid (NEON + OpenMP) ----------------

/*
 * Same SIMD implementation as conv2d_neon(), but with row-level
 * parallelization using OpenMP.
 */

void conv2d_neon_omp(float* M, const float* I, size_t rows, size_t cols) {
#pragma omp parallel for schedule(static)
    for (size_t i = 1; i < rows - 1; i++) {
        const float* rT = I + (i-1)*cols;
        const float* rM = I + (i  )*cols;
        const float* rB = I + (i+1)*cols;
        float*       rO = M + i*cols;

        size_t j;
        for (j = 1; j + 4 <= cols - 1; j += 4) {
            float32x4_t vTL = vld1q_f32(rT + j - 1);
            float32x4_t vTC = vld1q_f32(rT + j);
            float32x4_t vTR = vld1q_f32(rT + j + 1);

            float32x4_t vML = vld1q_f32(rM + j - 1);
            float32x4_t vMR = vld1q_f32(rM + j + 1);

            float32x4_t vBL = vld1q_f32(rB + j - 1);
            float32x4_t vBC = vld1q_f32(rB + j);
            float32x4_t vBR = vld1q_f32(rB + j + 1);

            float32x4_t vGx = vsubq_f32(vTR, vTL);
            vGx = vmlaq_n_f32(vGx, vML, -2.f);
            vGx = vmlaq_n_f32(vGx, vMR, 2.f);
            vGx = vsubq_f32(vGx, vBL);
            vGx = vaddq_f32(vGx, vBR);

            float32x4_t vGy = vsubq_f32(vBL, vTL);
            vGy = vmlaq_n_f32(vGy, vTC, -2.f);
            vGy = vmlaq_n_f32(vGy, vBC, 2.f);
            vGy = vsubq_f32(vGy, vTR);
            vGy = vaddq_f32(vGy, vBR);

            float32x4_t vMag = vaddq_f32(vmulq_f32(vGx, vGx), vmulq_f32(vGy, vGy));

            vMag = vsqrtq_f32(vMag);
            vst1q_f32(rO + j, vMag);
        }

        for (; j < cols - 1; j++) {
            float gx =
                -1.f*rT[j-1] + 1.f*rT[j+1]
                -2.f*rM[j-1] + 2.f*rM[j+1]
                -1.f*rB[j-1] + 1.f*rB[j+1];

            float gy =
                -1.f*rT[j-1] - 2.f*rT[j] - 1.f*rT[j+1]
                +1.f*rB[j-1] + 2.f*rB[j] + 1.f*rB[j+1];

            rO[j] = sqrtf(gx * gx + gy * gy);
        }
    }
}