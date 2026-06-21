/**
 * @file main.c
 * @brief Command-line driver for kernel benchmarking.
 *
 * Parses CLI arguments, initializes benchmark inputs, executes the selected
 * kernel implementation, and prints timing results as CSV rows.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <omp.h>

#include "benchmark.h"
#include "kernels/conv2d.h"
#include "kernels/dot.h"
#include "kernels/matmul.h"
#include "kernels/triad.h"

/**
 * @brief Prints command-line usage information.
 *
 * Displays supported kernels, implementation variants,
 * and example invocations.
 *
 * @param prog Executable name (argv[0]).
 */
static void usage(const char* prog) {
    printf("Usage:\n");
    printf("  %s <kernel> <version> <num_threads> <size>\n", prog);

    printf("Kernels:\n");
    printf("  dot\n");
    printf("  triad\n");
    printf("  matmul\n");
    printf("  conv2d\n\n");

    printf("Versions:\n");
    printf("  seq\n");
    printf("  omp    <num_threads>\n");
    printf("  neon\n");
    printf("  hybrid <num_threads>\n\n");

    printf("Examples:\n");
    printf("  %s dot    seq    1 1000000\n", prog);
    printf("  %s dot    omp    4 1000000\n", prog);
    printf("  %s dot    neon   1 1000000\n", prog);
    printf("  %s dot    hybrid 4 1000000\n", prog);
    printf("  %s conv2d seq    1 1080\n", prog);
    printf("  %s conv2d hybrid 4 1080\n", prog);
}


int main(int argc, char** argv) {
    // ---------------- Argument parsing ----------------

    if (argc < 5) {
        usage(argv[0]);
        return 1;
    }

    char*  kernel  = argv[1];
    char*  version = argv[2];
    int    threads = atoi(argv[3]);
    size_t size    = (size_t)atoll(argv[4]);

    uint64_t t0, t1;
    double time_ms;

    // ---------------- OpenMP runtime configuration ----------------

    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    pin_omp_threads();

    // ---------------- Kernel dispatch ----------------

    // Dot product benchmark (compute-bound)
    if (strcmp(kernel, "dot") == 0) {
        float* x = (float*)xmalloc(size * sizeof(float));
        float* y = (float*)xmalloc(size * sizeof(float));
        init_f32(x, size, 1.0f);
        init_f32(y, size, 2.0f);
        warmup_touch_f32(x, size);
        warmup_touch_f32(y, size);

        float result = 0.0f;
        t0 = ns_time();

        if      (strcmp(version, "seq")    == 0) result = dot_seq(x, y, size);
        else if (strcmp(version, "omp")    == 0) result = dot_omp(x, y, size);
        else if (strcmp(version, "neon")   == 0) result = dot_neon(x, y, size);
        else if (strcmp(version, "hybrid") == 0) result = dot_neon_omp(x, y, size);
        else {
            fprintf(stderr, "Unknown version: %s\n", version);
            return 1;
        }

        t1 = ns_time();
        time_ms = (t1 - t0) / 1e6;

        // Prevent unused-variable warnings in benchmark mode.
        (void)result;

        printf("%s;%s;%d;%zu;;%.3f\n", kernel, version, threads, size, time_ms);
        free(x);
        free(y);
    }

    // STREAM triad benchmark (memory-bound)
    else if (strcmp(kernel, "triad") == 0) {
        float* a = (float*)xmalloc(size * sizeof(float));
        float* b = (float*)xmalloc(size * sizeof(float));
        float* c = (float*)xmalloc(size * sizeof(float));
        init_f32(b, size, 1.0f);
        init_f32(c, size, 2.0f);
        warmup_pagefault_f32(b, size);
        warmup_pagefault_f32(c, size);

        float scalar = 3.0f;
        t0 = ns_time();

        if      (strcmp(version, "seq")    == 0) triad_seq(a, b, c, scalar, size);
        else if (strcmp(version, "omp")    == 0) triad_omp(a, b, c, scalar, size);
        else if (strcmp(version, "neon")   == 0) triad_neon(a, b, c, scalar, size);
        else if (strcmp(version, "hybrid") == 0) triad_neon_omp(a, b, c, scalar, size);
        else {
            fprintf(stderr, "Unknown version: %s\n", version);
            return 1;
        }

        t1 = ns_time();
        time_ms = (t1 - t0) / 1e6;

        printf("%s;%s;%d;%zu;;%.3f\n", kernel, version, threads, size, time_ms);
        free(a);
        free(b);
        free(c);
    }

    // Dense matrix multiplication benchmark (compute-bound)
    else if (strcmp(kernel, "matmul") == 0) {
        size_t N = size;
        float* A = (float*)xmalloc(N * N * sizeof(float));
        float* B = (float*)xmalloc(N * N * sizeof(float));
        float* C = (float*)xmalloc(N * N * sizeof(float));
        init_f32(A, N * N, 1.0f);
        init_f32(B, N * N, 2.0f);
        warmup_touch_f32(A, N * N);
        warmup_touch_f32(B, N * N);

        t0 = ns_time();

        if      (strcmp(version, "seq")    == 0) matmul_seq(C, A, B, N);
        else if (strcmp(version, "omp")    == 0) matmul_omp(C, A, B, N);
        else if (strcmp(version, "neon")   == 0) matmul_neon(C, A, B, N);
        else if (strcmp(version, "hybrid") == 0) matmul_neon_omp(C, A, B, N);
        else {
            fprintf(stderr, "Unknown version: %s\n", version);
            return 1;
        }

        t1 = ns_time();
        time_ms = (t1 - t0) / 1e6;

        printf("%s;%s;%d;%zu;;%.3f\n", kernel, version, threads, size, time_ms);
        free(A);
        free(B);
        free(C);
    }


    // 2D convolution benchmark (image processing workload)
    else if (strcmp(kernel, "conv2d") == 0) {
        size_t rows = size;
        size_t cols = size;
        size_t npix = rows * cols;

        float* I = (float*)xmalloc(npix * sizeof(float));
        float* M = (float*)xmalloc(npix * sizeof(float));
        init_f32(I, npix, 3.0f);
        warmup_touch_f32(I, npix);

        t0 = ns_time();

        if      (strcmp(version, "seq")    == 0) conv2d_seq(M, I, rows, cols);
        else if (strcmp(version, "omp")    == 0) conv2d_omp(M, I, rows, cols);
        else if (strcmp(version, "neon")   == 0) conv2d_neon(M, I, rows, cols);
        else if (strcmp(version, "hybrid") == 0) conv2d_neon_omp(M, I, rows, cols);
        else {
            fprintf(stderr, "Unknown version: %s\n", version);
            return 1;
        }

        t1 = ns_time();
        time_ms = (t1 - t0) / 1e6;

        printf("%s;%s;%d;%zu;;%.3f\n", kernel, version, threads, size, time_ms);
        free(I);
        free(M);
    } else {
        fprintf(stderr, "Unknown kernel: %s\n", kernel);
        usage(argv[0]);
        return 1;
    }

    return 0;
}