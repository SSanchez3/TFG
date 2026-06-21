#define _GNU_SOURCE
/**
 * @file benchmark.c
 * @brief Benchmark utility implementations.
 *
 * Implements timing helpers, CPU affinity management, aligned allocation,
 * data initialization, and cache/page warm-up routines.
 */

#include <omp.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "benchmark.h"

#define NS_PER_SEC 1000000000ULL

uint64_t ns_time(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * NS_PER_SEC + (uint64_t)ts.tv_nsec;
}

void pin_thread_to_core(int core_id) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core_id, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0) {
        perror("sched_setaffinity");
    }
}

void pin_omp_threads(void) {
#pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int n   = omp_get_num_threads();
        pin_thread_to_core(tid % n);
    }
}

void* xmalloc(size_t n) {
    void* p = NULL;
    if (posix_memalign(&p, 64, n) != 0) return NULL;
    return p;
}

void init_f32(float* a, size_t n, float seed) {
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++) {
        a[i] = seed + (float)(i % 97) * 0.001f;
    }
}

/*
 * For compute-bound kernels (dot, matrix multiplication, conv2d):
 * perform three full passes to ensure data resides in L2 cache before
 * the first measurement.
 */
void warmup_touch_f32(const float* a, size_t n) {
    // Prevent loop elimination during optimization.
    for (int pass = 0; pass < 3; pass++) {
        volatile float s = 0.f;
        for (size_t i = 0; i < n; i++) {
            s += a[i];
        }
        (void)s;
    }
}

/*
 * For memory-bound kernels (STREAM Triad), touch one address every 2 KB
 * to force physical page mapping while avoiding cache prefetch effects.
 * This ensures measurements reflect actual DDR bandwidth.
 */
void warmup_pagefault_f32(const float* a, size_t n) {
    // Prevent loop elimination during optimization.
    volatile float s = 0.f;
    for (size_t i = 0; i < n; i += 512) {
        s += a[i];
    }
    (void)s;
}