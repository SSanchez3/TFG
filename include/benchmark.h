#ifndef BENCHMARK_H
#define BENCHMARK_H

/**
 * @file benchmark.h
 * @brief Utility helpers for benchmarking and memory management.
 *
 * Provides timing utilities, CPU affinity helpers, aligned memory allocation,
 * array initialization, and cache warm-up routines used by benchmark kernels.
 */

#include <stddef.h>
#include <stdint.h>

/**
 * @brief Returns current time in nanoseconds using a monotonic clock.
 *
 * Uses CLOCK_MONOTONIC_RAW to avoid system time adjustments.
 *
 * @return Current time in nanoseconds.
 */
uint64_t ns_time(void);

/**
 * @brief Pins the calling thread to a specific CPU core.
 *
 * Sets the CPU affinity of the current thread so it can only run
 * on the specified core.
 *
 * @param core_id Target CPU core index.
 */
void pin_thread_to_core(int core_id);

/**
 * @brief Pins each OpenMP thread to a CPU core.
 *
 * Creates an OpenMP parallel region and assigns each thread
 * to a specific core based on its thread ID.
 */
void pin_omp_threads(void);

/**
 * @brief Allocates 64-byte aligned memory.
 *
 * Wrapper around posix_memalign with alignment and error checking.
 *
 * @param n Number of bytes to allocate.
 * @return Pointer to aligned memory, or NULL on failure.
 */
void* xmalloc(size_t n);

/**
 * @brief Initializes a float array in parallel.
 *
 * Fills the array with deterministic seed-based values using OpenMP.
 *
 * @param a Pointer to the array to initialize.
 * @param n Number of elements in the array.
 * @param seed Base value used for initialization.
 */
void init_f32(float* a, size_t n, float seed);

/**
 * @brief Warms up a float array by loading it into cache.
 *
 * Performs multiple passes to ensure data resides in cache before
 * measurement. Intended for compute-bound kernels such as dot product,
 * matrix multiplication, and 2D convolution.
 *
 * @param a Pointer to the input array (read-only).
 * @param n Number of elements in the array.
 */
void warmup_touch_f32(const float* a, size_t n);

/**
 * @brief Resolves page faults without warming CPU caches.
 *
 * Touches sparse addresses to ensure physical pages are mapped while
 * minimizing cache pollution. Intended for memory-bound benchmarks
 * such as STREAM Triad.
 *
 * @param a Pointer to the input array (read-only).
 * @param n Number of elements in the array.
 */
void warmup_pagefault_f32(const float* a, size_t n);

#endif // BENCHMARK_H