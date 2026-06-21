#include <string.h>

#include "benchmark.h"
#include "kernels/triad.h"
#include "test_common.h"

int check_triad(const char* name, const float* ref, const float* opt, size_t n);

int test_triad(size_t n) {
    float seed_b = 5.0f;
    float seed_c = seed_b + 1.0f;
    float scalar = 2.5f;
    int fails = 0;

    printf("[TRIAD n=%zu]\n", n);

    float* a = (float*)xmalloc(n * sizeof(float));
    float* b = (float*)xmalloc(n * sizeof(float));
    float* c = (float*)xmalloc(n * sizeof(float));
    float* ref = (float*)xmalloc(n * sizeof(float));

    if (!a || !b || !c || !ref) {
        free(a);
        free(b);
        free(c);
        free(ref);
        printf("Error allocating memory\n");
        return -1;
    }

    init_f32(b, n, seed_b);
    init_f32(c, n, seed_c);

    triad_seq(ref, b, c, scalar, n);

    triad_omp(a, b, c, scalar, n);
    if (check_triad("triad_omp", ref, a, n) != 0) fails++;
    memset(a, 0, n * sizeof(float));

    triad_neon(a, b, c, scalar, n);
    if (check_triad("triad_neon", ref, a, n) != 0) fails++;
    memset(a, 0, n * sizeof(float));

    triad_neon_omp(a, b, c, scalar, n);
    if (check_triad("triad_neon_omp", ref, a, n) != 0) fails++;
    memset(a, 0, n * sizeof(float));

    free(a);
    free(b);
    free(c);
    free(ref);

    return fails;
}

int check_triad(const char* name, const float* ref, const float* opt,
                size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (equal(ref[i], opt[i], EPS_TRIAD) != 0) {
            printf("\t[FAIL] %s | ref=%f opt=%f\n", name, ref[i], opt[i]);
            return 1;
        }
    }

    printf("\t[OK] %s\n", name);
    return 0;
}