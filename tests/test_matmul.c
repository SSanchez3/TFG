#include <string.h>

#include "benchmark.h"
#include "kernels/matmul.h"
#include "test_common.h"

int check_matmul(const char* name, const float* ref, const float* opt,
                 size_t n);

int test_matmul(size_t n) {
    float seed_b = 5.0f;
    float seed_c = seed_b + 1.0f;
    int fails = 0;
    size_t size = n * n;

    printf("[MATMUL n=%zu]\n", n);

    float* a = (float*)xmalloc(size * sizeof(float));
    float* b = (float*)xmalloc(size * sizeof(float));
    float* c = (float*)xmalloc(size * sizeof(float));
    float* ref = (float*)xmalloc(size * sizeof(float));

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

    matmul_seq(ref, b, c, n);

    matmul_omp(a, b, c, n);
    if (check_matmul("matmul_omp", ref, a, n) != 0) fails++;
    memset(a, 0, n * sizeof(float));

    matmul_neon(a, b, c, n);
    if (check_matmul("matmul_neon", ref, a, n) != 0) fails++;
    memset(a, 0, n * sizeof(float));

    matmul_neon_omp(a, b, c, n);
    if (check_matmul("matmul_neon_omp", ref, a, n) != 0) fails++;
    memset(a, 0, n * sizeof(float));

    free(a);
    free(b);
    free(c);
    free(ref);

    return fails;
}

int check_matmul(const char* name, const float* ref, const float* opt,
                 size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (equal(ref[i], opt[i], EPS_MATMUL) != 0) {
            printf("\t[FAIL] %s | ref=%f opt=%f\n", name, ref[i], opt[i]);
            return 1;
        }
    }

    printf("\t[OK] %s\n", name);
    return 0;
}