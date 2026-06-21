#include "benchmark.h"
#include "kernels/dot.h"
#include "test_common.h"

int check_dot(const char* name, float ref, float opt);

int test_dot(size_t n) {
    float seed_x = 5.0f;
    float seed_y = seed_x + 1.0f;
    int fails = 0;

    printf("[DOT n=%zu]\n", n);

    float* x = (float*)xmalloc(n * sizeof(float));
    float* y = (float*)xmalloc(n * sizeof(float));

    if (!x || !y) {
        free(x);
        free(y);
        printf("Error allocating memory\n");
        return -1;
    }

    init_f32(x, n, seed_x);
    init_f32(y, n, seed_y);

    float ref = dot_seq(x, y, n);

    float opt_omp = dot_omp(x, y, n);
    if (check_dot("dot_omp", ref, opt_omp) != 0) fails++;

    float opt_neon = dot_neon(x, y, n);
    if (check_dot("dot_neon", ref, opt_neon) != 0) fails++;

    float opt_neon_omp = dot_neon_omp(x, y, n);
    if (check_dot("dot_neon_omp", ref, opt_neon_omp) != 0) fails++;

    free(x);
    free(y);
    return fails;
}

int check_dot(const char* name, float ref, float opt) {
    if (equal(ref, opt, EPS_DOT) != 0) {
        printf("\t[FAIL] %s | ref=%f opt=%f\n", name, ref, opt);
        return 1;
    }
    printf("\t[OK] %s\n", name);
    return 0;
}