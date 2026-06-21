#include "benchmark.h"
#include "kernels/conv2d.h"
#include "test_common.h"

#define EPS_CONV2D 1e-4f

int check_conv2d(const char* name, const float* ref, const float* opt,
                 size_t rows, size_t cols);

int test_conv2d(size_t rows, size_t cols) {
    int fails = 0;
    printf("[CONV2D rows=%zu cols=%zu]\n", rows, cols);

    size_t n = rows * cols;

    float* I        = (float*)xmalloc(n * sizeof(float));
    float* ref_M    = (float*)xmalloc(n * sizeof(float));
    float* opt_M    = (float*)xmalloc(n * sizeof(float));

    if (!I || !ref_M || !opt_M) {
        free(I);
        free(ref_M);
        free(opt_M);
        printf("Error allocating memory\n");
        return -1;
    }

    init_f32(I, n, 3.0f);

    /* Referencia: version secuencial */
    conv2d_seq(ref_M, I, rows, cols);

    /* conv2d_omp */
    init_f32(opt_M, n, 0.0f);
    conv2d_omp(opt_M, I, rows, cols);
    if (check_conv2d("conv2d_omp", ref_M, opt_M, rows, cols) != 0) fails++;

    /* conv2d_neon */
    init_f32(opt_M, n, 0.0f);
    conv2d_neon(opt_M, I, rows, cols);
    if (check_conv2d("conv2d_neon", ref_M, opt_M, rows, cols) != 0) fails++;

    /* conv2d_neon_omp */
    init_f32(opt_M, n, 0.0f);
    conv2d_neon_omp(opt_M, I, rows, cols);
    if (check_conv2d("conv2d_neon_omp", ref_M, opt_M, rows, cols) != 0) fails++;

    free(I);
    free(ref_M);
    free(opt_M);
    return fails;
}

int check_conv2d(const char* name, const float* ref, const float* opt,
                 size_t rows, size_t cols) {
    /* Compara pixel a pixel los pixeles interiores (bordes ignorados) */
    for (size_t i = 1; i < rows - 1; i++) {
        for (size_t j = 1; j < cols - 1; j++) {
            size_t idx = i * cols + j;
            float r = ref[idx];
            float o = opt[idx];
            /* Evita division por cero en pixeles con magnitud nula */
            float err = (fabsf(r) > 1e-6f)
                        ? fabsf(r - o) / fabsf(r)
                        : fabsf(r - o);
            if (err > EPS_CONV2D) {
                printf("\t[FAIL] %s | pixel[%zu][%zu] ref=%f opt=%f\n",
                       name, i, j, r, o);
                return 1;
            }
        }
    }
    printf("\t[OK] %s\n", name);
    return 0;
}