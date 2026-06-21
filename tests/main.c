#include <stdio.h>
#include <stdlib.h>

#define DEFAULT 1024

int test_dot(size_t n);
int test_matmul(size_t n);
int test_triad(size_t n);
int test_conv2d(size_t rows, size_t cols);

int main(int argc, char* argv[]) {
    int fails = 0;

    //size_t range[] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,32,64,128,256,512,1024,2048,4096};
    size_t range[] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,32,64,128};
    size_t size = sizeof(range) / sizeof(range[0]);

    printf("Test Dot\n");
    for (size_t i = 0; i < size; i++) {
        fails += test_dot(range[i]);
    }

    printf("Test MatMul\n");
    for (size_t i = 0; i < size; i++) {
        fails += test_matmul(range[i]);
    }

    printf("Test Triad\n");
    for (size_t i = 0; i < size; i++) {
        fails += test_triad(range[i]);
    }

    /* Conv2D requiere al menos 3x3 para tener pixeles interiores */
    printf("Test Conv2D\n");
    for (size_t i = 0; i < size; i++) {
        if (range[i] < 3) continue;
        fails += test_conv2d(range[i], range[i]);
    }

    printf("\n====================\n");
    if (fails == 0) {
        printf("ALL TESTS PASSED\n");
        return 0;
    } else {
        printf("FAILED TESTS: %d\n", fails);
        return 1;
    }
}