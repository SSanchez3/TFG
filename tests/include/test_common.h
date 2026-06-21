#pragma once
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define EPS_DOT 1e-3f
#define EPS_MATMUL 1e-2f
#define EPS_TRIAD 1e-5f

static inline int equal(float ref, float opt, float eps) {
    if ((fabsf(ref - opt) / fabsf(ref)) > eps) {
        return 1;
    }
    return 0;
}