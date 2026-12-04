#include "flowmatrix/core/dtype_ops.h"
#include<stdint.h>

static float f32_get(const Tensor *t, int i) {
    return ((float *)t->data)[i];
}

static void f32_set(Tensor *t, int i, float v) {
    ((float *)t->data)[i] = v;
}

static float f64_get(const Tensor *t, int i) {
    return (float)((double *)t->data)[i];
}

static void f64_set(Tensor *t, int i, float v) {
    ((double *)t->data)[i] = v;
}

static float i32_get(const Tensor *t, int i) {
    return (float)((int32_t *)t->data)[i];
}

static void i32_set(Tensor *t, int i, float v) {
    ((int32_t *)t->data)[i] = (int32_t)v;
}

static float i64_get(const Tensor *t, int i) {
    return (float)((int64_t *)t->data)[i];
}

static void i64_set(Tensor *t, int i, float v) {
    ((int64_t *)t->data)[i] = (int64_t)v;
}

const DtypeOps dtype_ops[] = {
    [FLOAT32] = { f32_get, f32_set, 4 },
    [FLOAT64] = { f64_get, f64_set, 8 },
    [INT32]   = { i32_get, i32_set, 4 },
    [INT64]   = { i64_get, i64_set, 8 },
};
