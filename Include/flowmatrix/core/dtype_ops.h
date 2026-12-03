/**
 * Dtype operation table for FlowMatrix. For each Dtype, bundles the
 * get/set accessors that interpret the raw void* data as that element
 * type, plus the per-element byte size. Callers look up the entry by
 * t->dtype and dispatch through the function pointers; concrete type
 * casts live in dtype_ops.c.
 *
 */

#ifndef CORE_DTYPE_OPS_H
#define CORE_DTYPE_OPS_H

#include "Include/flowmatrix/core/tensor.h"
#include "Include/flowmatrix/core/dtype.h"
typedef struct
{
    float (*get)(const Tensor *, int);
    void  (*set)(Tensor *, int, float);
    int size;
} DtypeOps;

extern const DtypeOps dtype_ops[];
#endif
