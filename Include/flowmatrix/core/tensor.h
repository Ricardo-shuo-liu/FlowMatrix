/**
 * Core tensor structure: forward data only.
 * Gradient metadata lives in autograd/autograd_meta.h and is reached
 * through the opaque autograd_meta pointer.
 */

#ifndef CORE_TENSOR_H
#define CORE_TENSOR_H

#include "flowmatrix/core/dtype.h"
typedef struct Tensor Tensor;

struct Tensor
{
    void   *data;
    int    *shape;
    Dtype   dtype;
    int     ndim;
    int     nums;
    void *autograd_meta;
};

Tensor *_create_tensor(void *data, int *shape, Dtype dtype, int ndim);
void    _destory_tensor(Tensor *t);

#endif
