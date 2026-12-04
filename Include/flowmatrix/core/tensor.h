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
Tensor *_init_tensor_space(int *shape, Dtype dtype, int ndim);
Tensor *_create_tensor(int *shape, Dtype dtype, int ndim,const void *src);
float _getitem(Tensor *,const int *);
void _setitem(Tensor *,const int *,float);
void    _destory_tensor(Tensor *t);

#endif
