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
Tensor *_new_tensor(int *shape, Dtype dtype, int ndim);
float _getitem(Tensor *,const int *);
void _setitem(Tensor *,const int *,float);
void _destory_tensor(Tensor *t);
Dtype _choose_dtype(Tensor*,Tensor*);
int _choose_request_grad(Tensor*,Tensor*);
#endif
