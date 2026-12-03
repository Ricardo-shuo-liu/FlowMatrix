#include "Include/flowmatrix/core/tensor.h"
#include <stdlib.h>

static int _count_nums(const int *shape, int ndim)
{
    int n = 1;
    for (int i = 0; i < ndim; i++) n *= shape[i];
    return n;
}
Tensor *_create_tensor(void *data, int *shape, Dtype dtype, int ndim)
{
    Tensor *t = malloc(sizeof(Tensor));
    t->data = data;       
    t->shape = shape;
    t->dtype = dtype;
    t->ndim = ndim;
    t->nums = _count_nums(shape, ndim);   
    t->autograd_meta = NULL;
    return t;
}


void _destory_tensor(Tensor *Tensor)
{
    free(Tensor);

}