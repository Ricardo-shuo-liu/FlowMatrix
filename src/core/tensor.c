/**
 *  Copyright [2026] [shuo liu]
 *Licensed under the Apache License, Version 2.0 (the "License");
 *you may not use this file except in compliance with the License.
 *You may obtain a copy of the License at
 *[http://www.apache.org/licenses/LICENSE-2.0](http://www.apache.org/licenses/LICENSE-2.0)
 *Unless required by applicable law or agreed to in writing, software
 *distributed under the License is distributed on an "AS IS" BASIS,
 *WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *See the License for the specific language governing permissions and
 *limitations under the License.
 */

#include "flowmatrix/core/tensor.h"
#include "flowmatrix/core/dtype_ops.h"
#include "flowmatrix/autograd/autograd_meta.h"
#include <stdlib.h>
#include <string.h>

static int _count_nums(const int *shape, int ndim)
{
    int n = 1;
    for (int i = 0; i < ndim; i++) n *= shape[i];
    return n;
}

Tensor *_new_tensor(int *shape, Dtype dtype, int ndim)
{
    if (!shape || ndim <= 0) return NULL;

    Tensor *t = malloc(sizeof(Tensor));
    if (!t) return NULL;

    t->shape = malloc(sizeof(int) * ndim);
    if (!t->shape) { free(t); return NULL; }

    for (int i = 0; i < ndim; i++) t->shape[i] = shape[i];

    t->dtype = dtype;
    t->ndim  = ndim;
    t->nums  = _count_nums(shape, ndim);

    t->data = malloc((size_t)t->nums * dtype_ops[dtype].size);
    if (!t->data) {
        free(t->shape);
        free(t);
        return NULL;
    }

    t->autograd_meta = NULL;
    return t;
}

float _getitem(Tensor *t,const int *coord)
{
    if (!t || !coord) return 0.0f;
    int index = 0;
    int stride = 1;
    for (int d = t->ndim - 1; d >= 0; d--) {
        index += coord[d] * stride;
        stride *= t->shape[d];
    }
    if (index < 0 || index >= t->nums) return 0.0f;

    return dtype_ops[t->dtype].get(t, index);
}
void _setitem(Tensor *t,const int *coord,float data)
{
    if (!t || !coord) return;
    int index = 0;
    int stride = 1;
    for (int d = t->ndim - 1; d >= 0; d--) {
        index += coord[d] * stride;
        stride *= t->shape[d];
    }
    if (index < 0 || index >= t->nums) return;

    dtype_ops[t->dtype].set(t, index, data);
}


void _destory_tensor(Tensor *tensor)
{
    if (!tensor) return;
    free(tensor->data);
    free(tensor->shape);
    free(tensor);
}

Dtype _promote_dtype(const Tensor **ts, int n)
{
    if (ts == NULL || n <= 0)
        return INT32;

    Dtype res = ts[0]->dtype;

    for (int i = 1; i < n; i++)
    {
        Dtype dt = ts[i]->dtype;
        if (dt == FLOAT64 || res == FLOAT64)
        {
            res = FLOAT64;
        }
        else if (dt == FLOAT32 || res == FLOAT32)
        {
            res = FLOAT32;
        }
        else if (dt == INT64 || res == INT64)
        {
            res = INT64;
        }
        else
        {
            res = INT32;
        }
    }
    return res;
}
