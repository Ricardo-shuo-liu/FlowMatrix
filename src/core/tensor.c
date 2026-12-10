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

static long _count_nums(const int *shape, int ndim)
{
    long n = 1;
    for (int i = 0; i < ndim; i++)
        n *= shape[i];
    return n;
}


Tensor *_new_tensor(int *shape, Dtype dtype, int ndim,int is_view)
{
    if (!shape || ndim <= 0) return NULL;

    Tensor *t = malloc(sizeof(Tensor));
    if (!t) return NULL;

    t->shape = malloc(sizeof(int) * ndim);
    if (!t->shape) { free(t); return NULL; }

    for (int i = 0; i < ndim; i++) t->shape[i] = shape[i];

    t->dtype = dtype;
    t->ndim  = ndim;
    t->is_view = is_view;
    t->strides = (int *)malloc(ndim * sizeof(int));
    if(!t->strides)
    {
        free(t->shape);
        free(t);
        return NULL;
    }
    t->strides[ndim - 1] = 1;
    for (int i = ndim - 2; i >= 0; --i)
    {
        t->strides[i] = t->strides[i + 1] * t->shape[i + 1];
    }
    t->nums  = _count_nums(shape, ndim);
    t->offset = 0;
    t->autograd_meta = NULL;
    if(is_view == 0)
    {
        t->refcount = (int *)malloc(1 * sizeof(int));
        if(!t->refcount)
        {
            free(t->strides);
            free(t->shape);
            free(t);
            return NULL;
        } 
        *t->refcount = 1;

        t->data = malloc((size_t)t->nums * dtype_ops[dtype].size);
        if (!t->data)
        {
            free(t->refcount);
            free(t->strides);
            free(t->shape);
            free(t);
            return NULL;
        } 
    }
    else
    {
        t->refcount = NULL;
        t->data =NULL;
    }
    return t;
}

float _getitem(Tensor *t, const int *coord)
{
    if (!t || !coord) return 0.0f;
    long idx = t->offset;

    for (int d = 0; d < t->ndim; d++)
    {
        if(coord[d] < 0 || coord[d] >= t->shape[d])
            return 0.0f;
        idx += (long)coord[d] * t->strides[d];
    }
    return dtype_ops[t->dtype].get(t, idx);
}

void _setitem(Tensor *t, const int *coord, float val)
{
    if (!t || !coord) return;
    long idx = t->offset;
    for (int d = 0; d < t->ndim; d++)
    {
        if (coord[d] < 0 || coord[d] >= t->shape[d])
            return;
        idx += (long)coord[d] * t->strides[d];
    }
    dtype_ops[t->dtype].set(t, idx, val);
}



void _destory_tensor(Tensor *tensor)
{
    if (!tensor)
        return;

    if (tensor->refcount)
    {
        int new_count = --*tensor->refcount;

        if (new_count == 0)
        {
            free(tensor->data);
            free(tensor->refcount);
        }
    }

    free(tensor->shape);
    free(tensor->strides);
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


Tensor *_getView(Tensor *t,
                 const DimIndex *indices,
                 int n_indices)
{
    if (!t || !indices || n_indices <= 0)
        return NULL;

    if (n_indices != t->ndim)
        return NULL;

    int new_ndim = 0;

    int *new_shape = malloc(sizeof(int) * n_indices);
    int *new_strides = malloc(sizeof(int) * n_indices);

    if (!new_shape || !new_strides)
    {
        free(new_shape);
        free(new_strides);
        return NULL;
    }

    long offset = t->offset;
    for (int i = 0; i < n_indices; i++)
    {
        const DimIndex *idx = &indices[i];
        int orig_len = t->shape[i];
        int orig_stride = t->strides[i];

        if (idx->kind == IDX_INT)
        {
            int pos = idx->ival;

            if (pos < 0 || pos >= orig_len)
            {
                free(new_shape);
                free(new_strides);
                return NULL;
            }
            offset += (long)pos * orig_stride;
        }
        else if (idx->kind == IDX_SLICE)
        {
            int start = idx->start;
            int stop = idx->stop;
            int step = idx->step;

            if (step == 0)
            {
                free(new_shape);
                free(new_strides);
                return NULL;
            }
            int slice_len;
            if (step > 0)
            {
                if (start < 0 || start >= orig_len ||
                    stop < 0 || stop > orig_len)
                {
                    free(new_shape);
                    free(new_strides);
                    return NULL;
                }
                if (stop <= start)
                {
                    slice_len = 0;
                }
                else
                {
                    slice_len = (stop - start + step - 1) / step;
                }
                
                offset += (long)start * orig_stride;
                new_strides[new_ndim] = orig_stride * step;
            }
            else
            {
                if (start < 0 || start >= orig_len ||
                    stop < -1 || stop >= orig_len)
                {
                    free(new_shape);
                    free(new_strides);
                    return NULL;
                }
                if (start <= stop)
                {
                    slice_len = 0;
                }
                else
                {
                    slice_len = (start - stop - 1) / (-step) + 1;
                }

                offset += (long)start * orig_stride;
                new_strides[new_ndim] = orig_stride * step;
            }
            if (slice_len <= 0)
            {
                free(new_shape);
                free(new_strides);
                return NULL;
            }
            new_shape[new_ndim] = slice_len;
            new_ndim++;
        }
        else
        {
            free(new_shape);
            free(new_strides);
            return NULL;
        }

    }

    if (new_ndim == 0)
    {
        free(new_shape);
        free(new_strides);
        return NULL;
    }

    Tensor *view = _new_tensor(new_shape, t->dtype, new_ndim, 1);
    if (!view)
    {
        free(new_shape);
        free(new_strides);
        return NULL;
    }
    view->data = t->data;
    view->refcount = t->refcount;
    (*t->refcount)++;
    view->offset = offset;

    for (int i = 0; i < new_ndim; i++)
    {
        view->strides[i] = new_strides[i];
    }

    free(new_shape);
    free(new_strides);

    return view;
}
