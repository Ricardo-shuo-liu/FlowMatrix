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
    int *strides;
    long offset;
    int *refcount;
    int is_view;
    int     ndim;
    long     nums;
    void *autograd_meta;
   
};

typedef enum {
    IDX_INT,
    IDX_SLICE
} IndexKind;

typedef struct {
    IndexKind kind;
    int ival;
    int start;
    int stop;
    int step;
} DimIndex;


Tensor *_new_tensor(int *shape,Dtype dtype, int ndim,int is_view);
float _getitem(Tensor *,const int *);
Tensor* _getView(Tensor *t, const DimIndex *indices, int n_indices);
void _setitem(Tensor *,const int *,float);
void _destory_tensor(Tensor *t);
Dtype _promote_dtype(const Tensor **, int );
#endif
