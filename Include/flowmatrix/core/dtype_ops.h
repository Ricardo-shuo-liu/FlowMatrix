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
 * Dtype operation table for FlowMatrix. For each Dtype, bundles the
 * get/set accessors that interpret the raw void* data as that element
 * type, plus the per-element byte size. Callers look up the entry by
 * t->dtype and dispatch through the function pointers; concrete type
 * casts live in dtype_ops.c.
 *
 */

#ifndef CORE_DTYPE_OPS_H
#define CORE_DTYPE_OPS_H
#include "flowmatrix/core/dtype.h"
#include "flowmatrix/core/tensor.h"
typedef struct
{
    float (*get)(const Tensor *, long);
    void  (*set)(Tensor *, long, float);
    int size;
} DtypeOps;

extern const DtypeOps dtype_ops[];
#endif
