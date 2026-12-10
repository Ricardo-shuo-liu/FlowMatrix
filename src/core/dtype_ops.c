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

#include "flowmatrix/core/dtype_ops.h"
#include<stdint.h>

static float f32_get(const Tensor *t, long i)
{
    return ((float *)t->data)[i];
}

static void f32_set(Tensor *t, long i, float v)
{
    ((float *)t->data)[i] = v;
}

static float f64_get(const Tensor *t, long i) 
{
    return (float)((double *)t->data)[i];
}

static void f64_set(Tensor *t, long i, float v) 
{
    ((double *)t->data)[i] = v;
}

static float i32_get(const Tensor *t, long i) 
{
    return (float)((int32_t *)t->data)[i];
}

static void i32_set(Tensor *t, long i, float v) 
{
    ((int32_t *)t->data)[i] = (int32_t)v;
}

static float i64_get(const Tensor *t, long i) 
{
    return (float)((int64_t *)t->data)[i];
}

static void i64_set(Tensor *t, long i, float v) 
{
    ((int64_t *)t->data)[i] = (int64_t)v;
}

const DtypeOps dtype_ops[] = {
    [FLOAT32] = { f32_get, f32_set, 4 },
    [FLOAT64] = { f64_get, f64_set, 8 },
    [INT32]   = { i32_get, i32_set, 4 },
    [INT64]   = { i64_get, i64_set, 8 },
};
