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

 

#include "flowmatrix/phi/infermeta.h"
#include <stdlib.h>

static void _free_partial_plan(BroadcastPlan *plan)
{
    if (!plan)
        return;

    free(plan->outShape);
    free(plan->_aMap);
    free(plan->_bMap);
    free(plan->_aBroadcast);
    free(plan->_bBroadcast);
    free(plan->_aReduce);
    free(plan->_bReduce);
    free(plan);
}

BroadcastPlan *_mallocPlan(int outNdim,
                           int reduce_a_len,
                           int reduce_b_len)
{
    if (outNdim <= 0)
        return NULL;

    BroadcastPlan *plan = (BroadcastPlan *)malloc(sizeof(BroadcastPlan));
    if (!plan)
        return NULL;

    memset(plan, 0, sizeof(*plan));

    plan->outShape = (int *)malloc(sizeof(int) * outNdim);
    if (!plan->outShape)
    {
        _free_partial_plan(plan);
        return NULL;
    }

    plan->_aMap = (int *)malloc(sizeof(int) * outNdim);
    if (!plan->_aMap)
    {
        _free_partial_plan(plan);
        return NULL;
    }

    plan->_bMap = (int *)malloc(sizeof(int) * outNdim);
    if (!plan->_bMap)
    {
        _free_partial_plan(plan);
        return NULL;
    }

    plan->_aBroadcast = (int *)malloc(sizeof(int) * outNdim);
    if (!plan->_aBroadcast) 
    {
        _free_partial_plan(plan);
        return NULL;
    }

    plan->_bBroadcast = (int *)malloc(sizeof(int) * outNdim);
    if (!plan->_bBroadcast) 
    {
        _free_partial_plan(plan);
        return NULL;
    }

    if (reduce_a_len > 0) 
    {
        plan->_aReduce = (int *)malloc(sizeof(int) * reduce_a_len);
        if (!plan->_aReduce) 
        {
            _free_partial_plan(plan);
            return NULL;
        }
    }

    if (reduce_b_len > 0) 
    {
        plan->_bReduce = (int *)malloc(sizeof(int) * reduce_b_len);
        if (!plan->_bReduce) 
        {
            _free_partial_plan(plan);
            return NULL;
        }
    }

    plan->outNdim = outNdim;
    plan->_aReduceLen = reduce_a_len;
    plan->_bReduceLen = reduce_b_len;
    return plan;
}

void _free_broadcast_plan(BroadcastPlan *plan)
{
    if (!plan)
        return;

    free(plan->outShape);
    free(plan->_aMap);
    free(plan->_bMap);
    free(plan->_aBroadcast);
    free(plan->_bBroadcast);
    free(plan->_aReduce);
    free(plan->_bReduce);

    plan->outShape = NULL;
    plan->_aMap = NULL;
    plan->_bMap = NULL;
    plan->_aBroadcast = NULL;
    plan->_bBroadcast = NULL;
    plan->_aReduce = NULL;
    plan->_bReduce = NULL;

    free(plan);
}

static int _valid_shape(const int *shape_a,
                         int ndim_a,
                         const int *shape_b,
                         int ndim_b)
{
    if (!shape_a || !shape_b)
        return 0;

    if (ndim_a < 0 || ndim_b < 0)
        return 0;

    for (int i = 0; i < ndim_a; i++) {
        if (shape_a[i] <= 0)
            return 0;
    }

    for (int i = 0; i < ndim_b; i++) {
        if (shape_b[i] <= 0)
            return 0;
    }

    return 1;
}


int _can_broadcast(const int *shape_a,
                    int ndim_a,
                    const int *shape_b,
                    int ndim_b)
{
    if (!_valid_shape(shape_a,ndim_a,shape_b,ndim_b)) 
    {
        return 0;
    }

   int out_ndim = ndim_a > ndim_b ? ndim_a : ndim_b;

   for (int d = 0; d < out_ndim; d++) 
    {
        int a_dim = 1;
        int b_dim = 1;

        int a_index = d + ndim_a - out_ndim;
        int b_index = d + ndim_b - out_ndim;

        if (a_index >= 0)
            a_dim = shape_a[a_index];

        if (b_index >= 0)
            b_dim = shape_b[b_index];

        if (a_dim != b_dim && a_dim != 1 && b_dim != 1)
            return 0;
    }

    return 1;
}



BroadcastPlan* _phi_make_broadcast_plan(const int *shape_a,
                                         int ndim_a,
                                         const int *shape_b,
                                         int ndim_b)
{
    if (!_can_broadcast(shape_a, ndim_a, shape_b, ndim_b))
    {
        return NULL;
    }

    int out_ndim = ndim_a > ndim_b ? ndim_a : ndim_b;

    int temp_a_reduce[out_ndim];
    int temp_b_reduce[out_ndim];
    int reduce_a_len = 0;
    int reduce_b_len = 0;

    for (int d = 0; d < out_ndim; d++)
    {
        int a_dim = 1;
        int b_dim = 1;
        int a_index = d + ndim_a - out_ndim;
        int b_index = d + ndim_b - out_ndim;

        if (a_index >= 0)
            a_dim = shape_a[a_index];
        if (b_index >= 0)
            b_dim = shape_b[b_index];

        int out_dim = a_dim > b_dim ? a_dim : b_dim;

        if (a_dim == 1 && out_dim != 1)
        {
            temp_a_reduce[reduce_a_len++] = d;
        }
        
        if (b_dim == 1 && out_dim != 1)
        {
            temp_b_reduce[reduce_b_len++] = d;
        }
    }

    BroadcastPlan *plan = _mallocPlan(out_ndim, reduce_a_len, reduce_b_len);
    if (!plan)
        return NULL;

    plan->_aNdim = ndim_a;
    plan->_bNdim = ndim_b;
    plan->_aReduceLen = reduce_a_len;
    plan->_bReduceLen = reduce_b_len;


    for (int d = 0; d < out_ndim; d++)
    {
        int a_dim = 1;
        int b_dim = 1;
        int a_index = d + ndim_a - out_ndim;
        int b_index = d + ndim_b - out_ndim;

        plan->_aMap[d] = -1;
        plan->_bMap[d] = -1;
        plan->_aBroadcast[d] = 0;
        plan->_bBroadcast[d] = 0;

        if (a_index >= 0)
        {
            a_dim = shape_a[a_index];
            plan->_aMap[d] = a_index;
        }
        if (b_index >= 0)
        {
            b_dim = shape_b[b_index];
            plan->_bMap[d] = b_index;
        }

        int out_dim = a_dim > b_dim ? a_dim : b_dim;
        plan->outShape[d] = out_dim;

        if (a_dim == 1 && out_dim != 1)
            plan->_aBroadcast[d] = 1;
        if (b_dim == 1 && out_dim != 1)
            plan->_bBroadcast[d] = 1;
    }


    for (int i = 0; i < reduce_a_len; i++)
    {
        plan->_aReduce[i] = temp_a_reduce[i];
    }
    for (int i = 0; i < reduce_b_len; i++)
    {
        plan->_bReduce[i] = temp_b_reduce[i];
    }

    return plan;
}

BroadcastPlan* _phi_infer_broadcast_plan(const Tensor *a, const Tensor *b)
{
    if (!a || !b)
        return NULL;
    return _phi_make_broadcast_plan(a->shape, a->ndim,
                                    b->shape, b->ndim);
}
