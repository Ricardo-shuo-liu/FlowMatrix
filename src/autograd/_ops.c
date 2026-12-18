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


#include "flowmatrix/autograd/_ops.h"
#include "flowmatrix/autograd/function.h"
#include "flowmatrix/autograd/_apply.h"
#include "flowmatrix/core/dtype_ops.h"
#include "flowmatrix/phi/broadcast.h"


Tensor *_add(const Tensor *tensorA, const Tensor *tensorB)
{
    BroadcastPlan *plan = phi_infer_broadcast_plan(tensorA, tensorB);
    if (!plan)
        return NULL;

    const Tensor *inputs[] = {tensorA, tensorB};
    int n_input = 2;
    Dtype dtype = _promote_dtype(inputs, n_input);
    int _need_grad = _any_requires_grad(inputs, n_input);

    Tensor *result = _new_tensor(plan->outShape, dtype, plan->outNdim, 0);
    
    if (result == NULL)
    {
        _free_broadcast_plan(plan);
        return NULL;
    }

    result->offset = 0;
    int *out_coord = NULL;
    int ret;

    while ((ret = phi_coord_next(plan, &out_coord)) == 0)
    {
        long ia = _phi_broadcast_map_single(plan, tensorA, out_coord, 1);
        long ib = _phi_broadcast_map_single(plan, tensorB, out_coord, 0);
        double va = dtype_ops[tensorA->dtype].get(tensorA, ia);
        double vb = dtype_ops[tensorB->dtype].get(tensorB, ib);
        double sum = va + vb;

        long idx_c = 0;
        for (int d = 0; d < plan->outNdim; d++)
        {
            idx_c += out_coord[d] * result->strides[d];
        }
        dtype_ops[result->dtype].set(result, idx_c, sum);
    }
    free(out_coord);

    Edge *edges[2] = {NULL, NULL};
    int n_edge = 0;
    for (int i = 0; i < n_input; i++)
    {
        const Tensor *in = inputs[i];
        AutogradMeta *meta = (AutogradMeta *)in->autograd_meta;
        if (meta != NULL && meta->requires_grad)
        {
            edges[n_edge++] = _create_edge(meta->grad_node, 0);
        }
    }

    GradNode *_add_node = _create_gradnode(_add_apply, edges, n_edge, plan, 0);
    
    _new_AutogradMeta(result, (BaseNode *)_add_node, 0, _need_grad);
    
    _free_broadcast_plan(plan);
    return result;
}



Tensor *_mul(const Tensor *tensorA, 
            const Tensor *tensorB)
{
    if(tensorA->nums != tensorB->nums || tensorA->ndim != tensorB->ndim) 
        return NULL;

    int ndim = tensorA->ndim;

    for(int i = 0;i<ndim;i++)
        if(tensorA->shape[i]!=tensorB->shape[i]) return NULL;
    
    long nums = tensorA->nums;
    
    const Tensor *inputs[] = {tensorA, tensorB};
    int n_input = 2;
    Dtype dtype = _promote_dtype(inputs, n_input);
    int _need_grad = _any_requires_grad(inputs, n_input);

    Tensor *result = _new_tensor(tensorA->shape,dtype,tensorA->ndim,0);
    
    if (result == NULL)
        return NULL;
    for (int i = 0; i < nums; i++)
    {
        double va = dtype_ops[tensorA->dtype].get(tensorA, i);
        double vb = dtype_ops[tensorB->dtype].get(tensorB, i);
        double mul = va * vb;
        dtype_ops[result->dtype].set(result, i, mul);
    }
    result->offset = 0 ;
    if (!_need_grad)
    {
        return result;
    } 
    Edge *edges[2]={NULL, NULL};
    int n_edge = 0;
    Tensor **saveds = malloc(sizeof(Tensor*) * 2);
    if (!saveds)
    {
        _destory_tensor(result);
        return NULL;
    }
    for (int i = 0; i < n_input; i++)
    {
        const Tensor *in = inputs[i];
        AutogradMeta *meta = (AutogradMeta *)in->autograd_meta;
        if (meta != NULL && meta->requires_grad)
        {
            edges[n_edge] = _create_edge(meta->grad_node,0);
            saveds[n_edge] = inputs[2 - ++n_edge]; 
        }
    }
    GradNode *_mul_node = _create_gradnode(_mul_apply, edges, n_edge, saveds, n_edge);
    _new_AutogradMeta(result,(BaseNode *)_mul_node,0,_need_grad);



    return result;  
}


Tensor *_manual(const Tensor *tensorA, const Tensor *tensorB)
{
 // NOTE:this now isn't support 
}
