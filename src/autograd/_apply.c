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

#include "flowmatrix/autograd/_apply.h"
#include "flowmatrix/autograd/function.h"
#include "flowmatrix/core/dtype_ops.h"
void _accum_apply(BaseNode *self,
                  const float *grad_outputs,
                  int nums,
                  float **grad_inputs)
{
    if (!self || !grad_outputs) return;

    AccumulateGrad *cself = (AccumulateGrad *)self;
    Tensor *target = cself->target;

    if (target == NULL || target->autograd_meta == NULL) return;

    AutogradMeta *m = (AutogradMeta *)target->autograd_meta;
    if (m->grad == NULL) return;

    for (int i = 0; i < target->nums; i++)
    {
        m->grad[i] += grad_outputs[i];
    }

    if (grad_inputs != NULL) *grad_inputs = NULL;
}


void _add_apply(BaseNode *self,
                const float *grad_outputs,
                int nums,
                float **grad_inputs)
{
    GradNode *node = (GradNode *)self;
    if (!node || !grad_outputs || !grad_inputs) return;

    for (int e = 0; e < node->n_edge; e++)
    {
        float *dst = grad_inputs[e];
        for (int i = 0; i < nums; i++)
        {
            dst[i] =1.0 * grad_outputs[i];
        }
    }
}


static void _mul_apply(BaseNode *self,
                       const float *grad_outputs,
                       int nums,
                       float **grad_inputs)
{
    GradNode *node = (GradNode *)self;
    if (!node || !grad_outputs || !grad_inputs) return;

    for (int k = 0; k < node->n_edge; k++)
    {
        Tensor *other = node->saved[k];
        float *g_in = grad_inputs[k];

        for (int i = 0; i < nums; i++)
        {
            float v = dtype_ops[other->dtype].get(other, i);
            g_in[i] = grad_outputs[i] * v;
        }
    }
}
