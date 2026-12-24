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


#include "flowmatrix/autograd/backward/add_apply.h"
#include "flowmatrix/autograd/function.h"
#include "flowmatrix/core/dtype_ops.h"


void _add_apply(BaseNode *self,
                const float *grad_outputs,
                int nums,// inputs nums
                float **grad_inputs)
{
    GradNode *node = (GradNode *)self;

    if (!node || !grad_outputs || !grad_inputs)
        return;

    for (int e = 0; e < node->n_edge; e++)
    {
        Edge *edge = node->_edge[e];

        if (!edge ||
            !edge->viewplan ||
            !grad_inputs[e])
        {
            continue;
        }

        float *dst = grad_inputs[e];

        float *tmp = malloc(sizeof(float) * nums);
        if (!tmp)
            continue;

        for (int i = 0; i < nums; i++)
        {
            tmp[i] = 1.0 * grad_outputs[i];
        }

        phi_reduce_grad(
            edge->viewplan,
            tmp,
            dst,
            nums
        );

        free(tmp);
    }
}
