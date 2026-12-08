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

#include "flowmatrix/autograd/autograd_meta.h"


void _new_AutogradMeta(Tensor *t,
                        BaseNode *basenode,
                        int output_nr,
                        int requires_grad)
{
    if(t==NULL || basenode ==NULL || output_nr < 0 ) return;
    if(!(requires_grad==1 || requires_grad ==0)) return;
    
    AutogradMeta *_meta = (AutogradMeta *)malloc(sizeof(AutogradMeta)) ;

    if(_meta == NULL) return;

    _meta->grad_node = basenode;
    _meta->output_nr = output_nr;
    _meta->requires_grad = requires_grad;
    if(requires_grad==1)
    {
        float *grads = (float *)calloc(t->nums, sizeof(float));
        if (grads == NULL) { free(_meta); return; }
        _meta->grad = grads;
    }
    else
    {
        _meta->grad = NULL;
    }
    t->autograd_meta = _meta;

}

int _any_requires_grad(const Tensor **ts, int n)
{
    if (ts == NULL || n <= 0)
        return 0;

    for (int i = 0; i < n; i++)
    {
        const Tensor *t = ts[i];
        if (t == NULL)
            continue;

        AutogradMeta *meta = (AutogradMeta *)t->autograd_meta;
        if (meta != NULL && meta->requires_grad == 1)
        {
            return 1;
        }
    }
    return 0;
}