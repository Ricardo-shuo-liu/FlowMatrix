#include "flowmatrix/autograd/_apply.h"
#include "flowmatrix/autograd/function.h"

void _accum_apply(BaseNode *self,
                  const float *grad_outputs,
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
