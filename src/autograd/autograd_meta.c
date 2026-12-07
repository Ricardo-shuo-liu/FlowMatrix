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
        double *grads = (double *)calloc(t->nums, sizeof(double));
        if (grads == NULL) { free(_meta); return; }
        _meta->grad = grads;
    }
    else
    {
        _meta->grad = NULL;
    }
    t->autograd_meta = _meta;

}

