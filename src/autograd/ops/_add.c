#include "flowmatrix/autograd/ops/_add.h"
#include "flowmatrix/autograd/autograd_meta.h"

Tensor *_add(const Tensor *tensorA, 
            const Tensor *tensorB)
{
    if(tensorA->nums != tensorB || tensorA->ndim != tensorB->ndim) return;

    int ndim = tensorA->ndim;

    for(int i = 0;i<ndim;i++)
        if(tensorA->shape[i]!=tensorB->shape[i]) return;
    int nums = tensorA->nums;
    Dtype dtype = _choose_dtype(tensorA,tensorB);    
    Tensor *result = _new_tensor(tensorA->shape,dtype,tensorA->ndim);
    
    _new_AutogradMeta(result,,0,)
    for(int i = 0;i<nums;i++)
    {
    }

}