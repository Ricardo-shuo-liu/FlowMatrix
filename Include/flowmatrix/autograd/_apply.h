#ifndef AUTOGRAD_APPLY_H
#define AUTOGRAD_APPLY_H
#include "flowmatrix/autograd/autograd_meta.h"

void _accum_apply(BaseNode *self,const float *grad_outputs, 
                    float **grad_inputs);

#endif