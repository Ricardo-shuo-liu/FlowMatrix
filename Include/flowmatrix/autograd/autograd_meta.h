/**
 * Autograd metadata attached to a Tensor: gradient, creator node,
 * and requires_grad flag. Reached via Tensor.autograd_meta.
 */
#ifndef AUTOGRAD_META_H
#define AUTOGRAD_META_H
#include "flowmatrix/core/tensor.h"
#include <stdlib.h>

typedef struct BaseNode BaseNode;   
typedef struct
{
    float     *grad;         
    BaseNode  *grad_node;
    int output_nr;
    int  requires_grad;

} AutogradMeta;

void _new_AutogradMeta(Tensor *,BaseNode *,int,int);

#endif

