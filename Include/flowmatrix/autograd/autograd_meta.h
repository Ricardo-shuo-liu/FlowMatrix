/**
 * Autograd metadata attached to a Tensor: gradient, creator node,
 * and requires_grad flag. Reached via Tensor.autograd_meta.
 */
#ifndef AUTOGRAD_META_H
#define AUTOGRAD_META_H


typedef struct BaseNode BaseNode;   

typedef struct
{
    float     *grad;         
    BaseNode  *grad_node;
    int output_nr;
    int  requires_grad;

} AutogradMeta;

#endif

