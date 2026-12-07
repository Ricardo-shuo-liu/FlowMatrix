/**
 * Autograd computational-graph node types. The engine only calls
 * node->apply(...) through the common BaseNode interface; concrete
 * node types (GradNode / AccumulateGrad) are hidden behind it.
 */
#ifndef AUTOGRAD_FUNCTION_H
#define AUTOGRAD_FUNCTION_H

#include "flowmatrix/autograd/autograd_meta.h"

typedef struct BaseNode BaseNode;

struct BaseNode
{
    void (*_apply)(BaseNode *self,
                  const float *grad_outputs,
                  float **grad_inputs);
    void (*_destroy)(BaseNode *self);
};

typedef struct
{
    BaseNode *grad_node;   
    int output_nr;
} Edge;

typedef struct
{
    BaseNode basenode;
    Edge **_edge;
    int n_edge;
    Tensor **saved;
    int n_saved;
} GradNode;

typedef struct
{
    BaseNode basenode;
    Tensor *target;
} AccumulateGrad;

GradNode *_create_gradnode(void (*apply)(BaseNode *self,
                                         const float *grad_outputs,
                                         float **grad_inputs),
                           Edge **edges, int n_edge,
                           Tensor **saved, int n_saved);

AccumulateGrad *_create_accumulate(void (*apply)(BaseNode *self,
                                                 const float *grad_outputs,
                                                 float **grad_inputs),
                                   Tensor *target);

void _destory_node(BaseNode *node);
void _destory_AutoGradMeta(AutogradMeta*);
Edge *_create_edge(BaseNode *grad_node, int output_nr);
void  _destory_edge(Edge *e);

#endif
