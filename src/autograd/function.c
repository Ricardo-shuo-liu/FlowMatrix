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

#include "flowmatrix/autograd/function.h"
#include <stdlib.h>


static void _grad_destroy(BaseNode *self)
{
    GradNode *node = (GradNode *)self;
    for(int i = 0; i < node->n_edge;i++)
        _destory_edge(node->_edge[i]);
    free(node->_edge);
    if(node->saved!=NULL)  free(node->saved);
    free(node);
}

static void _acc_destroy(BaseNode *self)
{
    AccumulateGrad *node = (AccumulateGrad *)self;
    free(node);
}

GradNode *_create_gradnode(void (*apply)(BaseNode *self,
                          const float *grad_outputs,
                          int nums,
                          float **grad_inputs),
                          Edge **edges, int n_edge,
                          Tensor **saved, int n_saved)
{
    if (n_edge < 1 || n_saved < 0 || edges == NULL)
        return NULL;

    GradNode *Node = (GradNode *)malloc(sizeof(GradNode));
    if (Node == NULL) return NULL;

    Node->basenode._apply = apply;
    Node->basenode._destroy = _grad_destroy;
    Node->n_edge = n_edge;
    Node->n_saved = n_saved;
    Node->_edge = edges;
    Node->saved = saved;
    return Node;
}

AccumulateGrad *_create_accumulate(void (*apply)(BaseNode *self,
                                                 const float *grad_outputs,
                                                 int nums,
                                                 float **grad_inputs),
                                   Tensor *target)
{
    AccumulateGrad *Node = (AccumulateGrad*)malloc(sizeof(AccumulateGrad));
    if (Node== NULL) return NULL;
    Node->basenode._apply = apply;
    Node->basenode._destroy = _acc_destroy;
    Node->target = target;

    return Node;
}

void _destory_node(BaseNode *node)
{
    if(node==NULL) return;
    node->_destroy(node);
}

Edge *_create_edge(BaseNode *grad_node, int output_nr)
{
    if (output_nr < 0)
        return NULL;

    Edge *edge = (Edge *)malloc(sizeof(Edge));
    if (edge == NULL) return NULL;

    edge->output_nr = output_nr;
    edge->grad_node = grad_node;
    return edge;
}


void _destory_edge(Edge *e)
{
    if(e==NULL) return;
    free(e);
}

void _destroy_AutogradMeta(void *meta)
{
    if (meta == NULL) return;
    AutogradMeta *m = (AutogradMeta *)meta; 

    if (m->grad_node != NULL) {
        _destory_node(m->grad_node); 
    }
    free(m->grad);                         
    free(m);                               
}
