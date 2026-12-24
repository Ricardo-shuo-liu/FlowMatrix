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


/**
 * Autograd computational-graph node types. The engine only calls
 * node->apply(...) through the common BaseNode interface; concrete
 * node types (GradNode / AccumulateGrad) are hidden behind it.
 */
#ifndef AUTOGRAD_FUNCTION_H
#define AUTOGRAD_FUNCTION_H

#include "flowmatrix/autograd/autograd_meta.h"

typedef struct BaseNode BaseNode;

typedef struct 
{
    int outNdim;
    int *outShape;

    int *_Reduce;
    int _ReduceLen; 
}ViewPlan;

struct BaseNode
{
    void (*_apply)(BaseNode *self,
                  const float *grad_outputs,
                  int nums,
                  float **grad_inputs);
    void (*_destroy)(BaseNode *self);
};

typedef struct
{
    BaseNode *grad_node;   
    int output_nr;
    ViewPlan *viewplan;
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
                                         int nums,
                                         float **grad_inputs),
                           Edge **edges, int n_edge,
                           Tensor **saved, int n_saved);

AccumulateGrad *_create_accumulate(void (*apply)(BaseNode *self,
                                                 const float *grad_outputs,
                                                 int nums,
                                                 float **grad_inputs),
                                   Tensor *target);

void _destory_node(BaseNode *node);
void _destory_AutoGradMeta(AutogradMeta*);
Edge *_create_edge(BaseNode *grad_node, int output_nr);
void  _destory_edge(Edge *e);
ViewPlan *_create_ViewPlan();
void _destory_ViewPlan(ViewPlan *plan);

int phi_reduce_grad(const ViewPlan *view,const float *grad_out,
                    int out_num,float *grad_in);
#endif
