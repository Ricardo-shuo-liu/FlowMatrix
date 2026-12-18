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
 * 
 * This file defines the broadcast derivation logic for Tensors.
 * 
 */

#ifndef PHI_INFERMETA_H
#define PHI_INFERMETA_H

#include "flowmatrix/core/tensor.h"
typedef struct 
{
    int outNdim;
    int *outShape;

    int _aNdim;
    int _bNdim;

    int *_aMap;
    int *_bMap;

    int* _aBroadcast;
    int* _bBroadcast;

    int *_aReduce;
    int *_bReduce;
    
    int _aReduceLen;
    int _bReduceLen;
}BroadcastPlan;


BroadcastPlan *_mallocPlan(int ,int,int);


int _can_broadcast(const int *,
                    int ,
                    const int *,
                    int );
BroadcastPlan* _phi_make_broadcast_plan(const int *shape_a,
                                        int ndim_a,
                                        const int *shape_b,
                                        int ndim_b);
BroadcastPlan* _phi_infer_broadcast_plan(const Tensor *a, const Tensor *b);

void _free_broadcast_plan(BroadcastPlan *);

#endif