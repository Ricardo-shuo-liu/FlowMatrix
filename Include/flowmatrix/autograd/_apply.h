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
 * This project defines the apply functions required for various operators.
 * 
 */

#ifndef AUTOGRAD_APPLY_H
#define AUTOGRAD_APPLY_H
#include "flowmatrix/autograd/autograd_meta.h"

void _accum_apply(BaseNode *self,const float *grad_outputs, int nums,
                    float **grad_inputs);


void _add_apply(BaseNode *self,const float *grad_outputs, int nums,
                    float **grad_inputs);

void _mul_apply(BaseNode *self,const float *grad_outputs, int nums,
                    float **grad_inputs);
void _manual_apply(BaseNode *self,const float *grad_outputs, int nums,
                    float **grad_inputs);
#endif