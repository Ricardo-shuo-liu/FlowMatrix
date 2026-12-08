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
 * Dtype enumeration for FlowMatrix tensor element types.
 */

#ifndef CORE_DTYPE_H
#define CORE_DTYPE_H
#include <stddef.h>
#include <string.h>
typedef enum {
    FLOAT32 = 0,
    FLOAT64,
    INT32,
    INT64,
} Dtype;

size_t _dtype_size(Dtype t);
Dtype _format_Dtype(const char *);
#endif
