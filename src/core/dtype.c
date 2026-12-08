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

#include "flowmatrix/core/dtype.h"


size_t _dtype_size(Dtype t)
{
    switch (t)
    {
    case FLOAT32:
        return 4;
    case FLOAT64:
         return 8;
    case INT32:
        return 4;
    case INT64:
        return 8;
    default:
        return 0;
    }
}

Dtype _format_Dtype(const char *s)
{
    if (s == NULL) return FLOAT32;

    if (strcmp(s, "float32") == 0) return FLOAT32;
    if (strcmp(s, "float64") == 0) return FLOAT64;
    if (strcmp(s, "int32")  == 0) return INT32;
    if (strcmp(s, "int64")  == 0) return INT64;

    return FLOAT32;   
}