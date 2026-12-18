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

 
#include "flowmatrix/phi/broadcast.h"


long _phi_broadcast_map_single(const BroadcastPlan *plan,
                             const Tensor *src,
                             const int *out_coord,
                             int is_a)
{
    long idx = 0;
    for (int d = 0; d < plan->outNdim; d++)
    {
        int m = is_a ? plan->_aMap[d] : plan->_bMap[d];

        if (m != -1)
        {
            idx += out_coord[d] * src->strides[m];
        }
    }

    idx += src->offset;
    return idx;
}


int phi_coord_next(const BroadcastPlan *plan,
                    int **coord)
{
    if (!plan || !coord)
        return 1;

    if (*coord == NULL)
    {
        *coord = (int *)malloc(sizeof(int) * plan->outNdim);
        if (*coord == NULL)
            return 1;
        memset(*coord, 0, sizeof(int) * plan->outNdim);
        return 0;
    }

    int *c = *coord;
    int d = plan->outNdim - 1;
    c[d] += 1;

    while (d >= 0 && c[d] == plan->outShape[d])
    {
        c[d] = 0;
        d--;
        if (d >= 0)
            c[d] += 1;
    }
    if (d < 0)
        return 1;

    return 0;
}
