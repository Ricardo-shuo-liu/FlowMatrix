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