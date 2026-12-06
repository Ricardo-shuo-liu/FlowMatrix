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