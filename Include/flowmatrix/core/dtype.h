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
