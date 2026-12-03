/**
 * Dtype enumeration for FlowMatrix tensor element types.
 */

#ifndef CORE_DTYPE_H
#define CORE_DTYPE_H

typedef enum {
    FM_FLOAT32 = 0,
    FM_FLOAT64,
    FM_INT32,
    FM_INT64,
} Dtype;

short int _dtype_size(Dtype t);
#endif
